import argparse
import time
import logging
import torch
import warnings
import os
from datasets import get_dataloaders

JOB_NAME = "unlearning_attack"

from utils import (
    get_device,
    wait_for_job,
    setup,
    get_pbar,
    exp_path_base,
    subsample,
    normalize,
    read_pickle,
)
from eval_utils import get_eval
from datasets import ds_dict, ds_type_dict
from models import model_class_dict, get_attack_layer_input, get_model
from cpa import get_gi
from feature_inversion import get_fi, fi_method_dict
from log_utils import AttackLog
from datasets import xshape_dict
import numpy as np


def get_attack_run_name(args):
    """Build a stable run name for unified attacks."""
    if args.unlearning_type == "exact":
        base_name = f"{args.attack}_forget{args.forget_size}_epochs{args.epochs}"
    else:
        base_name = f"{args.attack}_forget{args.forget_size}_steps{args.unlearn_steps}"

    if args.exp_name:
        return f"{base_name}/{args.exp_name}"
    return base_name


def get_unified_attack_exp_path(args):
    """Get the attack output path in the same artifact namespace as its signal."""
    if args.unlearning_type == "exact":
        base_path = f"{exp_path_base}/{args.ds}/{args.model}/exact_unlearning_attack"
    else:  # approximate
        base_path = f"{exp_path_base}/{args.ds}/{args.model}/unlearning_attack"

    artifact_tag = (getattr(args, "artifact_tag", None) or "").strip("/")
    if artifact_tag:
        normalized_tag = os.path.normpath(artifact_tag)
        if (
            os.path.isabs(artifact_tag)
            or normalized_tag == ".."
            or normalized_tag.startswith("../")
        ):
            raise ValueError("--artifact_tag must be a relative path inside the experiment directory")
        base_path = os.path.join(base_path, normalized_tag)

    return os.path.join(base_path, get_attack_run_name(args))


def get_unified_grads_file(args):
    """Get path to gradients file based on unlearning type"""
    artifact_tag = (getattr(args, "artifact_tag", None) or "").strip("/")
    if args.unlearning_type == "exact":
        base_path = f"{exp_path_base}/{args.ds}/{args.model}/exact_unlearning"
        if artifact_tag:
            base_path = f"{base_path}/{artifact_tag}"
        return f"{base_path}/exact_unlearning_grads_forget{args.forget_size}_epochs{args.epochs}_batch{args.batch_size}.pickle"
    else:  # approximate
        base_path = f"{exp_path_base}/{args.ds}/{args.model}/unlearning"
        if artifact_tag:
            base_path = f"{base_path}/{artifact_tag}"
        return f"{base_path}/unlearning_param_delta_forget{args.forget_size}_steps{args.unlearn_steps}_batch{args.batch_size}.pickle"


def get_unified_evaluator_file(args):
    """Return the evaluator-only sidecar paired with the released signal."""
    signal_file = get_unified_grads_file(args)
    return os.path.splitext(signal_file)[0] + "_evaluator.pickle"


def load_model_for_unlearning_type(args, device, logger, batch_idx=0):
    """Load appropriate model based on unlearning type"""
    if args.unlearning_type == "exact":
        base_dir = f"{exp_path_base}/{args.ds}/{args.model}/exact_unlearning"
        artifact_tag = (getattr(args, "artifact_tag", None) or "").strip("/")
        if artifact_tag:
            normalized_tag = os.path.normpath(artifact_tag)
            if os.path.isabs(artifact_tag) or normalized_tag == ".." or normalized_tag.startswith("../"):
                raise ValueError("--artifact_tag must be a relative path inside the experiment directory")
            base_dir = os.path.join(base_dir, normalized_tag)
        model_path = os.path.join(
            base_dir,
            f"models_forget{args.forget_size}_epochs{args.epochs}",
            f"retrained_model_batch{batch_idx}.pt",
        )
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Exact+O requires its matching retrained model, but {model_path} was not found"
            )
        model = get_model(
            model_name=args.model,
            ds=args.ds,
            h_dim=args.h_dim,
            load_path=None,
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"Loaded retrained model from {model_path}")
    else:  # approximate
        model_path = f"{exp_path_base}/{args.ds}/{args.model}/model.pt"
        model = get_model(
            model_name=args.model,
            ds=args.ds,
            h_dim=args.h_dim,
            load_path=model_path,
        )
        logger.info(f"Loaded standard model from {model_path}")

    if model is None:
        logger.error("Failed to load model - get_model returned None")
        raise ValueError(f"Failed to load model {args.model} for dataset {args.ds}")

    actual_model = model.module if hasattr(model, "module") else model
    if args.attack_index_override is not None:
        actual_model.attack_index = args.attack_index_override
        logger.info(f"Overriding model.attack_index -> {args.attack_index_override}")

    return model


class UnlearningAttackLog(AttackLog):
    """Unified AttackLog for both exact and approximate unlearning attacks"""

    def __init__(self, args, exp_path, project, model):
        if model is None:
            raise ValueError("Model cannot be None. Check model loading.")

        actual_model = model.module if hasattr(model, 'module') else model
        if not hasattr(actual_model, 'model_type'):
            if args.model == 'fc2':
                actual_model.model_type = 'fc'
            elif args.model == 'vgg16':
                actual_model.model_type = 'conv'
            else:
                actual_model.model_type = 'unknown'
            print(f"Warning: Added missing model_type: {actual_model.model_type}")

        super().__init__(args=args, exp_path=exp_path, project=project, model=model)
        self.forget_size = args.forget_size
        self.unlearning_type = args.unlearning_type

        if args.unlearning_type == "exact":
            self.epochs = args.epochs
            self.unlearning_method = "exact_retraining"
        else:
            self.unlearn_steps = args.unlearn_steps
            self.unlearning_method = "approximate_parameter_delta"

    def update_batch(self, batch, inp_forget=None, inp_retain=None, emb=None, grads=None, fi=False):
        """Update batch information for unlearning context"""
        if not fi:
            self.batch = batch
            self.inp_forget = inp_forget
            self.inp_retain = inp_retain
            self.emb = emb
            self.grads = grads
            self.attack_mode = "gi"
        else:
            self.inp = inp_forget if inp_forget is not None else inp_retain
            self.attack_mode = "fi"


def log_unlearning_statistics(grad_data, args, logger):
    """Log statistics specific to unlearning type"""
    if args.unlearning_type == "exact" and "exact_unlearn_info" in grad_data:
        info = grad_data["exact_unlearn_info"]
        logger.info(f"\n=== Exact Unlearning Statistics ===")
        logger.info(f"Training epochs: {info['training_epochs']}")
        logger.info(f"Learning rate: {info['learning_rate']}")

        if "training_history" in info:
            histories = info["training_history"]
            final_accuracies = [
                history["accuracy"][-1]
                for history in histories
                if history.get("accuracy")
            ]
            if final_accuracies:
                logger.info(
                    "Mean final retrained accuracy across requests: "
                    f"{np.mean(final_accuracies):.2f}%"
                )

    elif args.unlearning_type == "approximate" and "unlearn_info" in grad_data:
        info = grad_data["unlearn_info"]
        logger.info(f"\n=== Approximate Unlearning Statistics (Parameter Delta) ===")
        logger.info(f"Unlearn steps: {info['unlearn_steps']}")
        logger.info(f"Unlearn learning rate: {info.get('unlearn_lr', 'N/A')}")
        logger.info(f"Total samples: {info['total_samples']}")
        logger.info(f"Method: Using parameter differences instead of gradient differences")


def unlearning_attack(args):
    """Main function for unified unlearning attack."""
    if args.forget_size != args.batch_size:
        raise ValueError(
            "--forget_size must equal --batch_size for each deletion request"
        )
    warnings.filterwarnings("ignore")

    exp_path = get_unified_attack_exp_path(args)
    # CPA stores whitening data beside the matching attack checkpoint/results.
    args.attack_exp_path = exp_path
    logger = setup(exp_path=exp_path, log_file=f"unified_unlearning_attack_{args.batch_size}.log")

    grads_file = get_unified_grads_file(args)

    logger.info(f"\nReading {args.unlearning_type} unlearning gradient data from {grads_file}")
    grad_data = read_pickle(grads_file)
    leaked_keys = {"x_forget", "y_forget", "x_retain", "y_retain"}.intersection(grad_data)
    if leaked_keys:
        raise ValueError(
            "Ground truth must not be present in the attacker artifact: "
            + ", ".join(sorted(leaked_keys))
        )
    evaluator_file = get_unified_evaluator_file(args)
    if not os.path.exists(evaluator_file):
        raise FileNotFoundError(
            "Evaluator sidecar not found. Re-run collection with the split-artifact format: "
            f"{evaluator_file}"
        )
    evaluator_data = read_pickle(evaluator_file)
    device = get_device()

    logger.info(f"Loading model: {args.model} for dataset: {args.ds}")
    model = load_model_for_unlearning_type(args, device, logger, batch_idx=0)

    logger.info(f"Model loaded successfully: {type(model)}")

    model = model.to(device)
    model.eval()

    # Choose appropriate signal key based on unlearning type
    if args.unlearning_type == "exact":
        grad_key = "attack_layer_signal"
        signal_description = "attacked-layer aggregated-gradient differences"
    else:  # approximate
        grad_key = "param_delta"
        signal_description = "checkpoint parameter deltas"

    actual_model = model.module if hasattr(model, "module") else model
    if args.unlearning_type == "exact":
        release_index = int(grad_data["attack_layer_index"])
        if release_index != actual_model.attack_index % len(list(actual_model.parameters())):
            raise ValueError("Released exact-oracle layer does not match model.attack_index")
        sample_grad = grad_data[grad_key][0]
    else:
        release_index = actual_model.attack_index
        sample_grad = grad_data[grad_key][0][release_index]
    if ds_type_dict[args.ds] == "image":
        x_dim = int(np.prod(xshape_dict[args.ds]))
        args.attack_source_type = "image" if sample_grad.shape[-1] == x_dim else "emb"
    else:
        args.attack_source_type = "emb"
    logger.info(f"Attack source type inferred as: {args.attack_source_type}")

    attack_log = UnlearningAttackLog(
        args=args, exp_path=exp_path, project=args.project, model=model
    )
    attack_log.rec_dict.update({
        "dataset": args.ds,
        "model": args.model,
        "regime": args.unlearning_type,
        "batch_size": args.batch_size,
        "forget_size": args.forget_size,
        "evaluator_file": evaluator_file,
        "artifact_tag": getattr(args, "artifact_tag", None),
        "epochs": getattr(args, "epochs", None),
        "unlearn_steps": getattr(args, "unlearn_steps", None),
        "h_dim": args.h_dim,
    })

    logger.info(f"Starting {args.unlearning_type} unlearning attack: {args.attack}")
    logger.info(f"Forget size: {args.forget_size}")
    if args.unlearning_type == "exact":
        logger.info(f"Training epochs: {args.epochs}")
    else:
        logger.info(f"Unlearn steps: {args.unlearn_steps}")

    # Log unlearning-specific statistics
    log_unlearning_statistics(grad_data, args, logger)

    inp_key = "x_forget"

    attack_description = "Exact Unlearning" if args.unlearning_type == "exact" else "Approximate Unlearning"
    logger.info(f"{attack_description} Inversion Attack: Recovering unlearned data from {signal_description}")

    batch_counts = {
        "signal": len(grad_data[grad_key]),
        "evaluator_images": len(evaluator_data.get(inp_key, [])),
        "evaluator_labels": len(evaluator_data.get("y_forget", [])),
    }
    mismatched = {
        name: count for name, count in batch_counts.items()
        if count != args.n_batch
    }
    if mismatched:
        counts = ", ".join(f"{name}={count}" for name, count in batch_counts.items())
        raise ValueError(
            f"Batch-count mismatch: requested n_batch={args.n_batch}, {counts}"
        )
    n_batches = args.n_batch

    for batch in range(attack_log.batch, n_batches):
        logger.info(f"\n=== Processing batch {batch + 1}/{n_batches} ===")

        restoring_fi = (
            attack_log.restore_required and attack_log.attack_mode == "fi"
        )

        if args.unlearning_type == "exact":
            model = load_model_for_unlearning_type(
                args, device, logger, batch_idx=batch
            ).to(device)
            model.eval()

        inp = torch.tensor(evaluator_data[inp_key][batch], device=device)
        attack_labels = torch.empty(0, dtype=torch.long, device=device)
        emb = torch.tensor([], device=device)
        if args.unlearning_type == "exact":
            grads = [torch.zeros_like(parameter, device=device) for parameter in model.parameters()]
            grads[release_index] = torch.tensor(grad_data[grad_key][batch], device=device)
        else:
            grads = [torch.tensor(g, device=device) for g in grad_data[grad_key][batch]]

        attack_log.update_batch(
            batch, inp_forget=inp, inp_retain=None, emb=emb, grads=grads
        )

        gi = None
        rec_emb = torch.tensor([], device=device)
        rec = None

        if attack_log.attack_mode == "gi":
            gi = get_gi(args.attack, model, grads, attack_labels, args, batch, attack_log)
            pbar = get_pbar(range(gi.start_iter, args.n_iter), disable=True)

            if gi.inp_type == "emb":
                with torch.no_grad():
                    _, true_emb = get_attack_layer_input(model, inp, model.attack_index)
            else:
                true_emb = inp

            eval = get_eval(
                inp, true_emb, model.model_type,
                ds_type_dict[args.ds], args.attack, fi=False, source_type=gi.inp_type, ds=args.ds
            )

            rec_gi_reord = None
            for iter in pbar:
                loss_dict = gi.step()
                if (iter % args.n_log == 0) or (iter == args.n_iter - 1):
                    rec_gi = gi.get_rec()
                    eval_avg, eval_batch, rec_gi_reord = eval(rec_gi)
                    attack_log.update_iter(iter, rec_gi_reord, loss_dict, eval_avg)
                    attack_log.checkpoint(gi.get_attack_state())
                    if iter == args.n_iter - 1:
                        attack_log.update_summary(eval_batch)

            # A final-iteration checkpoint is written before the summary. If a
            # job stops in that window, rebuild the reconstruction and summary
            # without repeating an optimizer step.
            if rec_gi_reord is None:
                rec_gi = gi.get_rec()
                _, eval_batch, rec_gi_reord = eval(rec_gi)
                attack_log.update_summary(eval_batch)

            rec = rec_gi_reord

        run_fi = restoring_fi or (gi is not None and gi.inp_type == "emb")
        if run_fi and args.n_iter_fi > 0 and args.attack == "cp":
            attack_log.attack_mode = "fi"

            if restoring_fi:
                if attack_log.rec_emb is None:
                    raise RuntimeError("Feature-inversion checkpoint is missing rec_emb")
                rec_emb = attack_log.rec_emb.to(device)
            else:
                if args.ideal_emb_rec:
                    rec_emb = true_emb.detach()
                else:
                    rec_emb = rec_gi_reord.abs()
                attack_log.rec_emb = rec_emb

            inp_fi, emb_fi, rec_emb = subsample(
                [inp, torch.tensor([], device=device), rec_emb],
                n=args.batch_size, n_sample=args.n_sample_fi
            )
            eval_fi = get_eval(
                inp_fi, emb_fi, model.model_type, ds_type_dict[args.ds], args.attack, fi=True, source_type="image", ds=args.ds
            )

            attack_log.update_batch(batch, inp_forget=inp_fi, fi=True)

            fi = get_fi(
                args.fi_method, rec_emb, model, args, grads, attack_labels, attack_log=attack_log
            )
            pbar = get_pbar(range(fi.start_iter, args.n_iter_fi), disable=True)

            rec_fi = None
            for iter_fi in pbar:
                loss_dict_fi = fi.step()
                if (iter_fi % args.n_log_fi == 0) or (iter_fi == args.n_iter_fi - 1):
                    rec_fi = fi.get_rec()
                    eval_avg_fi, eval_batch_fi, _ = eval_fi(rec_fi)
                    attack_log.update_iter(
                        iter_fi, rec_fi, loss_dict_fi, eval_avg_fi, fi=True
                    )
                    attack_log.checkpoint(fi.get_attack_state())
                    if iter_fi == args.n_iter_fi - 1:
                        attack_log.update_summary(eval_batch_fi, fi=True)

            if rec_fi is None:
                rec_fi = fi.get_rec()
                _, eval_batch_fi, _ = eval_fi(rec_fi)
                attack_log.update_summary(eval_batch_fi, fi=True)

            rec = rec_fi

        if rec is None:
            raise RuntimeError("Attack produced no reconstruction")

        if ds_type_dict[args.ds] == "image":
            inp = normalize(inp, method="ds", ds=args.ds)

        attack_log.update_rec(
            inp.cpu().numpy(),
            torch.tensor([], device=device).cpu().numpy(),
            rec_emb.cpu().numpy(),
            rec.cpu().numpy(),
        )

        # Persist a clean batch boundary so a restart cannot duplicate a
        # completed batch summary or reconstruction.
        attack_log.batch = batch + 1
        attack_log.iter = -1
        attack_log.attack_mode = "gi"
        attack_log.attack_state = None
        attack_log.rec_emb = None
        if batch + 1 < n_batches:
            attack_log.checkpoint(None)

    attack_log.save_to_disk()
    logger.info(f"{args.unlearning_type.capitalize()} unlearning attack completed!")


if __name__ == "__main__":
    logger = logging.getLogger()
    start = time.time()

    parser = argparse.ArgumentParser(description="Unified Unlearning Gradient Inversion Attack")

    # === Core Parameters ===
    parser.add_argument(
        "--unlearning_type",
        type=str,
        required=True,
        choices=["exact", "approximate"],
        help="Type of unlearning to attack: exact (retraining) or approximate (gradient updates)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="model name",
        choices=model_class_dict.keys(),
    )
    parser.add_argument(
        "--h_dim",
        type=int,
        required=True,
        help="hidden dimension",
    )
    parser.add_argument(
        "--ds",
        type=str,
        required=True,
        help="dataset",
        choices=ds_dict.keys(),
    )
    parser.add_argument("--batch_size", type=int, required=True, help="batch size")

    # === Unlearning-specific Parameters ===
    parser.add_argument("--forget_size", type=int, required=True, help="number of samples forgotten")
    parser.add_argument(
        "--artifact_tag", type=str, default=None,
        help="relative artifact namespace used by collect_unlearning_grads.py",
    )

    # For exact unlearning
    parser.add_argument("--epochs", type=int, required=True, help="training epochs used for exact unlearning")

    # For approximate unlearning
    parser.add_argument("--unlearn_steps", type=int, required=True, help="number of unlearning steps for approximate method")

    # === Attack Parameters ===
    parser.add_argument(
        "--attack", type=str, required=True, help="attack", choices=["cp"]
    )
    # *** START MODIFICATION: Add new parameters for ICA objective ***
    parser.add_argument(
        "--ica_objective", type=str, required=True, choices=["negentropy", "kurtosis"],
        help="The objective function for the ICA optimization step."
    )
    parser.add_argument(
        "--ica_weight", type=float, required=True,
        help="Weight for the main ICA objective (Negentropy or Kurtosis)."
    )
    parser.add_argument(
        "--w_norm_reg", type=float, required=True,
        help="Weight for Frobenius regularization of the effective map U @ W_white."
    )
    parser.add_argument(
        "--w_l1_reg", type=float, required=True,
        help="Weight for the L1 norm regularization of the unmixing matrix W_hat. Promotes sparsity."
    )
    parser.add_argument(
        "--w_nuclear_reg", type=float, required=True,
        help="Weight for the nuclear norm regularization of the unmixing matrix W_hat. Promotes low-rank solutions."
    )
    parser.add_argument(
        "--w_ortho_reg", type=float, required=True,
        help="Weight for the orthogonality regularization of the unmixing matrix W_hat. Promotes orthogonal rows."
    )
    # *** END MODIFICATION ***
    parser.add_argument(
        "--decor", type=float, required=True, help="decorrelation weight (CPA)"
    )
    parser.add_argument(
        "--tv", type=float, required=True, help="Total Variation prior weight"
    )
    parser.add_argument("--l1", type=float, required=True, help="L1 prior")
    parser.add_argument("--nv", type=float, required=True, help="negative value penalty")
    parser.add_argument(
        "--T",
        type=float,
        required=True,
        help="Temperature for cosine similarity when computing decor loss in CPA",
    )
    parser.add_argument(
        "--contrast_scale", type=float, required=True,
        help="scale of the log-cosh ICA contrast",
    )
    parser.add_argument(
        "--ica_grad_clip", type=float, required=True,
        help="global gradient-norm bound for the ICA optimizer",
    )

    parser.add_argument("--C", type=float, required=True, help="Clipping Norm")
    parser.add_argument("--sigma", type=float, required=True, help="sigma for DP noise")

    parser.add_argument(
        "--n_batch",
        type=int,
        required=True,
        help="number of batches of gradients to invert",
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        required=True,
        help="number of iterations of optimization for attack",
    )
    parser.add_argument(
        "--n_log", type=int, required=True, help="log frequency (every n iterations)"
    )
    parser.add_argument(
        "--opt",
        type=str,
        required=True,
        choices=["sgd", "adam"],
        help="optimizer",
    )
    parser.add_argument("--lr", type=float, required=True, help="learning rate")
    parser.add_argument(
        "--sch",
        type=str,
        required=True,
        choices=["none", "cosine"],
        help="scheduler",
    )

    # === Feature Inversion Parameters ===
    parser.add_argument(
        "--fi_method",
        type=str,
        required=True,
        choices=fi_method_dict.keys(),
        help="feature inversion method",
    )
    parser.add_argument(
        "--n_iter_fi",
        type=int,
        required=True,
        help="number of iterations of optimization for feature inversion",
    )
    parser.add_argument(
        "--n_log_fi",
        type=int,
        required=True,
        help="log frequency for feature inversion (every n iterations)",
    )
    parser.add_argument(
        "--opt_fi",
        type=str,
        required=True,
        choices=["sgd", "adam"],
        help="optimizer for feature inversion",
    )
    parser.add_argument(
        "--lr_fi", type=float, required=True, help="learning rate for feature inversion"
    )
    parser.add_argument(
        "--sch_fi",
        type=str,
        required=True,
        choices=["none", "cosine"],
        help="scheduler for feature inversion",
    )
    parser.add_argument(
        "--n_sample_fi",
        type=int,
        required=True,
        help="number of samples for performing feature inversion",
    )
    parser.add_argument(
        "--gm",
        type=float,
        required=True,
        help="gradient matching weight for feature inversion",
    )
    parser.add_argument("--fi", type=float, required=True, help="feature inversion weight")

    # === Experiment Parameters ===
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="custom name for the experiment",
    )
    parser.add_argument(
        "--attack_index_override",
        type=int,
        default=None,
        help="Override model.attack_index for layer-wise experiments without editing models.py",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="unified_unlearning_test",
        help="wandb project",
        choices=["unified_unlearning_paper", "unified_unlearning_test", "exact_unlearning_paper", "exact_unlearning_test", "cpa_unlearning_paper", "cpa_unlearning_test"],
    )
    parser.add_argument(
        "--fresh_start",
        action="store_true",
        help="Does not load checkpoint (fresh start)",
    )
    parser.add_argument("--dry_run", action="store_true", help="disables wandb logging")

    parser.add_argument("--disable_pbar", action="store_true", help="disable pbar")

    # === Special Parameters ===
    parser.add_argument(
        "--ideal_emb_rec",
        action="store_true",
        help="Use evaluator true embeddings for the ideal-feature diagnostic",
    )

    args = parser.parse_args()
    # Validation
    if args.unlearning_type == "exact" and args.epochs <= 0:
        parser.error("For exact unlearning, --epochs must be > 0")
    if args.unlearning_type == "approximate" and args.unlearn_steps <= 0:
        parser.error("For approximate unlearning, --unlearn_steps must be > 0")

    if args.n_sample_fi == -1 or args.n_sample_fi > args.batch_size:
        args.n_sample_fi = args.batch_size

    # Run attack directly (removed SLURM submission)
    unlearning_attack(args)
    end = time.time()
    runtime = end - start
    logger.info(f"\nRuntime: {runtime:.2f} s")
