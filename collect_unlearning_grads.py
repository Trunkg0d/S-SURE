import argparse
import hashlib
import time
import torch.nn as nn
import torch
import logging
import os
import random
import numpy as np
from torch.utils.data import DataLoader, Subset

JOB_NAME = "collect_unlearning_grads"

from utils import (
    get_device,
    exp_path_base,
    setup,
    write_pickle,
)
from datasets import (
    get_dataloaders,
    ds_dict,
)
from models import get_model, model_class_dict, resolve_parameter_index, get_parameter_name
from exact_unlearning import ExactUnlearning

def model_state_fingerprint(model):
    """Stable SHA-256 over model state, independent of DataParallel prefixes."""
    actual_model = model.module if hasattr(model, "module") else model
    digest = hashlib.sha256()
    for name, tensor in sorted(actual_model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()



def apply_dp_noise(sample_grad_list, C, sigma):
    """Apply differential privacy noise to gradients"""
    if sigma == 0:
        return sample_grad_list

    clipped_grads = []
    for grad in sample_grad_list:
        if isinstance(grad, np.ndarray):
            grad = torch.tensor(grad)

        grad_norm = torch.norm(grad)
        if grad_norm > C:
            grad = grad * C / grad_norm
        # Add Gaussian noise
        noise = torch.normal(0, sigma * C, size=grad.shape, device=grad.device)
        grad = grad + noise

        if isinstance(sample_grad_list[0], np.ndarray):
            clipped_grads.append(grad.numpy())
        else:
            clipped_grads.append(grad)

    return clipped_grads


def get_approximate_unlearning_parameter_delta(
    model, forget_data, retain_data, device, criterion,
    unlearn_steps, unlearn_lr, unlearn_grad_clip,
):
    """
    Collect parameter delta for approximate unlearning inversion attack

    Args:
        model: The trained model
        forget_data: Tuple (forget_x, forget_y) - data to be forgotten
        retain_data: Tuple (retain_x, retain_y) - data to be retained
        device: Device to run on
        criterion: Loss function
        unlearn_steps: Number of unlearning steps to perform
        unlearn_lr: Learning rate for unlearning updates

    Returns:
        param_delta: Parameter difference (original_params - unlearned_params)
    """
    was_training = model.training
    original_state = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    model.train()

    # Store original model parameters
    original_params = []
    for param in model.parameters():
        original_params.append(param.clone().detach())

    forget_x, forget_y = forget_data[0].to(device), forget_data[1].to(device)
    retain_x, retain_y = retain_data[0].to(device), retain_data[1].to(device)

    # === Simulate Approximate Unlearning Process ===
    for step in range(unlearn_steps):
        model.zero_grad()

        # Gradient Ascent on Forget Data (to increase loss)
        forget_pred = model(forget_x)
        forget_loss = criterion(forget_pred, forget_y)

        forget_grads = torch.autograd.grad(
            forget_loss, model.parameters(),
            retain_graph=True, create_graph=False, allow_unused=True
        )

        # Gradient Descent on Retain Data (to maintain performance)
        retain_pred = model(retain_x)
        retain_loss = criterion(retain_pred, retain_y)

        retain_grads = torch.autograd.grad(
            retain_loss, model.parameters(),
            retain_graph=False, create_graph=False, allow_unused=True
        )

        # Form the equal-weight GDA direction and clip its global norm to
        # prevent multi-step ascent from producing non-finite parameters.
        combined_grads = []
        for f_grad, r_grad in zip(forget_grads, retain_grads):
            if f_grad is None and r_grad is None:
                combined_grads.append(None)
            elif f_grad is None:
                combined_grads.append(-r_grad)
            elif r_grad is None:
                combined_grads.append(f_grad)
            else:
                combined_grads.append(f_grad - r_grad)

        if unlearn_grad_clip is not None and unlearn_grad_clip > 0:
            total_norm = torch.sqrt(sum(
                grad.detach().pow(2).sum()
                for grad in combined_grads if grad is not None
            ))
            clip_scale = min(1.0, unlearn_grad_clip / (total_norm.item() + 1e-12))
        else:
            clip_scale = 1.0

        with torch.no_grad():
            for param, grad in zip(model.parameters(), combined_grads):
                if grad is not None:
                    param.add_(grad, alpha=unlearn_lr * clip_scale)

    # === Get Parameters After Unlearning ===
    unlearned_params = []
    for param in model.parameters():
        unlearned_params.append(param.clone().detach())

    # === Compute Parameter Delta (θ_original - θ_unlearned) ===
    param_delta = []
    for p_orig, p_unlearn in zip(original_params, unlearned_params):
        param_delta.append(p_orig - p_unlearn)

    # Restore parameters, persistent buffers (including BatchNorm statistics),
    # and the caller's original training/evaluation mode.
    model.load_state_dict(original_state)
    model.train(was_training)

    return param_delta


def build_deletion_requests(dataset_size, request_size, n_requests, seed, indices_file=None):
    """Build deterministic, disjoint deletion requests of exactly request_size."""
    required = request_size * n_requests
    if request_size <= 0 or n_requests <= 0:
        raise ValueError("request_size and n_requests must be positive")
    if required > dataset_size:
        raise ValueError(
            f"Need {required} distinct deletion records, but dataset has {dataset_size}"
        )

    if indices_file:
        selected = np.asarray(np.load(indices_file)).reshape(-1).tolist()
        if len(selected) < required:
            raise ValueError(
                f"{indices_file} contains {len(selected)} indices; {required} required"
            )
        selected = [int(index) for index in selected[:required]]
    else:
        selected = list(range(dataset_size))
        random.Random(seed).shuffle(selected)
        selected = selected[:required]

    if len(set(selected)) != len(selected):
        raise ValueError("Deletion-request indices must be unique across requests")
    if any(index < 0 or index >= dataset_size for index in selected):
        raise ValueError("Deletion-request index is outside the dataset")

    return [
        selected[start:start + request_size]
        for start in range(0, required, request_size)
    ]


def collect_exact_unlearning_grads(args, logger, device):
    """Collect one Exact+O signal and checkpoint per deletion request."""
    logger.info("=== Collecting Exact Unlearning Gradients ===")
    dl_train, _ = get_dataloaders(
        args.ds, batch_size=args.train_batch_size_exact
    )
    full_dataset = dl_train.dataset
    requests = build_deletion_requests(
        len(full_dataset),
        args.batch_size,
        args.n_batch,
        args.seed,
        args.forget_indices_file,
    )

    original_model = get_model(
        model_name=args.model,
        ds=args.ds,
        h_dim=args.h_dim,
        load_path=f"{exp_path_base}/{args.ds}/{args.model}/model.pt",
    ).to(device)
    original_model.eval()
    actual_model = original_model.module if hasattr(original_model, "module") else original_model
    attack_index = resolve_parameter_index(actual_model, actual_model.attack_index)
    attack_name = get_parameter_name(actual_model, attack_index)

    model_save_dir = (
        f"{args.exp_path}/models_forget{args.forget_size}_epochs{args.epochs}"
    )
    os.makedirs(model_save_dir, exist_ok=True)
    torch.save(original_model.state_dict(), os.path.join(model_save_dir, "original_model.pt"))

    grad_data = {
        "x_forget": [],
        "y_forget": [],
        "x_retain": [],
        "y_retain": [],
        "z": [],
        "attack_layer_signal": [],
        "attack_layer_index": attack_index,
        "attack_layer_name": attack_name,
        "method": "exact_retraining_attacked_layer_oracle",
        "source_model_role": "original_model",
        "source_model_fingerprint": model_state_fingerprint(original_model),
        "reference_model_fingerprints": [],
        "exact_unlearn_info": {
            "forget_size": args.forget_size,
            "n_requests": args.n_batch,
            "method": "independent_exact_retraining_per_request",
            "training_epochs": args.epochs,
            "learning_rate": args.lr,
            "forget_indices": requests,
            "training_history": [],
        },
    }

    for batch_idx, request_indices in enumerate(requests):
        logger.info(
            f"Exact deletion request {batch_idx + 1}/{len(requests)} "
            f"with {len(request_indices)} samples"
        )
        exact_unlearner = ExactUnlearning(
            model_name=args.model,
            dataset_name=args.ds,
            h_dim=args.h_dim,
            device=device,
            seed=args.seed + batch_idx + 1,
        )
        _, retain_indices = exact_unlearner.split_dataset(
            full_dataset, args.batch_size, request_indices
        )
        forget_dataset = Subset(full_dataset, request_indices)
        retain_dataset = Subset(full_dataset, retain_indices)
        retain_loader = DataLoader(
            retain_dataset,
            batch_size=args.train_batch_size_exact,
            shuffle=True,
        )

        exact_unlearner.original_model = original_model
        exact_unlearner.retrained_model = exact_unlearner.create_model()
        exact_unlearner.retrained_model = exact_unlearner.train_model(
            exact_unlearner.retrained_model,
            retain_loader,
            args.epochs,
            args.lr,
            "retrained",
        )

        forget_loader = DataLoader(
            forget_dataset, batch_size=args.batch_size, shuffle=False
        )
        differences, _, forget_batches, forget_labels = (
            exact_unlearner.compute_parameter_differences(forget_loader)
        )
        if len(differences) != 1:
            raise RuntimeError("Each Exact+O request must produce exactly one batch signal")

        retain_eval_loader = DataLoader(
            retain_dataset, batch_size=args.batch_size, shuffle=False
        )
        retain_x, retain_y = next(iter(retain_eval_loader))
        grad_data["x_forget"].append(forget_batches[0].numpy())
        grad_data["y_forget"].append(forget_labels[0].numpy())
        grad_data["x_retain"].append(retain_x.numpy())
        grad_data["y_retain"].append(retain_y.numpy())
        grad_data["z"].append([])
        grad_data["attack_layer_signal"].append(
            differences[0][attack_index].detach().cpu().numpy()
        )
        grad_data["reference_model_fingerprints"].append(
            model_state_fingerprint(exact_unlearner.retrained_model)
        )
        grad_data["exact_unlearn_info"]["training_history"].append(
            exact_unlearner.training_history["retrained"]
        )
        checkpoint = os.path.join(
            model_save_dir, f"retrained_model_batch{batch_idx}.pt"
        )
        torch.save(exact_unlearner.retrained_model.state_dict(), checkpoint)
        logger.info(f"Saved request-specific retrained model to: {checkpoint}")

    grad_data["args"] = vars(args)
    return grad_data


def collect_approximate_unlearning_grads(args, logger, device):
    """Collect one checkpoint delta per independent deletion request."""
    logger.info("=== Collecting Approximate Unlearning Gradients ===")
    model = get_model(
        model_name=args.model,
        ds=args.ds,
        h_dim=args.h_dim,
        load_path=f"{exp_path_base}/{args.ds}/{args.model}/model.pt",
    ).to(device)
    model.eval()

    dl_train, _ = get_dataloaders(args.ds, batch_size=args.batch_size)
    full_dataset = dl_train.dataset
    requests = build_deletion_requests(
        len(full_dataset),
        args.batch_size,
        args.n_batch,
        args.seed,
        args.forget_indices_file,
    )
    criterion = nn.CrossEntropyLoss()
    grad_data = {
        "x_forget": [],
        "y_forget": [],
        "x_retain": [],
        "y_retain": [],
        "z": [],
        "param_delta": [],
        "unlearn_info": {
            "forget_size": args.forget_size,
            "n_requests": args.n_batch,
            "unlearn_steps": args.unlearn_steps,
            "unlearn_lr": args.unlearn_lr,
            "unlearn_grad_clip": args.unlearn_grad_clip,
            "forget_indices": requests,
            "total_samples": len(full_dataset),
        },
    }

    all_indices = list(range(len(full_dataset)))
    for batch_idx, request_indices in enumerate(requests):
        logger.info(
            f"Approximate deletion request {batch_idx + 1}/{len(requests)} "
            f"with {len(request_indices)} samples"
        )
        request_set = set(request_indices)
        retain_indices = [
            index for index in all_indices if index not in request_set
        ]
        forget_loader = DataLoader(
            Subset(full_dataset, request_indices),
            batch_size=args.batch_size,
            shuffle=False,
        )
        retain_loader = DataLoader(
            Subset(full_dataset, retain_indices),
            batch_size=args.batch_size,
            shuffle=True,
        )
        forget_x, forget_y = next(iter(forget_loader))
        retain_x, retain_y = next(iter(retain_loader))
        forget_x, forget_y = forget_x.to(device), forget_y.to(device)
        retain_x, retain_y = retain_x.to(device), retain_y.to(device)

        param_delta = get_approximate_unlearning_parameter_delta(
            model,
            (forget_x, forget_y),
            (retain_x, retain_y),
            device,
            criterion,
            args.unlearn_steps,
            args.unlearn_lr,
            args.unlearn_grad_clip,
        )
        grad_data["x_forget"].append(forget_x.cpu().numpy())
        grad_data["y_forget"].append(forget_y.cpu().numpy())
        grad_data["x_retain"].append(retain_x.cpu().numpy())
        grad_data["y_retain"].append(retain_y.cpu().numpy())
        grad_data["z"].append([])
        grad_data["param_delta"].append(
            [parameter.cpu().numpy() for parameter in param_delta]
        )

    grad_data["method"] = "approximate_parameter_delta"
    grad_data["source_model_role"] = "pre_unlearning_model"
    grad_data["source_model_fingerprint"] = model_state_fingerprint(model)
    grad_data["args"] = vars(args)
    return grad_data


EVALUATOR_KEYS = ("x_forget", "y_forget", "x_retain", "y_retain")


def split_evaluator_data(grad_data, args):
    """Remove ground truth from the released attack artifact.

    The returned sidecar is used only for scoring and semantic evaluation.
    """
    evaluator_data = {
        key: grad_data.pop(key)
        for key in EVALUATOR_KEYS
        if key in grad_data
    }
    if "x_forget" not in evaluator_data or "y_forget" not in evaluator_data:
        raise ValueError("Collected artifact is missing evaluator ground truth")

    evaluator_data.update({
        "dataset": args.ds,
        "model": args.model,
        "regime": args.unlearning_type,
        "batch_size": args.batch_size,
        "forget_size": args.forget_size,
        "n_batches": len(evaluator_data["x_forget"]),
    })

    # Record identifiers are evaluator metadata, not part of the released signal.
    evaluator_metadata = {}
    for info_key in ("exact_unlearn_info", "unlearn_info"):
        info = grad_data.get(info_key)
        if not isinstance(info, dict):
            continue
        for key in ("forget_indices", "retain_indices"):
            if key in info:
                evaluator_metadata[key] = info.pop(key)
    if evaluator_metadata:
        evaluator_data["metadata"] = evaluator_metadata

    return evaluator_data


def collect_unlearning_grads(args):
    """Main function for unified gradient collection."""
    if args.forget_size != args.batch_size:
        raise ValueError(
            "--forget_size is the cardinality of each deletion request and must "
            "equal --batch_size; use --n_batch for the number of requests"
        )
    device = get_device()

    # Setup experiment path
    if args.unlearning_type == "exact":
        base_exp_path = f"{exp_path_base}/{args.ds}/{args.model}/exact_unlearning"
        filename = f"exact_unlearning_grads_forget{args.forget_size}_epochs{args.epochs}_batch{args.batch_size}.pickle"
    else:  # approximate
        base_exp_path = f"{exp_path_base}/{args.ds}/{args.model}/unlearning"
        filename = f"unlearning_param_delta_forget{args.forget_size}_steps{args.unlearn_steps}_batch{args.batch_size}.pickle"
    artifact_tag = (args.artifact_tag or "").strip("/")
    if artifact_tag:
        normalized_tag = os.path.normpath(artifact_tag)
        if os.path.isabs(artifact_tag) or normalized_tag == ".." or normalized_tag.startswith("../"):
            raise ValueError("--artifact_tag must be a relative path inside the experiment directory")
        args.exp_path = os.path.join(base_exp_path, normalized_tag)
    else:
        args.exp_path = base_exp_path


    os.makedirs(args.exp_path, exist_ok=True)
    logger = setup(exp_path=args.exp_path, log_file="unified_collect_unlearning_grads.log")

    logger.info(f"\n=== Unified Unlearning Gradient Collection ===")
    logger.info(f"Unlearning Type: {args.unlearning_type}")
    logger.info(f"Model: {args.model}, Dataset: {args.ds}")
    logger.info(f"Forget size: {args.forget_size}")

    if args.unlearning_type == "exact":
        logger.info(f"Training epochs: {args.epochs}")
        logger.info(f"Learning rate: {args.lr}")
    else:
        logger.info(f"Unlearn steps: {args.unlearn_steps}")
        logger.info(f"Unlearn learning rate: {args.unlearn_lr}")

    logger.info(f"Batch size: {args.batch_size}")

    start_time = time.time()

    # Collect gradients based on type
    if args.unlearning_type == "exact":
        grad_data = collect_exact_unlearning_grads(args, logger, device)
    else:
        grad_data = collect_approximate_unlearning_grads(args, logger, device)

    evaluator_data = split_evaluator_data(grad_data, args)

    # Apply DP noise if specified
    if args.sigma > 0:
        logger.info(f"Applying DP noise with sigma={args.sigma}, C={args.C}")
        # For approximate unlearning, apply noise to param_delta
        if args.unlearning_type == "approximate" and "param_delta" in grad_data:
            for i in range(len(grad_data["param_delta"])):
                grad_data["param_delta"][i] = apply_dp_noise(
                    grad_data["param_delta"][i], args.C, args.sigma
                )
        # For exact unlearning, perturb only the released attacked-layer signal.
        elif "attack_layer_signal" in grad_data:
            for i, signal in enumerate(grad_data["attack_layer_signal"]):
                grad_data["attack_layer_signal"][i] = apply_dp_noise(
                    [signal], args.C, args.sigma
                )[0]

    # Save the attacker-visible signal and evaluator-only ground truth separately.
    output_file = f"{args.exp_path}/{filename}"
    evaluator_file = os.path.splitext(output_file)[0] + "_evaluator.pickle"
    write_pickle(grad_data, output_file)
    write_pickle(evaluator_data, evaluator_file)

    end_time = time.time()
    logger.info(f"\n{args.unlearning_type.capitalize()} unlearning gradient collection completed in {end_time - start_time:.2f}s")
    logger.info(f"Attack signal saved to: {output_file}")
    logger.info(f"Evaluator sidecar saved to: {evaluator_file}")

    # Log request-level Exact+O retraining statistics.
    if args.unlearning_type == "exact" and "exact_unlearn_info" in grad_data:
        histories = grad_data["exact_unlearn_info"]["training_history"]
        final_losses = [
            history["loss"][-1] for history in histories if history.get("loss")
        ]
        final_accuracies = [
            history["accuracy"][-1]
            for history in histories
            if history.get("accuracy")
        ]
        logger.info("\n=== Per-request Exact Retraining Statistics ===")
        logger.info(f"Completed retrained checkpoints: {len(histories)}")
        if final_losses:
            logger.info(f"Mean final loss: {np.mean(final_losses):.4f}")
        if final_accuracies:
            logger.info(
                f"Mean final accuracy: {np.mean(final_accuracies):.2f}%"
            )


if __name__ == "__main__":
    logger = logging.getLogger()
    start = time.time()

    parser = argparse.ArgumentParser(description="Unified Unlearning Gradients Collection")

    # === Core Parameters ===
    parser.add_argument(
        "--unlearning_type",
        type=str,
        required=True,
        choices=["exact", "approximate"],
        help="Type of unlearning: exact (retraining) or approximate (gradient updates)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="model name",
        choices=model_class_dict.keys(),
    )
    parser.add_argument(
        "--ds",
        type=str,
        required=True,
        help="dataset",
        choices=ds_dict.keys(),
    )
    parser.add_argument(
        "--h_dim",
        type=int,
        required=True,
        help="hidden dimension",
    )

    # === Unlearning Parameters ===
    parser.add_argument("--forget_size", type=int, required=True, help="number of samples to forget")
    parser.add_argument("--seed", type=int, required=True, help="random seed for reproducibility")
    parser.add_argument("--artifact_tag", type=str, default=None,
                        help="Relative subdirectory for preserving multi-seed artifacts")
    parser.add_argument("--forget_indices_file", type=str, default=None, help="file containing specific forget indices")

    # For exact unlearning
    parser.add_argument("--epochs", type=int, required=True, help="training epochs for exact unlearning")
    parser.add_argument("--lr", type=float, required=True, help="learning rate for exact unlearning")
    parser.add_argument(
        "--train_batch_size_exact",
        type=int,
        required=True,
        help="training batch size for exact retraining; independent from forget-set batch_size",
    )

    # For approximate unlearning
    parser.add_argument("--unlearn_steps", type=int, required=True, help="number of unlearning steps for approximate method")
    parser.add_argument("--unlearn_lr", type=float, required=True, help="learning rate for approximate unlearning updates")
    parser.add_argument(
        "--unlearn_grad_clip", type=float, required=True,
        help="global norm bound for the combined equal-weight GDA direction; use 0 to disable",
    )

    # === Data Collection Parameters ===
    parser.add_argument("--batch_size", type=int, required=True, help="batch size")
    parser.add_argument("--n_batch", type=int, required=True, help="number of gradient batches to collect")

    # === Defense Parameters (DP) ===
    parser.add_argument("--C", type=float, required=True, help="clipping norm for DP")
    parser.add_argument("--sigma", type=float, required=True, help="noise level for DP")

    args = parser.parse_args()
    # Validation
    if args.unlearning_type == "exact" and args.epochs <= 0:
        parser.error("For exact unlearning, --epochs must be > 0")
    if args.unlearning_type == "approximate" and args.unlearn_steps <= 0:
        parser.error("For approximate unlearning, --unlearn_steps must be > 0")

    # Run locally
    collect_unlearning_grads(args)

    end = time.time()
    runtime = end - start
    logger.info(f"\nTotal Runtime: {runtime:.2f} s")
