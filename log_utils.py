import matplotlib.pyplot as plt
import numpy as np
from datasets import xshape_dict, ds_type_dict
from utils import read_pickle, write_pickle
import wandb
import PIL
import os
import pandas as pd
import logging
# from gradient_inversion_utils import attack_name_dict  # Removed - not needed
from torchvision.utils import make_grid
import torchvision.transforms as T
import time
from utils import wandb_entity

# Define attack_name_dict locally
attack_name_dict = {
    "cp": "CocktailPartyAttack",
    "gm": "GradientMatching",
    "default": "Unknown"
}


def remove_ticks(ax):
    plt.grid(False)
    ax.grid(False)
    ax.axes.xaxis.set_visible(False)
    ax.axes.yaxis.set_visible(False)


def get_pil_plot(X, ax_dim=3, max_images=16, ds="cifar10"):
    if X.shape[0] > max_images:
        X = X[:max_images]
    x_shape = [-1] + xshape_dict[ds]
    X = X.view(x_shape)

    X = X.cpu().numpy()
    n = X.shape[0]
    fig, ax = plt.subplots(1, n, figsize=(ax_dim * n, ax_dim))
    for i in range(n):
        img = np.rollaxis(X[i], 0, 3)
        img = (img - img.min()) / (img.max() - img.min())
        if n == 1:
            axi = ax
        else:
            axi = ax[i]
        axi.imshow(img)
        remove_ticks(axi)
    fig.canvas.draw()
    # Use buffer_rgba() instead of deprecated tostring_rgb()
    buf = fig.canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    pil_image = PIL.Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", 0, 1)
    # Convert RGBA to RGB
    pil_image = pil_image.convert("RGB")
    return pil_image


class TrainLog:
    def __init__(
        self,
        metrics,
        pkl_file,
        project="cpa_test",
        entity=wandb_entity,
        args=None,
        wandb_tags=None,
        dry_run=False,
    ):
        if dry_run:
            os.environ["WANDB_MODE"] = "dryrun"
        print("\n")
        wandb.init(entity=entity, project=project, tags=wandb_tags)
        print("\n")

        if args is not None:
            wandb.config.update(args)

        self.metrics = metrics
        self.pkl_file = pkl_file
        d = {metric: [] for metric in metrics}
        self.df = pd.DataFrame(d)
        self.step = 1

    def append(self, values=None, image_dict=None):
        self.df.loc[len(self.df)] = values
        d = {k: v for k, v in zip(self.metrics, values)}
        if image_dict is not None:
            transform = T.ToPILImage()
            for caption, images in image_dict.items():
                img_grid = make_grid(images)
                d[caption] = wandb.Image(transform(img_grid))
        wandb.log(d, step=self.step)
        self.step += 1

    def save_to_disk(self):
        self.df.to_pickle(self.pkl_file)


class AttackLog:
    def __init__(
        self,
        args=None,
        exp_path=None,
        project="cpa_test",
        entity=wandb_entity,
        model=None,
    ):
        self.args = args
        self.batch = 0
        self.iter = 0
        self.attack = args.attack
        self.model = model
        self.model_type = self.model.model_type
        self.attack_source_type = getattr(args, "attack_source_type", None)
        self.ds = args.ds
        self.ds_type = ds_type_dict[args.ds]
        self.attack_mode = "gi"
        self.restore_required = False
        self.attack_state = None
        self.rec_emb = None

        # Set up data structures to log results
        (
            self.tags_iter,
            self.tags_iter_fi,
            self.tags_batch,
            self.tags_batch_fi,
        ) = self.get_tags()

        self.df_iter = pd.DataFrame({tag: [] for tag in self.tags_iter})
        self.df_summary = pd.DataFrame({tag: [] for tag in self.tags_batch})
        self.rec_dict = {"inp": [], "emb": [], "rec_emb": [], "rec": []}

        self.results_iter_pkl_file = f"{exp_path}/{args.batch_size}_iter.pkl"
        self.results_summary_pkl_file = f"{exp_path}/{args.batch_size}_summary.pkl"
        self.ckpt_pkl_file = f"{exp_path}/{args.batch_size}_ckpt.pkl"
        self.rec_file = f"{exp_path}/{args.batch_size}_rec.pkl"

        self.df_iter_fi = self.df_summary_fi = None
        if self.tags_iter_fi is not None:
            self.df_iter_fi = pd.DataFrame({tag: [] for tag in self.tags_iter_fi})
            self.df_summary_fi = pd.DataFrame({tag: [] for tag in self.tags_batch_fi})
            self.results_iter_fi_pkl_file = f"{exp_path}/{args.batch_size}_fi_iter.pkl"
            self.results_summary_fi_pkl_file = (
                f"{exp_path}/{args.batch_size}_fi_summary.pkl"
            )

        self.logger = logging.getLogger()

        self.time_prev = time.time()
        self.wandb_id = None

        if self.args.fresh_start:
            self.restore_required = False
            if os.path.exists(self.ckpt_pkl_file):
                os.remove(self.ckpt_pkl_file)
        else:
            self.restore_required = self.check_preemption()

        # Wandb
        if args.dry_run:
            os.environ["WANDB_MODE"] = "dryrun"
        wandb_run_tags = [args.ds, args.model, self.attack, str(args.batch_size)]
        self.logger.info("\n")
        wandb.init(
            entity=entity, project=project, tags=wandb_run_tags, id=self.wandb_id
        )
        self.logger.info(f"\nWandb: {wandb.run.get_url()}")
        self.logger.info(f"\nexp_path: {exp_path}")

        if self.wandb_id is None:
            self.wandb_id = wandb.run.id
        if args is not None:
            wandb.config.update(args)

    def check_preemption(self):
        if os.path.exists(self.ckpt_pkl_file):
            ckpt = read_pickle(self.ckpt_pkl_file)
            self.wandb_id = ckpt["wandb_id"]
            self.batch = ckpt["batch"]
            self.iter = ckpt["iter"]
            self.attack_mode = ckpt["attack_mode"]
            self.df_iter = ckpt["df_iter"]
            self.df_summary = ckpt["df_summary"]
            self.df_iter_fi = ckpt["df_iter_fi"]
            self.df_summary_fi = ckpt["df_summary_fi"]
            self.rec_dict = ckpt["rec_dict"]
            self.attack_state = ckpt["attack_state"]
            self.rec_emb = ckpt["rec_emb"]
            self.logger.info(
                f"\n--Restoring from Checkpoint batch: {self.batch} iter: {self.iter} attack mode:"
                f" {self.attack_mode}--\n"
            )
            return True
        return False

    def checkpoint(self, attack_state=None):
        ckpt = {
            "wandb_id": self.wandb_id,
            "batch": self.batch,
            "iter": self.iter,
            "attack_mode": self.attack_mode,
            "df_iter": self.df_iter,
            "df_summary": self.df_summary,
            "df_iter_fi": self.df_iter_fi,
            "df_summary_fi": self.df_summary_fi,
            "rec_dict": self.rec_dict,
            "attack_state": attack_state,
            "rec_emb": self.rec_emb,
        }
        write_pickle(ckpt, self.ckpt_pkl_file)

    def update_batch(self, batch, inp=None, emb=None, grads=None, fi=False):
        if self.restore_required:
            return
        self.batch = batch

        if fi:
            self.logger.info(
                "\n===Starting Feature Inversion on batch:"
                f" {batch} with batch_size: {self.args.batch_size} and"
                f" n_iter={self.args.n_iter_fi}===\n"
            )
            d = {"batch": self.batch}
            d["S"] = wandb.Image(get_pil_plot(inp, ds=self.ds))
            wandb.log(d)
        else:
            if self.ds_type == "image":
                d = {"batch": self.batch}
                d["S"] = wandb.Image(get_pil_plot(inp, ds=self.ds))
                if self.attack == "cp" and self.model_type == "fc":
                    X = grads[self.model.attack_index]
                    x_numel = int(np.prod(xshape_dict[self.args.ds]))
                    if X.ndim >= 2 and X.shape[-1] == x_numel:
                        X = X.reshape([-1] + xshape_dict[self.args.ds])
                        d["X"] = wandb.Image(get_pil_plot(X, ds=self.ds))
                wandb.log(d)
            self.logger.info(
                f"\n===Starting {attack_name_dict[self.attack]} on batch:"
                f" {batch} with batch_size: {self.args.batch_size} and"
                f" n_iter={self.args.n_iter}===\n"
            )

    def update_iter(self, iter, rec, loss_dict, eval_dict, print_val=True, fi=False):

        self.attack_mode = "fi" if fi else "gi"

        self.iter = iter
        time_per_interval = time.time() - self.time_prev
        batch_iter_dict = {
            "batch": self.batch,
            "iter": self.iter,
            "time": int(time_per_interval),
        }

        self.time_prev = time.time()
        combined_dict = {**batch_iter_dict, **loss_dict, **eval_dict}
        values = []
        tags = self.tags_iter_fi if fi else self.tags_iter

        for k in tags:
            values.append(combined_dict[k])

        if fi:
            self.df_iter_fi.loc[len(self.df_iter_fi)] = values
        else:
            self.df_iter.loc[len(self.df_iter)] = values

        d = {k: v for k, v in zip(tags, values)}

        if print_val == True:
            self.logger.info(
                "  ".join("{}: {}".format(k, round(v, 3)) for k, v in d.items())
            )

        if self.ds_type == "image" and rec.ndim == 4 and (
            self.attack == "gm" or self.model_type == "fc" or fi
        ):
            d["S_hat"] = wandb.Image(get_pil_plot(rec, ds=self.ds))

        wandb.log(d)

    def update_summary(self, eval_dict, fi=False):
        tags = self.tags_batch_fi if fi else self.tags_batch

        tags_nobatch = tags.copy()
        tags_nobatch.remove("batch")
        for vals in zip(*[eval_dict[k] for k in tags_nobatch]):
            vals = [self.batch] + list(vals)
            if fi:
                self.df_summary_fi.loc[len(self.df_summary_fi)] = vals
            else:
                self.df_summary.loc[len(self.df_summary)] = vals

    def save_to_disk(self):
        self.df_iter.to_pickle(self.results_iter_pkl_file)
        self.df_summary.to_pickle(self.results_summary_pkl_file)
        write_pickle(self.rec_dict, self.rec_file)

        if self.tags_iter_fi is not None:
            self.df_iter_fi.to_pickle(self.results_iter_fi_pkl_file)
            self.df_summary_fi.to_pickle(self.results_summary_fi_pkl_file)

        # Save simplified summary to txt file with only MSE, PSNR, LPIPS
        self._save_simplified_log()

        if os.path.exists(self.ckpt_pkl_file):
            os.remove(self.ckpt_pkl_file)

    def _save_simplified_log(self):
        """Save simplified log with only MSE, PSNR, LPIPS metrics to txt file"""
        try:
            # Create simplified log file path
            exp_dir = os.path.dirname(self.results_summary_pkl_file)
            txt_log_path = f"{exp_dir}/{self.args.batch_size}_simplified_results.txt"

            with open(txt_log_path, 'w') as f:
                f.write("=== CPA Attack Results (Simplified) ===\n")
                f.write(f"Dataset: {self.args.ds}\n")
                f.write(f"Model: {self.args.model}\n")
                f.write(f"Attack: {self.attack}\n")
                f.write(f"Batch size: {self.args.batch_size}\n")
                f.write("=" * 50 + "\n\n")

                # Process main gradient inversion results
                if not self.df_summary.empty and 'psnr' in self.df_summary.columns:
                    f.write("GRADIENT INVERSION RESULTS:\n")
                    self._write_metrics_to_txt(f, self.df_summary, ['mse', 'psnr', 'lpips'])
                    f.write("\n")

                # Process feature inversion results if available
                if self.df_summary_fi is not None and not self.df_summary_fi.empty and 'psnr' in self.df_summary_fi.columns:
                    f.write("FEATURE INVERSION RESULTS:\n")
                    self._write_metrics_to_txt(f, self.df_summary_fi, ['mse', 'psnr', 'lpips'])

            self.logger.info(f"Simplified results saved to: {txt_log_path}")

        except Exception as e:
            self.logger.warning(f"Failed to save simplified log: {e}")

    def _write_metrics_to_txt(self, f, df, metrics_to_log):
        """Write specific metrics to txt file"""
        for metric in metrics_to_log:
            if metric in df.columns:
                values = df[metric].dropna()
                if len(values) > 0:
                    f.write(f"{metric.upper()}:\n")
                    if metric == 'psnr':
                        f.write(f"  Mean: {values.mean():.2f} dB\n")
                        f.write(f"  Std:  {values.std():.2f} dB\n")
                        f.write(f"  Best: {values.max():.2f} dB\n")
                        f.write(f"  Worst: {values.min():.2f} dB\n")
                    elif metric == 'mse':
                        f.write(f"  Mean: {values.mean():.6f}\n")
                        f.write(f"  Std:  {values.std():.6f}\n")
                        f.write(f"  Best: {values.min():.6f}\n")  # Lower is better for MSE
                        f.write(f"  Worst: {values.max():.6f}\n")
                    elif metric == 'lpips':
                        f.write(f"  Mean: {values.mean():.6f}\n")
                        f.write(f"  Std:  {values.std():.6f}\n")
                        f.write(f"  Best: {values.min():.6f}\n")  # Lower is better for LPIPS
                        f.write(f"  Worst: {values.max():.6f}\n")
                    f.write("\n")

    def get_tags(self):
        tags_iter_fi = None
        tags_batch_fi = None

        if self.args.attack == "gm":
            if self.ds_type == "image":
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_cd",
                    "loss_tv",
                    "mse",
                    "psnr",
                    "ssim",
                    "lpips",
                    "time",
                ]
                tags_batch = ["batch", "mse", "psnr", "ssim", "lpips"]
            else:
                tags_iter = ["batch", "iter", "loss", "loss_cd", "cs"]
                tags_batch = ["batch", "cs"]
        elif self.args.attack == "cp":
            # *** START MODIFICATION: Replace 'loss_ne' with 'loss_ica' for consistency ***
            if self.ds_type == "image" and self.model_type == "fc" and self.attack_source_type != "emb":
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_ica",
                    "loss_decor",
                    "loss_w_norm",
                    "loss_tv",
                    "mse",
                    "psnr",
                    "ssim",
                    "lpips",
                    "time",
                ]
                tags_batch = ["batch", "mse", "psnr", "ssim", "lpips"]
            elif self.ds_type == "image" and self.model_type == "fc" and self.attack_source_type == "emb":
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_ica",
                    "loss_decor",
                    "loss_w_norm",
                    "loss_nv",
                    "loss_l1",
                    "cs",
                    "feature_nmse",
                    "feature_r2",
                    "time",
                ]
                tags_iter_fi = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_fi",
                    "loss_tv",
                    "loss_gm",
                    "mse",
                    "psnr",
                    "ssim",
                    "lpips",
                    "time",
                ]
                tags_batch = ["batch", "cs", "feature_nmse", "feature_r2"]
                tags_batch_fi = ["batch", "mse", "psnr", "ssim", "lpips"]
            elif self.ds_type == "image" and self.model_type == "conv":
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_ica",
                    "loss_decor",
                    "loss_w_norm",
                    "loss_nv",
                    "loss_l1",
                    "cs",
                    "feature_nmse",
                    "feature_r2",
                    "time",
                ]
                tags_iter_fi = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_fi",
                    "loss_tv",
                    "loss_gm",
                    "mse",
                    "psnr",
                    "ssim",
                    "lpips",
                    "time",
                ]
                tags_batch = ["batch", "cs", "feature_nmse", "feature_r2"]
                tags_batch_fi = ["batch", "mse", "psnr", "ssim", "lpips"]
            else:  # text
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "loss_ica",
                    "loss_decor",
                    "loss_w_norm",
                    "cs",
                    "time",
                ]
                tags_iter_fi = [
                    "batch",
                    "iter",
                    "loss",
                    "time",
                ]
                tags_batch = ["batch", "cs"]
                tags_batch_fi = ["batch"]
            # *** END MODIFICATION ***
        elif self.args.attack == "inverting_gradients":
            if self.ds_type == "image":
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "mse",
                    "psnr",
                    "ssim",
                    "lpips",
                    "time",
                ]
                tags_batch = ["batch", "mse", "psnr", "ssim", "lpips"]
            else:  # text
                tags_iter = [
                    "batch",
                    "iter",
                    "loss",
                    "cs",
                    "time",
                ]
                tags_batch = ["batch", "cs"]
        return tags_iter, tags_iter_fi, tags_batch, tags_batch_fi

    def update_rec(self, inp, emb, rec_emb, rec):
        self.rec_dict["inp"].append(inp)
        self.rec_dict["emb"].append(emb)
        self.rec_dict["rec_emb"].append(rec_emb)
        self.rec_dict["rec"].append(rec)
