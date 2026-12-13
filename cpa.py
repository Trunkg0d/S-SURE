import torch
import torch.nn.functional as F
import os
import numpy as np
from utils import get_device, read_pickle, write_pickle, get_opt, get_sch
from datasets import ds_type_dict, xshape_dict


def _get_attack_run_name(args):
    if getattr(args, "unlearning_type", None) == "exact":
        base_name = f"{args.attack}_forget{args.forget_size}_epochs{args.epochs}"
    else:
        base_name = f"{args.attack}_forget{args.forget_size}_steps{args.unlearn_steps}"

    if getattr(args, "exp_name", None):
        return f"{base_name}/{args.exp_name}"
    return base_name


class UnlearningCocktailPartyAttack:
    def __init__(self, model, grads, labels, args, batch_id=0):
        """Initialize the Unlearning Cocktail Party Attack"""
        self.model = model
        self.grads = grads
        self.labels = labels
        self.args = args
        self.batch_id = batch_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Parameters from args
        self.n_comp = args.batch_size
        self.n_iter = args.n_iter
        self.lr = args.lr
        self.tv = args.tv
        self.l1 = args.l1
        self.nv = args.nv
        self.ica_weight = args.ica_weight
        self.decor = args.decor
        self.T = args.T
        self.ds = args.ds
        self.ica_objective = args.ica_objective
        self.w_norm_reg = args.w_norm_reg
        self.w_l1_reg = args.w_l1_reg
        self.w_nuclear_reg = args.w_nuclear_reg
        self.w_ortho_reg = args.w_ortho_reg

        # Other parameters
        self.sigma = args.sigma * args.C
        self.eps = torch.tensor(1e-20, device=self.device)
        self.a = args.contrast_scale
        self.ica_grad_clip = args.ica_grad_clip

        # Use the exact output namespace selected by unlearning_attack.py so
        # whitening caches cannot leak across artifact tags or seeds.
        exp_path = getattr(args, "attack_exp_path", None)
        if exp_path is None:
            if getattr(args, "unlearning_type", None) == "exact":
                base_path = f"./exp/{args.ds}/{args.model}/exact_unlearning_attack"
            else:
                base_path = f"./exp/{args.ds}/{args.model}/unlearning_attack"
            artifact_tag = (getattr(args, "artifact_tag", None) or "").strip("/")
            if artifact_tag:
                base_path = os.path.join(base_path, os.path.normpath(artifact_tag))
            exp_path = os.path.join(base_path, _get_attack_run_name(args))
        os.makedirs(exp_path, exist_ok=True)

        self.w_pkl_file = f"{exp_path}/w_{self.n_comp}_{batch_id}.pkl"

        if hasattr(model, 'attack_index'):
            self.X = grads[model.attack_index]
        else:
            self.X = grads[0] if isinstance(grads, list) else grads["grad_diff"]

        # Check for NaN in input gradients
        if torch.isnan(self.X).any() or torch.isinf(self.X).any():
            print(f"Warning: Input gradients contain NaN or Inf. Attempting to clean...")
            self.X = torch.nan_to_num(self.X, nan=0.0, posinf=1e6, neginf=-1e6)

        self.X_zc, self.X_mu = self.zero_center(self.X)

        # Try to load existing whitening data
        need_recompute = False
        if os.path.exists(self.w_pkl_file) and not getattr(args, "fresh_start", False):
            try:
                w_data = read_pickle(self.w_pkl_file)
                self.X_w, self.W_w = w_data["X_w"].to(self.device), w_data["W_w"].to(self.device)

                # Validate loaded data
                if torch.isnan(self.X_w).any() or torch.isinf(self.X_w).any():
                    print(f"Warning: Loaded X_w contains NaN or Inf. Recomputing whitening...")
                    need_recompute = True
                elif torch.isnan(self.W_w).any() or torch.isinf(self.W_w).any():
                    print(f"Warning: Loaded W_w contains NaN or Inf. Recomputing whitening...")
                    need_recompute = True
                else:
                    print(f"loaded w data from {self.w_pkl_file}")
            except Exception as e:
                print(f"Error loading whitening data: {e}. Recomputing...")
                need_recompute = True
        else:
            need_recompute = True

        if need_recompute:
            self.X_w, self.W_w = self.whiten(self.X_zc)
            write_pickle(
                {"X_w": self.X_w.detach().cpu(), "W_w": self.W_w.detach().cpu()},
                self.w_pkl_file,
            )

        # Update n_comp based on actual X_w shape after whitening
        actual_n_comp = self.X_w.shape[0]
        if actual_n_comp != self.n_comp:
            print(f"Warning: Expected {self.n_comp} components but got {actual_n_comp}. Adjusting...")
            self.n_comp = actual_n_comp
            # Also update inp_shape to match new n_comp
            if ds_type_dict[self.ds] == "image" and self.model.model_type == "fc":
                self.inp_shape = [self.n_comp] + xshape_dict[self.ds]
            else:
                self.inp_shape = [self.n_comp, -1]

        self.U = torch.empty(
            [self.n_comp, self.n_comp],
            dtype=torch.float,
            requires_grad=True,
            device=self.device,
        )
        torch.nn.init.eye_(self.U)
        param_list = [self.U]

        self.opt = get_opt(param_list, self.args.opt, lr=self.args.lr)
        self.sch = get_sch(self.args.sch, self.opt, epochs=self.args.n_iter)
        self.start_iter = 0

        self.set_inp_type()

    def _project_unit_rows(self):
        """Project each ICA row onto the unit sphere in place."""
        with torch.no_grad():
            row_norms = self.U.norm(dim=-1, keepdim=True)
            zero_rows = row_norms.squeeze(-1) <= self.eps
            if zero_rows.any():
                zero_indices = zero_rows.nonzero(as_tuple=False).flatten()
                self.U[zero_indices] = 0.0
                self.U[zero_indices, zero_indices % self.n_comp] = 1.0
                row_norms = self.U.norm(dim=-1, keepdim=True)
            self.U.div_(row_norms.clamp_min(self.eps))

    def set_inp_type(self):
        x_dim = int(np.prod(xshape_dict[self.ds])) if ds_type_dict[self.ds] == "image" else None
        if ds_type_dict[self.ds] == "image" and self.X.shape[-1] == x_dim:
            self.inp_type = "image"
            self.inp_shape = [self.n_comp] + xshape_dict[self.ds]
        else:
            self.inp_type = "emb"
            self.inp_shape = [self.n_comp, -1]

    def total_variation(self, x):
        dx = torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:]))
        dy = torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
        return dx + dy

    def make_dict(self, keys, vals):
        return {k: v.cpu().detach().item() for k, v in zip(keys, vals)}

    def zero_center(self, x):
        x_mu = x.mean(dim=-1, keepdims=True)
        return x - x_mu, x_mu

    def whiten(self, x):
        # Ensure x is 2D: (n_components, n_samples)
        if x.dim() == 1:
            # If 1D, reshape to (1, n_samples) assuming it's a single component
            x = x.unsqueeze(0)

        # Check if we have enough samples
        if x.shape[1] < 2:
            # Not enough samples for covariance computation
            print(f"Warning: Only {x.shape[1]} samples, skipping whitening")
            W_w = torch.eye(x.shape[0], device=self.device)
            return x, W_w

        cov = torch.matmul(x, x.T) / (x.shape[1] - 1)

        # Add small regularization to prevent singular matrix
        cov = cov + 1e-6 * torch.eye(cov.size(0), device=self.device)

        eig_vals, eig_vecs = torch.linalg.eig(cov)

        # Convert to real and absolute values
        eig_vals_real = eig_vals.real.abs()
        eig_vecs_real = eig_vecs.real

        topk_indices = torch.topk(eig_vals_real, min(self.n_comp, len(eig_vals_real)))[1]
        eig_vals = eig_vals[topk_indices]
        eig_vecs = eig_vecs_real[:, topk_indices]

        # Add epsilon to prevent division by zero
        eig_vals_sqrt_inv = (eig_vals.real.abs().sqrt() + 1e-8).reciprocal()

        W_w = torch.diag(eig_vals_sqrt_inv) @ eig_vecs.T
        W_w = W_w.float()
        X_w = W_w @ x

        return X_w, W_w

    def step(self):
        loss_ica = loss_decor = loss_nv = loss_tv = loss_l1 = loss_w_norm = loss_w_l1 = loss_w_nuclear = loss_w_ortho = torch.tensor(
            0.0, device=self.device
        )

        self.opt.zero_grad()

        # Check for NaN in the constrained ICA directions
        if torch.isnan(self.U).any():
            print(f"Warning: U has NaN values. Reinitializing...")
            torch.nn.init.eye_(self.U)

        # Rows are kept at unit norm by the post-update projection
        U = self.U

        # Check for NaN in X_w
        if torch.isnan(self.X_w).any():
            raise ValueError(f"X_w has NaN values")

        S_hat = torch.matmul(U, self.X_w)

        if torch.isnan(S_hat).any():
            print(f"NaN detected in S_hat. U norm: {self.U.norm()}, X_w norm: {self.X_w.norm()}")
            raise ValueError(f"S_hat has NaN")

        if self.ica_weight > 0:
            if self.ica_objective == 'negentropy':
                # More stable negentropy computation with clipping
                cosh_arg = torch.clamp(self.a * S_hat, min=-10, max=10)  # Prevent overflow
                cosh_val = torch.cosh(cosh_arg) + 1e-8
                log_cosh = torch.log(cosh_val)
                negentropy = (1 / self.a) * log_cosh.mean(dim=-1)
                loss_ica = -(negentropy ** 2).mean()
            elif self.ica_objective == 'kurtosis':
                kurtosis = torch.mean(S_hat ** 4, dim=-1) - 3 * (torch.mean(S_hat ** 2, dim=-1) ** 2)
                loss_ica = -torch.mean(kurtosis)
            else:
                loss_ica = torch.tensor(0.0, device=self.device)
        else:
            loss_ica = torch.tensor(0.0, device=self.device)

        # Unwhiten: reverse the whitening transformation
        # S_hat is (n_comp, n_samples), X_w is (n_comp, n_samples)
        # W_w is (n_comp, original_dim), X_mu is (original_dim, 1) or (original_dim,)
        # We need to add back the mean: W_w @ X_mu gives (n_comp, 1) or (n_comp,)

        # Ensure X_mu has the right shape for matmul
        if self.X_mu.numel() == 1:
            # X_mu is scalar (shouldn't happen but handle it)
            mu_contribution = self.X_mu * torch.ones_like(S_hat)
        else:
            # Reshape X_mu to column vector if needed
            X_mu_vec = self.X_mu.reshape(-1, 1) if self.X_mu.dim() == 1 else self.X_mu
            # Compute: W_w @ X_mu -> (n_comp, 1)
            W_w_mu = torch.matmul(self.W_w, X_mu_vec)
            # Then: U @ (W_w @ X_mu) -> (n_comp, 1)
            mu_contribution = torch.matmul(U, W_w_mu)
            # Broadcast to match S_hat shape
            mu_contribution = mu_contribution.squeeze(-1).unsqueeze(-1)

        S_hat_unwhitened = S_hat + mu_contribution

        if self.decor > 0:
            cos_matrix = torch.matmul(U, U.T).abs()
            loss_decor = (torch.exp(cos_matrix * self.T) - 1).mean()

        if self.inp_type == "image":
            if self.tv > 0 and self.nv == 0:
                loss_tv = self.total_variation(S_hat_unwhitened.view(self.inp_shape))
        else:
            loss_tv = torch.tensor(0.0, device=self.device)

        if self.nv > 0:
            loss_nv = torch.minimum(
                F.relu(-S_hat_unwhitened).norm(dim=-1), F.relu(S_hat_unwhitened).norm(dim=-1)
            ).mean()

        if self.l1 > 0:
            loss_l1 = torch.abs(S_hat_unwhitened).mean()

        if self.w_norm_reg > 0:
            W_eff = torch.matmul(U, self.W_w)
            loss_w_norm = torch.norm(W_eff, p='fro') ** 2

        # Optional L1 regularization on U
        if self.w_l1_reg > 0:
            loss_w_l1 = torch.norm(self.U, p=1)

        # Optional nuclear-norm regularization on U
        if self.w_nuclear_reg > 0:
            loss_w_nuclear = torch.norm(self.U, p='nuc')

        # Optional orthogonality regularization on U
        if self.w_ortho_reg > 0:
            U = self.U
            ortho_penalty = torch.norm(torch.mm(U, U.T) - torch.eye(U.size(0), device=self.device), p='fro') ** 2
            loss_w_ortho = ortho_penalty

        loss = (
            (self.ica_weight * loss_ica)
            + (self.decor * loss_decor)
            + (self.tv * loss_tv)
            + (self.nv * loss_nv)
            + (self.l1 * loss_l1)
            + (self.w_norm_reg * loss_w_norm)
            + (self.w_l1_reg * loss_w_l1)
            + (self.w_nuclear_reg * loss_w_nuclear)
            + (self.w_ortho_reg * loss_w_ortho)
        )

        # Check for NaN in loss before backward
        if torch.isnan(loss):
            print(f"Warning: Loss is NaN. loss_ica: {loss_ica}, loss_decor: {loss_decor}")
            raise ValueError("Loss is NaN")

        loss.backward()

        # Clip gradients to prevent explosion
        torch.nn.utils.clip_grad_norm_([self.U], max_norm=self.ica_grad_clip)

        self.opt.step()
        self._project_unit_rows()
        if self.sch:
            self.sch.step()

        loss_dict = self.make_dict(
            ["loss", "loss_ica", "loss_decor", "loss_tv", "loss_nv", "loss_l1", "loss_w_norm", "loss_w_l1", "loss_w_nuclear", "loss_w_ortho"],
            [loss, loss_ica, loss_decor, loss_tv, loss_nv, loss_l1, loss_w_norm, loss_w_l1, loss_w_nuclear, loss_w_ortho],
        )

        return loss_dict

    def get_rec(self):
        with torch.no_grad():
            U = self.U
            S_hat = torch.matmul(U, self.X_w)

            # Unwhiten - same logic as in step()
            if self.X_mu.numel() == 1:
                mu_contribution = self.X_mu * torch.ones_like(S_hat)
            else:
                X_mu_vec = self.X_mu.reshape(-1, 1) if self.X_mu.dim() == 1 else self.X_mu
                W_w_mu = torch.matmul(self.W_w, X_mu_vec)
                mu_contribution = torch.matmul(U, W_w_mu)
                mu_contribution = mu_contribution.squeeze(-1).unsqueeze(-1)

            S_hat = S_hat + mu_contribution
            S_hat = S_hat.detach().view(self.inp_shape)
            if self.inp_type == "image":
                S_hat = self.normalize_infer(S_hat)
        return S_hat

    def normalize_infer(self, inp):
        orig_shape = inp.shape
        n = orig_shape[0]
        inp = inp.view([n, -1])
        inp = (inp - inp.min(dim=-1, keepdim=True)[0]) / (
            inp.max(dim=-1, keepdim=True)[0] - inp.min(dim=-1, keepdim=True)[0] + 1e-20
        )
        inp = inp.view(orig_shape)
        return inp

    def get_attack_state(self):
        state_dict = {
            "U": self.U.detach().clone(),
            "opt": self.opt.state_dict(),
        }
        if self.sch is not None:
            state_dict["sch"] = self.sch.state_dict()
        return state_dict

    def set_attack_state(self, state_dict):
        self.U.data.copy_(state_dict["U"].to(self.device))
        self.opt.load_state_dict(state_dict["opt"])
        if self.sch is not None and "sch" in state_dict:
            self.sch.load_state_dict(state_dict["sch"])

def get_gi(attack, model, grads, labels, args, batch_id, attack_log=None):
    """Get gradient inversion attack object"""
    if attack == "cp":
        gi = UnlearningCocktailPartyAttack(model, grads, labels, args, batch_id)
        if attack_log is not None and attack_log.restore_required:
            if attack_log.attack_state is not None:
                gi.set_attack_state(attack_log.attack_state)
                gi.start_iter = attack_log.iter + 1
            attack_log.restore_required = False
        return gi
    else:
        raise ValueError(f"This script only supports the 'cp' (Cocktail Party) attack.")
