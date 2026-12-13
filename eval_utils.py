#!/usr/bin/env python3
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import torch
import torch.nn as nn
from torchmetrics.functional import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from utils import normalize


def hungarian_maximize(similarity_matrix):
    """Return the globally optimal one-to-one column assignment.

    This is the O(n^3) Hungarian algorithm for a square similarity matrix. It
    is kept local to avoid adding SciPy as a runtime dependency.
    """
    scores = similarity_matrix.detach().cpu().double().numpy()
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("Hungarian matching requires a square matrix")

    n = scores.shape[0]
    cost = scores.max() - scores
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        j0 = 0
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = np.empty(n, dtype=np.int64)
    for j in range(1, n + 1):
        assignment[p[j] - 1] = j - 1
    return assignment

# lpips requires inputs in the range [-1,1]
def normalize_lpips(x):
    return (x - 0.5) * 2


class Eval:
    def __init__(self, S, fix_order_method=None, ds="cifar10"):
        self.S = S
        self.device = S.device
        self.eps = 1e-20
        self.fix_order_method = fix_order_method
        self.n = self.S.shape[0]
        self.ds = ds

    def fix_order(self, S_hat):
        assert S_hat.shape[0] == self.n

        if self.fix_order_method is None:
            return S_hat
        elif self.fix_order_method == "ssim":
            scores = []
            for S_i in self.S.unsqueeze(1):
                for S_hat_i in S_hat.unsqueeze(1):
                    score = structural_similarity_index_measure(
                        S_hat_i, S_i, data_range=1.0
                    ).cpu().item()
                    scores.append(score)
            similarity_matrix = torch.tensor(
                np.array(scores), device=self.device
            ).view(self.n, self.n)
        elif self.fix_order_method == "lpips":
            scores = []
            for S_i in self.S.unsqueeze(1):
                for S_hat_i in S_hat.unsqueeze(1):
                    score = self.compute_lpips(
                        normalize_lpips(S_hat_i), normalize_lpips(S_i)
                    ).cpu().item()
                    scores.append(score)
            # Invert because lower LPIPS is better.
            similarity_matrix = -torch.tensor(
                np.array(scores), device=self.device
            ).view(self.n, self.n)
        elif self.fix_order_method == "cs":
            # Note: We are matching based on absolute value of cosine similarity.
            # Ideally this should be done only for CPA (where sign is not preserved) and not for GMA
            # CPA centers each mixture row, so ICA sources are also ambiguous up
            # to an additive offset. Match centered features accordingly.
            S_centered = self.S - self.S.mean(dim=-1, keepdim=True)
            S_hat_centered = S_hat - S_hat.mean(dim=-1, keepdim=True)
            S_unit = S_centered / S_centered.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            S_hat_unit = S_hat_centered / S_hat_centered.norm(
                dim=-1, keepdim=True
            ).clamp_min(self.eps)
            cs_matrix = torch.matmul(S_unit, S_hat_unit.T).abs()
            similarity_matrix = cs_matrix
        else:
            raise ValueError("Unknown method: ", self.fix_order_method)

        ordered_indices = hungarian_maximize(similarity_matrix)
        ordered_indices = torch.as_tensor(
            ordered_indices, dtype=torch.long, device=S_hat.device
        )
        S_hat_reordered = S_hat[ordered_indices]
        return S_hat_reordered



class ImageEval(Eval):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.S = normalize(self.S, method="ds", ds=self.ds)
        self.compute_lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(
            self.device
        )

    def __call__(self, S_hat):
        # Take only the first n samples to match the ground truth
        S_hat = S_hat[:self.n]
        S_hat = self.fix_order(S_hat)
        S_hat = S_hat + self.eps

        psnr_batch, ssim_batch, lpips_batch = [], [], []

        mse_batch = []
        for S_hat_i, S_i in zip(S_hat.unsqueeze(1), self.S.unsqueeze(1)):
            # Calculate MSE
            mse_batch.append(
                torch.nn.functional.mse_loss(S_hat_i.view(-1), S_i.view(-1)).cpu().item()
            )
            psnr_batch.append(
                peak_signal_noise_ratio(
                    S_hat_i.view(-1), S_i.view(-1), data_range=1.0
                ).cpu().item()
            )
            ssim_batch.append(
                structural_similarity_index_measure(
                    S_hat_i, S_i, data_range=1.0
                ).cpu().item()
            )
            lpips_batch.append(
                self.compute_lpips(normalize_lpips(S_hat_i), normalize_lpips(S_i))
                .cpu()
                .item()
            )

        metrics_batch = {
            "mse": mse_batch,
            "psnr": psnr_batch,
            "ssim": ssim_batch,
            "lpips": lpips_batch,
        }
        metrics_avg = {
            "mse": np.mean(mse_batch),
            "psnr": np.mean(psnr_batch),
            "ssim": np.mean(ssim_batch),
            "lpips": np.mean(lpips_batch),
        }

        return metrics_avg, metrics_batch, S_hat


class EmbEval(Eval):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cs = nn.CosineSimilarity(dim=0, eps=self.eps)

    def __call__(self, S_hat):
        S_hat = self.fix_order(S_hat)
        cs_batch, nmse_batch, r2_batch = [], [], []
        for S_hat_i, S_i in zip(S_hat, self.S):
            S_hat_centered = S_hat_i - S_hat_i.mean()
            S_centered = S_i - S_i.mean()
            cs_i = self.cs(S_hat_centered, S_centered).abs()
            # ICA sources are identifiable only up to offset, scale, and sign.
            # Center first, then fit the least-squares scale for error metrics.
            scale = torch.sum(S_hat_centered * S_centered) / torch.sum(
                S_hat_centered ** 2
            ).clamp_min(self.eps)
            S_hat_aligned = scale * S_hat_centered + S_i.mean()
            residual = torch.sum((S_hat_aligned - S_i) ** 2)
            energy = torch.sum(S_i ** 2).clamp_min(self.eps)
            centered_energy = torch.sum((S_i - S_i.mean()) ** 2).clamp_min(self.eps)
            cs_batch.append(cs_i.cpu().item())
            nmse_batch.append((residual / energy).cpu().item())
            r2_batch.append((1.0 - residual / centered_energy).cpu().item())

        metrics_batch = {
            "cs": cs_batch,
            "feature_nmse": nmse_batch,
            "feature_r2": r2_batch,
        }
        metrics_avg = {
            "cs": np.mean(cs_batch),
            "feature_nmse": np.mean(nmse_batch),
            "feature_r2": np.mean(r2_batch),
        }

        return metrics_avg, metrics_batch, S_hat


def get_eval(
    inp,
    emb,
    model_type,
    ds_type,
    attack,
    fi=False,
    source_type=None,
    ds="cifar10",
):
    if attack == "gm":
        if ds_type == "image":
            eval = ImageEval(
                inp,
                fix_order_method="ssim",
                ds=ds,
            )
        else:
            eval = EmbEval(inp, fix_order_method="cs")
    else:
        if ds_type == "image":
            if fi:
                eval = ImageEval(inp, fix_order_method=None, ds=ds)
            elif source_type == "emb":
                eval = EmbEval(emb, fix_order_method="cs")
            elif model_type == "fc":
                eval = ImageEval(inp, fix_order_method="ssim", ds=ds)
            elif fi is False:  # model_type is "conv"
                eval = EmbEval(emb, fix_order_method="cs")
        else:  # Text
            eval = EmbEval(inp, fix_order_method="cs")

    return eval
