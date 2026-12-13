#!/usr/bin/env python3
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
import torch

from datasets import ds_mean, ds_std
from models import get_attack_layer_input, get_model


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def load_evaluator_model(dataset, h_dim, device):
    """Load one fixed model so the full reference gallery shares a feature space."""
    checkpoint = f"exp/{dataset}/convnet/model.pt"
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Semantic evaluator checkpoint was not found: {checkpoint}"
        )
    model = get_model("convnet", dataset, h_dim=h_dim, load_path=checkpoint)
    return model.to(device).eval()


def topk_accuracy(logits, labels, k):
    k = min(k, logits.shape[1])
    return logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1)


def evaluate(path, device):
    payload = load_pickle(path)
    dataset = payload["dataset"]
    regime = payload["regime"]
    batch_size = int(payload["batch_size"])
    if payload.get("h_dim") is None:
        raise ValueError(f"Recovery artifact lacks h_dim metadata: {path}")
    run_h_dim = int(payload["h_dim"])
    evaluator_path = payload.get("evaluator_file")
    if not evaluator_path:
        raise ValueError(f"Recovery artifact lacks evaluator_file metadata: {path}")
    if not os.path.exists(evaluator_path):
        raise FileNotFoundError(f"Evaluator sidecar not found: {evaluator_path}")
    evaluator_payload = load_pickle(evaluator_path)
    labels_by_batch = evaluator_payload["y_forget"]
    true_by_batch = evaluator_payload["x_forget"]
    # Use the same original checkpoint for all requests and both regimes.
    # This keeps the 10n reference gallery in one representation space.
    model = load_evaluator_model(dataset, run_h_dim, device)
    mean = torch.tensor(ds_mean[dataset], device=device).view(1, 3, 1, 1)
    std = torch.tensor(ds_std[dataset], device=device).view(1, 3, 1, 1)

    all_true_features, all_rec_features = [], []
    all_labels, all_psnr = [], []
    all_true_logits, all_rec_logits = [], []
    for true_np, rec_np, labels_np in zip(
        true_by_batch, payload["rec"], labels_by_batch
    ):
        rec = torch.as_tensor(rec_np, dtype=torch.float32, device=device)
        recovered_count = rec.shape[0]
        true_normalized = torch.as_tensor(
            true_np[:recovered_count], dtype=torch.float32, device=device
        )
        labels = torch.as_tensor(
            labels_np[:recovered_count], dtype=torch.long, device=device
        )
        if true_normalized.shape[0] != recovered_count:
            raise ValueError("Recovery batch is larger than its evaluator reference batch")
        true = (true_normalized * std + mean).clamp(0, 1)
        with torch.no_grad():
            true_logits, true_features = get_attack_layer_input(
                model, true_normalized, model.attack_index
            )
            rec_logits, rec_features = get_attack_layer_input(
                model, (rec - mean) / std, model.attack_index
            )
            mse = ((rec - true) ** 2).flatten(1).mean(1)
            psnr = -10 * torch.log10(mse.clamp_min(1e-12))
        all_true_features.append(true_features)
        all_rec_features.append(rec_features)
        all_true_logits.append(true_logits)
        all_rec_logits.append(rec_logits)
        all_labels.append(labels)
        all_psnr.append(psnr)

    true_features = torch.cat(all_true_features)
    rec_features = torch.cat(all_rec_features)
    true_logits = torch.cat(all_true_logits)
    rec_logits = torch.cat(all_rec_logits)
    labels = torch.cat(all_labels)
    psnr = torch.cat(all_psnr)
    true_unit = torch.nn.functional.normalize(true_features, dim=1)
    rec_unit = torch.nn.functional.normalize(rec_features, dim=1)
    similarity = rec_unit @ true_unit.T
    target = torch.arange(similarity.shape[0], device=device)
    recall1 = similarity.topk(1, dim=1).indices.eq(target[:, None]).any(dim=1)
    recall5 = similarity.topk(min(5, similarity.shape[1]), dim=1).indices.eq(
        target[:, None]
    ).any(dim=1)
    rec_top1 = topk_accuracy(rec_logits, labels, 1)
    rec_top5 = topk_accuracy(rec_logits, labels, 5)
    true_top1 = topk_accuracy(true_logits, labels, 1)
    rows = []
    for index in range(labels.numel()):
        rows.append(
            {
                "sample": index,
                "label": int(labels[index]),
                "psnr": float(psnr[index]),
                "rec_top1": int(rec_top1[index]),
                "rec_top5": int(rec_top5[index]),
                "retrieval_r1": int(recall1[index]),
                "retrieval_r5": int(recall5[index]),
            }
        )
    frame = pd.DataFrame(rows)
    out_dir = os.path.dirname(path)
    frame.to_csv(os.path.join(out_dir, "semantic_per_sample.csv"), index=False)
    bins = [-np.inf, 10, 12, 14, np.inf]
    frame["psnr_bin"] = pd.cut(frame.psnr, bins=bins)
    by_bin = frame.groupby("psnr_bin", observed=True)[
        ["rec_top1", "rec_top5", "retrieval_r1", "retrieval_r5"]
    ].agg(["count", "mean"])
    by_bin.to_csv(os.path.join(out_dir, "semantic_by_psnr.csv"))
    summary = {
        "dataset": dataset,
        "regime": "Exact+O" if regime == "exact" else "Approximate",
        "batch_size": batch_size,
        "n": len(frame),
        "psnr": frame.psnr.mean(),
        "original_model_top1": float(true_top1.float().mean()),
        "reconstruction_top1": frame.rec_top1.mean(),
        "reconstruction_top5": frame.rec_top5.mean(),
        "retrieval_r1": frame.retrieval_r1.mean(),
        "retrieval_r5": frame.retrieval_r5.mean(),
        "random_retrieval_r1": 1 / len(frame),
        "random_retrieval_r5": min(5 / len(frame), 1),
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(out_dir, "semantic_summary.csv"), index=False
    )
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(
        glob.glob(
            "exp/*/convnet/*unlearning_attack/**/*_rec.pkl",
            recursive=True,
        )
    )
    summaries = []
    for path in paths:
        payload = load_pickle(path)
        if "evaluator_file" not in payload:
            continue
        summaries.append(
            evaluate(path, device)
        )
    pd.DataFrame(summaries).to_csv("semantic_leakage_summary.csv", index=False)
    print(f"SEMANTIC EVALUATION COMPLETE: {len(summaries)} run(s)", flush=True)


if __name__ == "__main__":
    main()
