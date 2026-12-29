"""Single unified script to evaluate ANY checkpoint listed in `results/checkpoints.csv` on VAL or TEST.

Required by Project Brief (p. 7):
  "Keep the weights of every model in your tables in cloud storage, list them with their SHA-256
   hashes in results/checkpoints.csv, and provide one script that evaluates a listed checkpoint on
   VAL or TEST. In the oral assessment you may be asked to reproduce any number in your tables."

Usage:
  PYTHONPATH=src python -m eval.eval_checkpoint --model-id vae_z128 --checkpoint /path/to/vae_z128_final.pt --split val
  PYTHONPATH=src python -m eval.eval_checkpoint --model-id m1_finetuned_encoder_t01 --checkpoint /path/to/best.pt --split test
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from classifiers.m2_models import build_m2_classifier
from classifiers.models import (
    EncoderClassifier,
    LinearProbe,
    MLPProbe,
    build_pretrained_resnet18,
)
from classifiers.train import evaluate_classifier
from common.data import (
    T12ImageDataset,
    compute_train_channel_stats,
    get_shared_image_transforms,
    load_dataset_arrays,
)
from common.tracking import sha256_file
from latent.analyze import encode_latent_means, load_selected_vae
from vae.evaluate import evaluate_vae
from vae.model import VAE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def lookup_checkpoint_row(checkpoints_csv: Path, model_id: str) -> dict[str, str]:
    if not checkpoints_csv.is_file():
        raise FileNotFoundError(f"Missing {checkpoints_csv}")
    with checkpoints_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("model_id") == model_id:
                return row
    raise KeyError(f"model_id {model_id!r} not found in {checkpoints_csv}")


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Evaluate any listed checkpoint on VAL or TEST and verify SHA-256.")
    p.add_argument("--model-id", required=True, help="model_id listed in results/checkpoints.csv")
    p.add_argument("--checkpoint", type=Path, required=True, help="Local path to downloaded .pt checkpoint")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--checkpoints-csv", type=Path, default=repo_root / "results" / "checkpoints.csv")
    p.add_argument("--vae-checkpoint", type=Path, default=None, help="Required only when evaluating linear/mlp probes")
    p.add_argument("--skip-sha-check", action="store_true")
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args(argv)

    row = lookup_checkpoint_row(args.checkpoints_csv, args.model_id)
    actual_sha = sha256_file(args.checkpoint)
    expected_sha = row.get("sha256", "").strip()
    sha_match = (expected_sha == "" or actual_sha == expected_sha)
    if not sha_match and not args.skip_sha_check:
        raise ValueError(
            f"SHA-256 mismatch for {args.model_id}!\n  expected: {expected_sha}\n  actual:   {actual_sha}"
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arrays = load_dataset_arrays(args.data, include_test=(args.split == "test"))
    x_eval_u8 = arrays[f"x_{args.split}"]
    y_eval_np = arrays[f"y_{args.split}"]

    raw = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw

    model_type = row.get("model_type") or ("vae" if args.model_id.startswith("vae_") else "")
    if model_type in ("vae", "vae_gan") or args.model_id.startswith("vae_"):
        latent_dim = int(row.get("latent_dim") or state_dict["encoder.fc_mu.weight"].shape[0])
        model = VAE(latent_dim=latent_dim).to(dev)
        model.load_state_dict(state_dict)
        x_eval_t = torch.from_numpy(x_eval_u8).permute(0, 3, 1, 2).float().div_(255.0)
        metrics = evaluate_vae(model, x_eval_t, device=dev, batch_size=args.batch_size)
    else:
        if model_type in ("linear_probe", "mlp_probe"):
            if args.vae_checkpoint is None:
                raise ValueError("--vae-checkpoint is required to evaluate frozen-encoder probes.")
            vae = load_selected_vae(args.vae_checkpoint, device=dev)
            x_eval_t = torch.from_numpy(x_eval_u8).permute(0, 3, 1, 2).float().div_(255.0)
            mu_eval = torch.from_numpy(encode_latent_means(vae, x_eval_t, device=dev)).float()
            loader = DataLoader(TensorDataset(mu_eval, torch.from_numpy(y_eval_np).long()), batch_size=args.batch_size)
            if model_type == "linear_probe":
                model = LinearProbe(latent_dim=vae.latent_dim).to(dev)
            else:
                hidden_dim = int(state_dict["net.0.weight"].shape[0])
                model = MLPProbe(latent_dim=vae.latent_dim, hidden_dim=hidden_dim).to(dev)
            model.load_state_dict(state_dict)
        elif model_type in ("finetuned_encoder", "supervised_baseline"):
            latent_dim = int(state_dict["encoder.fc_mu.weight"].shape[0])
            model = EncoderClassifier(latent_dim=latent_dim).to(dev)
            model.load_state_dict(state_dict)
            mean, std = compute_train_channel_stats(arrays["x_train"])
            tf = get_shared_image_transforms(False, mean, std, image_size=64)
            loader = DataLoader(T12ImageDataset(x_eval_u8, y_eval_np, transform=tf), batch_size=args.batch_size)
        elif model_type == "pretrained_resnet18":
            model = build_pretrained_resnet18().to(dev)
            model.load_state_dict(state_dict)
            tf = get_shared_image_transforms(False, IMAGENET_MEAN, IMAGENET_STD, image_size=224)
            loader = DataLoader(T12ImageDataset(x_eval_u8, y_eval_np, transform=tf), batch_size=args.batch_size)
        elif model_type in ("resnet_small", "efficient_cnn", "vit_small"):
            model_cfg: dict = {}
            run_json = args.checkpoints_csv.parent / "runs" / f"{args.model_id}.json"
            if run_json.is_file():
                rec = json.loads(run_json.read_text(encoding="utf-8"))
                model_cfg = dict(rec.get("config") or {})
            sel_clf_json = args.checkpoints_csv.parent / "selected_m2_classifier.json"
            if not any(k in model_cfg for k in ("base_channels", "width_mult", "embed_dim")) and sel_clf_json.is_file():
                sel = json.loads(sel_clf_json.read_text(encoding="utf-8"))
                if sel.get("model_name") == model_type:
                    model_cfg.update(sel.get("model_config") or {})
            if model_type == "resnet_small" and "base_channels" not in model_cfg and "stem.0.weight" in state_dict:
                model_cfg["base_channels"] = int(state_dict["stem.0.weight"].shape[0])
            model = build_m2_classifier(model_type, model_cfg).to(dev)
            model.load_state_dict(state_dict)
            mean, std = compute_train_channel_stats(arrays["x_train"])
            tf = get_shared_image_transforms(False, mean, std, image_size=64)
            loader = DataLoader(T12ImageDataset(x_eval_u8, y_eval_np, transform=tf), batch_size=args.batch_size)
        else:
            raise ValueError(f"Unsupported model_type {model_type!r} for model_id {args.model_id!r}")

        metrics = evaluate_classifier(model, loader, device=dev)

    output = {
        "model_id": args.model_id,
        "model_type": model_type or "vae",
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "sha256": actual_sha,
        "sha256_verified": sha_match,
        "metrics": metrics,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
