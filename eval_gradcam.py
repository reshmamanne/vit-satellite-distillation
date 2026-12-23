"""Verify model checkpoints and quantitatively evaluate Grad-CAM & Attention Rollout."""

import argparse
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

from explainability import (
    CLASS_NAMES,
    EVAL_TRANSFORM,
    compute_attention_rollout_map,
    compute_gradcam_map,
    load_vit_model,
    overlay_heatmap,
)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.flatten().astype(np.float64)
    bf = b.flatten().astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 1e-12 else 0.0


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.flatten().astype(np.float64)
    bf = b.flatten().astype(np.float64)
    if af.std() < 1e-12 or bf.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(af, bf)[0, 1])


def _topk_iou(a: np.ndarray, b: np.ndarray, top_frac: float = 0.25) -> float:
    ta = np.quantile(a, 1.0 - top_frac)
    tb = np.quantile(b, 1.0 - top_frac)
    ma = a >= ta
    mb = b >= tb
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union > 0 else 0.0


def _deletion_confidence_drop(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    cam_2d: np.ndarray,
    target_class: int,
    orig_conf: float,
    mask_frac: float = 0.20,
) -> float:
    """Measure confidence drop when masking the top-mask_frac highest-CAM pixels."""
    cam_full = cv2.resize(cam_2d, (224, 224))
    thresh = np.quantile(cam_full, 1.0 - mask_frac)
    mask = torch.from_numpy((cam_full >= thresh).astype(np.float32)).to(input_tensor.device)
    masked = input_tensor.clone()
    masked[0] = masked[0] * (1.0 - mask.unsqueeze(0))
    with torch.no_grad():
        probs = F.softmax(model(masked), dim=1)[0]
        new_conf = float(probs[target_class].item())
    return float(orig_conf - new_conf)


def _select_stratified_test_indices(dataset, test_indices: np.ndarray, per_class: int):
    by_class = {c: [] for c in range(len(CLASS_NAMES))}
    for idx in test_indices:
        _, label = dataset.samples[int(idx)]
        if len(by_class[label]) < per_class:
            by_class[label].append(int(idx))
        if all(len(v) >= per_class for v in by_class.values()):
            break
    selected = []
    for c in range(len(CLASS_NAMES)):
        selected.extend(by_class[c])
    return selected


def _save_qualitative_grid(
    dataset,
    sample_indices: list[int],
    teacher,
    student_kd,
    device: torch.device,
    out_path: str,
) -> None:
    # Pick 5 visually distinct EuroSAT classes for a clean 5x4 publication figure
    wanted_classes = {"AnnualCrop", "Forest", "Highway", "Residential", "River"}
    chosen = []
    seen = set()
    for idx in sample_indices:
        _, lbl = dataset.samples[idx]
        cname = CLASS_NAMES[lbl]
        if cname in wanted_classes and cname not in seen:
            chosen.append((idx, cname))
            seen.add(cname)
        if len(chosen) == len(wanted_classes):
            break

    fig, axes = plt.subplots(len(chosen), 4, figsize=(11, 2.7 * len(chosen)))
    col_titles = [
        "Input Satellite Tile",
        "Teacher Grad-CAM (ViT-Base)",
        "Student KD Grad-CAM (ViT-Tiny)",
        "Student KD Attention Rollout",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")

    for row, (idx, cname) in enumerate(chosen):
        path, _ = dataset.samples[idx]
        pil_img = Image.open(path).convert("RGB")
        rgb_img = np.float32(pil_img.resize((224, 224))) / 255.0
        x = EVAL_TRANSFORM(pil_img).unsqueeze(0).to(device)

        t_cam, t_cls, t_conf = compute_gradcam_map(teacher, x)
        s_cam, s_cls, s_conf = compute_gradcam_map(student_kd, x)
        s_roll = compute_attention_rollout_map(student_kd, x)

        panels = [
            (rgb_img, f"True: {cname}"),
            (overlay_heatmap(t_cam, rgb_img), f"Pred: {CLASS_NAMES[t_cls]} ({t_conf*100:.1f}%)"),
            (overlay_heatmap(s_cam, rgb_img), f"Pred: {CLASS_NAMES[s_cls]} ({s_conf*100:.1f}%)"),
            (overlay_heatmap(s_roll, rgb_img), "Aggregated CLS Attention"),
        ]
        for col, (img, cap) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xlabel(cap, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ViT Grad-CAM & Attention Rollout alignment.")
    parser.add_argument("--samples-per-class", type=int, default=5, help="Test samples per EuroSAT class.")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Output directory.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- ViT Explainability Verification & Evaluation (device: {device}) ---")

    checkpoints = {
        "teacher": ("vit_base_patch16_224", "teacher_vit_base.pth"),
        "student_kd": ("vit_tiny_patch16_224", "student_vit_tiny.pth"),
        "student_noKD": ("vit_tiny_patch16_224", "student_vit_tiny_noKD.pth"),
    }
    models = {}
    for key, (arch, ckpt) in checkpoints.items():
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        models[key] = load_vit_model(arch, ckpt, device)
        print(f"[OK] Loaded {ckpt} ({arch})")

    split_path = os.path.join(args.out_dir, "split.pt")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")
    split = torch.load(split_path, weights_only=False)
    test_indices = np.asarray(split["test"])

    dataset = datasets.EuroSAT(root="./data", download=False)
    selected = _select_stratified_test_indices(dataset, test_indices, args.samples_per_class)
    print(f"Evaluating explainability on {len(selected)} stratified test images ({args.samples_per_class}/class)...")

    metrics = {
        "teacher_vs_student_kd_gradcam_cos": [],
        "teacher_vs_student_kd_gradcam_pearson": [],
        "teacher_vs_student_kd_gradcam_iou25": [],
        "teacher_vs_student_noKD_gradcam_cos": [],
        "teacher_vs_student_noKD_gradcam_pearson": [],
        "teacher_vs_student_noKD_gradcam_iou25": [],
        "teacher_vs_student_kd_rollout_cos": [],
        "teacher_vs_student_kd_rollout_pearson": [],
        "teacher_vs_student_kd_rollout_iou25": [],
        "teacher_gradcam_del20_conf_drop": [],
        "student_kd_gradcam_del20_conf_drop": [],
        "student_noKD_gradcam_del20_conf_drop": [],
    }

    for idx in selected:
        path, _ = dataset.samples[idx]
        pil_img = Image.open(path).convert("RGB")
        x = EVAL_TRANSFORM(pil_img).unsqueeze(0).to(device)

        t_cam, t_cls, t_conf = compute_gradcam_map(models["teacher"], x)
        sk_cam, sk_cls, sk_conf = compute_gradcam_map(models["student_kd"], x, target_class=t_cls)
        sn_cam, sn_cls, sn_conf = compute_gradcam_map(models["student_noKD"], x, target_class=t_cls)

        t_roll = compute_attention_rollout_map(models["teacher"], x)
        sk_roll = compute_attention_rollout_map(models["student_kd"], x)

        metrics["teacher_vs_student_kd_gradcam_cos"].append(_cosine_sim(t_cam, sk_cam))
        metrics["teacher_vs_student_kd_gradcam_pearson"].append(_pearson_corr(t_cam, sk_cam))
        metrics["teacher_vs_student_kd_gradcam_iou25"].append(_topk_iou(t_cam, sk_cam, 0.25))

        metrics["teacher_vs_student_noKD_gradcam_cos"].append(_cosine_sim(t_cam, sn_cam))
        metrics["teacher_vs_student_noKD_gradcam_pearson"].append(_pearson_corr(t_cam, sn_cam))
        metrics["teacher_vs_student_noKD_gradcam_iou25"].append(_topk_iou(t_cam, sn_cam, 0.25))

        metrics["teacher_vs_student_kd_rollout_cos"].append(_cosine_sim(t_roll, sk_roll))
        metrics["teacher_vs_student_kd_rollout_pearson"].append(_pearson_corr(t_roll, sk_roll))
        metrics["teacher_vs_student_kd_rollout_iou25"].append(_topk_iou(t_roll, sk_roll, 0.25))

        metrics["teacher_gradcam_del20_conf_drop"].append(
            _deletion_confidence_drop(models["teacher"], x, t_cam, t_cls, t_conf)
        )
        metrics["student_kd_gradcam_del20_conf_drop"].append(
            _deletion_confidence_drop(models["student_kd"], x, sk_cam, sk_cls, sk_conf)
        )
        metrics["student_noKD_gradcam_del20_conf_drop"].append(
            _deletion_confidence_drop(models["student_noKD"], x, sn_cam, sn_cls, sn_conf)
        )

    summary = {
        "num_samples": len(selected),
        "samples_per_class": args.samples_per_class,
        "means": {k: round(float(np.mean(v)), 4) for k, v in metrics.items()},
        "stds": {k: round(float(np.std(v)), 4) for k, v in metrics.items()},
    }
    os.makedirs(args.out_dir, exist_ok=True)
    eval_json_path = os.path.join(args.out_dir, "gradcam_eval.json")
    with open(eval_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    fig_path = os.path.join(args.out_dir, "fig4_gradcam_comparison.png")
    _save_qualitative_grid(dataset, selected, models["teacher"], models["student_kd"], device, fig_path)

    print("\n--- Summary (Mean across evaluated test images) ---")
    for k, v in summary["means"].items():
        print(f"  {k:40s}: {v:.4f}")
    print(f"\nSaved metrics -> {eval_json_path}")
    print(f"Saved figure  -> {fig_path}")


if __name__ == "__main__":
    main()
