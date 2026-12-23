"""Reproducible EuroSAT ViT Teacher-Student Knowledge Distillation training & evaluation.

Trains:
  1. Teacher: ViT-Base (vit_base_patch16_224) with Cross-Entropy loss
  2. Student (KD): ViT-Tiny (vit_tiny_patch16_224) with CE + KL-divergence KD loss
  3. Student (no-KD): ViT-Tiny (vit_tiny_patch16_224) baseline with Cross-Entropy loss

Evaluates all three on a stratified held-out test split and saves checkpoints,
per-class reports, confusion matrices, learning curves, and efficiency metrics
into ./outputs/.
"""

import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torch.utils.flop_counter import FlopCounterMode
from torchvision import datasets, transforms

# ------------------------------- CONFIG ---------------------------------------
SEED = 42
TEACHER_EPOCHS = 5
STUDENT_EPOCHS = 10
BATCH = 64
LR_TEACHER = 1e-4
LR_STUDENT = 3e-4
WEIGHT_DECAY = 0.05
ALPHA = 0.5  # weight of CE; (1 - ALPHA) weights the KD term
TEMP = 3.0  # distillation temperature
# Kept identical to explainability.py / server.py so deployed preprocessing matches training.
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUT = "outputs"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DistillationLoss(nn.Module):
    """alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(teacher_T || student_T)."""

    def __init__(self, alpha: float = ALPHA, temperature: float = TEMP):
        super().__init__()
        self.alpha = alpha
        self.T = temperature

    def forward(self, s_logits: torch.Tensor, t_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        soft_t = F.softmax(t_logits / self.T, dim=1)
        log_s = F.log_softmax(s_logits / self.T, dim=1)
        kd = F.kl_div(log_s, soft_t, reduction="batchmean") * (self.T ** 2)
        return self.alpha * F.cross_entropy(s_logits, labels) + (1 - self.alpha) * kd


def evaluate_loss_acc(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
            loss_sum += F.cross_entropy(out.float(), y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, 100.0 * correct / total


def train_model(
    name: str,
    model: nn.Module,
    epochs: int,
    lr: float,
    ckpt_path: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    teacher: nn.Module | None = None,
):
    """Train with CE (teacher=None) or KD loss. Keeps the best-validation checkpoint."""
    print(f"\n--- Training {name} ({'KD' if teacher is not None else 'CE'}) ---")
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    kd_loss = DistillationLoss()
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = -1.0

    for epoch in range(epochs):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    out = model(x)
                    loss = kd_loss(out.float(), t_out.float(), y)
                else:
                    out = model(x)
                    loss = F.cross_entropy(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                sched.step()
            run_loss += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)

        v_loss, v_acc = evaluate_loss_acc(model, val_loader, device, use_amp)
        hist["train_loss"].append(run_loss / total)
        hist["train_acc"].append(100.0 * correct / total)
        hist["val_loss"].append(v_loss)
        hist["val_acc"].append(v_acc)
        flag = ""
        if v_acc > best_val:
            best_val = v_acc
            torch.save(model.state_dict(), ckpt_path)
            flag = "  <- best, saved"
        print(
            f"{name} [{epoch+1}/{epochs}] train_loss {hist['train_loss'][-1]:.4f} "
            f"train_acc {hist['train_acc'][-1]:.2f}% | val_loss {v_loss:.4f} val_acc {v_acc:.2f}%{flag}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return hist


def predict_test(model: nn.Module, test_loader: DataLoader, device: torch.device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(device))
            preds.append(out.argmax(1).cpu())
            labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def plot_confusion(cm: np.ndarray, class_names: list[str], title: str, path: str) -> None:
    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def flops_g(model: nn.Module, device: torch.device) -> float:
    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 1e9


def latency_ms(model: nn.Module, device: torch.device, n: int = 100, warmup: int = 20):
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    model.eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        _sync()
        for _ in range(n):
            _sync()
            t = time.perf_counter()
            model(x)
            _sync()
            times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)), float(np.mean(times))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    dev_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    print(f"[STATUS] Device: {device} ({dev_name})")

    seed_everything()

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    ds_train = datasets.EuroSAT(root="./data", download=True, transform=train_tf)
    ds_eval = datasets.EuroSAT(root="./data", download=False, transform=eval_tf)
    class_names = ds_train.classes
    num_classes = len(class_names)
    targets = np.array(ds_train.targets)

    idx = np.arange(len(targets))
    tr_idx, tmp_idx = train_test_split(idx, test_size=0.2, stratify=targets, random_state=SEED)
    va_idx, te_idx = train_test_split(tmp_idx, test_size=0.5, stratify=targets[tmp_idx], random_state=SEED)
    torch.save({"train": tr_idx, "val": va_idx, "test": te_idx}, f"{OUT}/split.pt")
    print(f"[DATA] train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)} classes={num_classes}")

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        Subset(ds_train, tr_idx), batch_size=BATCH, shuffle=True, num_workers=2, generator=g, pin_memory=use_amp
    )
    val_loader = DataLoader(
        Subset(ds_eval, va_idx), batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=use_amp
    )
    test_loader = DataLoader(
        Subset(ds_eval, te_idx), batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=use_amp
    )

    seed_everything()
    teacher = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=num_classes).to(device)
    h_teacher = train_model(
        "Teacher ViT-Base", teacher, TEACHER_EPOCHS, LR_TEACHER, "teacher_vit_base.pth",
        train_loader, val_loader, device, use_amp,
    )
    for p in teacher.parameters():
        p.requires_grad = False

    seed_everything()
    student_kd = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes).to(device)
    h_kd = train_model(
        "Student ViT-Tiny (KD)", student_kd, STUDENT_EPOCHS, LR_STUDENT, "student_vit_tiny.pth",
        train_loader, val_loader, device, use_amp, teacher=teacher,
    )

    seed_everything()
    student_ce = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=num_classes).to(device)
    h_ce = train_model(
        "Student ViT-Tiny (no KD)", student_ce, STUDENT_EPOCHS, LR_STUDENT, "student_vit_tiny_noKD.pth",
        train_loader, val_loader, device, use_amp,
    )

    models = {
        "Teacher (ViT-Base)": (teacher, "teacher_vit_base.pth", "teacher"),
        "Student no-KD (ViT-Tiny)": (student_ce, "student_vit_tiny_noKD.pth", "student_noKD"),
        "Student KD (ViT-Tiny)": (student_kd, "student_vit_tiny.pth", "student_KD"),
    }
    results = {}
    for label, (m, ckpt, tag) in models.items():
        preds, labels = predict_test(m, test_loader, device)
        acc = 100.0 * (preds == labels).mean()
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
        report = classification_report(labels, preds, target_names=class_names, digits=4, zero_division=0)
        with open(f"{OUT}/classification_report_{tag}.txt", "w") as f:
            f.write(f"{label}\n{report}")
        plot_confusion(
            confusion_matrix(labels, preds),
            class_names,
            f"Confusion Matrix - {label}",
            f"{OUT}/confusion_matrix_{tag}.png",
        )
        lp50, lp95, lmean = latency_ms(m, device)
        results[label] = {
            "test_accuracy_pct": round(float(acc), 3),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
            "params_M": round(count_params_m(m), 3),
            "size_on_disk_MB": round(os.path.getsize(ckpt) / 1e6, 2),
            "GFLOPs_per_forward": round(flops_g(m, device), 3),
            "latency_ms_p50": round(lp50, 3),
            "latency_ms_p95": round(lp95, 3),
            "latency_ms_mean": round(lmean, 3),
        }
        print(f"\n===== {label} =====\n{report}")

    results["_meta"] = {
        "device": dev_name,
        "seed": SEED,
        "batch_for_latency": 1,
        "teacher_epochs": TEACHER_EPOCHS,
        "student_epochs": STUDENT_EPOCHS,
        "alpha": ALPHA,
        "temperature": TEMP,
        "split": {"train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in [("Teacher", h_teacher), ("Student KD", h_kd), ("Student no-KD", h_ce)]:
        axes[0].plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], marker="o", label=name)
        axes[1].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", label=name)
    axes[0].set_title("Validation Accuracy (%)")
    axes[1].set_title("Validation Loss (CE)")
    for a in axes:
        a.set_xlabel("Epoch")
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig3_curves.png", dpi=200)
    plt.close(fig)
    with open(f"{OUT}/history.json", "w") as f:
        json.dump({"teacher": h_teacher, "student_kd": h_kd, "student_noKD": h_ce}, f, indent=2)

    print("\n" + "=" * 78)
    print(f"{'Model':28s} {'Acc%':>7s} {'F1':>7s} {'Par(M)':>8s} {'MB':>7s} {'GFLOPs':>8s} {'p50 ms':>8s}")
    for label in models:
        r = results[label]
        print(
            f"{label:28s} {r['test_accuracy_pct']:7.2f} {r['macro_f1']:7.4f} {r['params_M']:8.2f} "
            f"{r['size_on_disk_MB']:7.1f} {r['GFLOPs_per_forward']:8.2f} {r['latency_ms_p50']:8.2f}"
        )


if __name__ == "__main__":
    main()
