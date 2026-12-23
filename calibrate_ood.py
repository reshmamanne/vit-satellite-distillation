"""Calibrate Out-of-Distribution (OOD) detection statistics for ViT-Tiny EuroSAT."""

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

from explainability import CLASS_NAMES, EVAL_TRANSFORM, load_vit_model


def extract_cls_and_logits(model, x: torch.Tensor):
    with torch.no_grad():
        feats = model.forward_features(x)  # [B, 197, D]
        cls_feat = feats[:, 0, :]          # [B, D]
        pre_logits = model.forward_head(feats, pre_logits=True)
        logits = model.head(pre_logits)
    return cls_feat, logits


def main() -> None:
    device = torch.device("cpu")
    model = load_vit_model("vit_tiny_patch16_224", "student_vit_tiny.pth", device)
    split = torch.load("outputs/split.pt", weights_only=False)
    ds = datasets.EuroSAT(root="./data", download=False)

    # 1. Compute 10 class prototypes & shared covariance on 100 train images/class (1,000 total)
    train_by_cls = {c: [] for c in range(len(CLASS_NAMES))}
    for idx in split["train"]:
        _, lbl = ds.samples[int(idx)]
        if len(train_by_cls[lbl]) < 100:
            train_by_cls[lbl].append(int(idx))
        if all(len(v) >= 100 for v in train_by_cls.values()):
            break

    proto_feats = {c: [] for c in range(len(CLASS_NAMES))}
    all_feats = []
    all_labels = []

    for c, idxs in train_by_cls.items():
        batch = []
        for idx in idxs:
            p, _ = ds.samples[idx]
            batch.append(EVAL_TRANSFORM(Image.open(p).convert("RGB")))
        xb = torch.stack(batch).to(device)
        cls_f, _ = extract_cls_and_logits(model, xb)
        cls_norm = F.normalize(cls_f, dim=-1)
        proto_feats[c].append(cls_norm)
        all_feats.append(cls_f.cpu().numpy())
        all_labels.extend([c] * len(idxs))

    prototypes = torch.stack([F.normalize(proto_feats[c][0].mean(dim=0), dim=-1) for c in range(len(CLASS_NAMES))])
    all_feats_np = np.concatenate(all_feats, axis=0)
    all_labels_np = np.array(all_labels)

    # Regularized tied covariance for Mahalanobis distance in raw CLS space
    centered = np.zeros_like(all_feats_np)
    raw_means = np.zeros((len(CLASS_NAMES), all_feats_np.shape[1]), dtype=np.float32)
    for c in range(len(CLASS_NAMES)):
        mask = all_labels_np == c
        raw_means[c] = all_feats_np[mask].mean(axis=0)
        centered[mask] = all_feats_np[mask] - raw_means[c]
    cov = np.cov(centered, rowvar=False) + 1e-2 * np.eye(all_feats_np.shape[1])
    inv_cov = np.linalg.inv(cov).astype(np.float32)

    def score_tensor(xb: torch.Tensor):
        cls_f, logits = extract_cls_and_logits(model, xb)
        cls_norm = F.normalize(cls_f, dim=-1)
        cos_sim = (cls_norm @ prototypes.T).max(dim=1).values.cpu().numpy()

        # Mahalanobis min distance across classes
        cf_np = cls_f.cpu().numpy()
        maha_dists = []
        for row in cf_np:
            diffs = raw_means - row[None, :]
            dists = np.einsum("ij,jk,ik->i", diffs, inv_cov, diffs)
            maha_dists.append(float(np.sqrt(np.min(dists))))
        maha_dists = np.array(maha_dists)

        probs = F.softmax(logits, dim=1)
        max_prob = probs.max(dim=1).values.cpu().numpy()
        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1).cpu().numpy() / np.log(len(CLASS_NAMES))
        max_logit = logits.max(dim=1).values.cpu().numpy()
        energy = torch.logsumexp(logits, dim=1).cpu().numpy()
        return cos_sim, maha_dists, max_prob, entropy, max_logit, energy

    # 2. Evaluate on 500 held-out EuroSAT test images (50/class)
    test_idxs = []
    cnt = {c: 0 for c in range(len(CLASS_NAMES))}
    for idx in split["test"]:
        _, lbl = ds.samples[int(idx)]
        if cnt[lbl] < 50:
            test_idxs.append(int(idx))
            cnt[lbl] += 1
        if all(v >= 50 for v in cnt.values()):
            break

    id_tensors = torch.stack([EVAL_TRANSFORM(Image.open(ds.samples[i][0]).convert("RGB")) for i in test_idxs])
    id_scores = score_tensor(id_tensors)

    print("=== IN-DISTRIBUTION (500 EuroSAT Test Images) ===")
    names = ["cos_sim", "maha_dist", "max_prob", "norm_entropy", "max_logit", "energy"]
    for name, arr in zip(names, id_scores):
        print(f"  {name:14s}: min={arr.min():.3f} p1={np.percentile(arr,1):.3f} p5={np.percentile(arr,5):.3f} p50={np.percentile(arr,50):.3f} p95={np.percentile(arr,95):.3f} max={arr.max():.3f}")

    # 3. Test OOD & Real Uploaded Examples
    ood_items = []
    # Noise, solid white, solid black, checkerboard
    ood_items.append(("RandomNoise", Image.fromarray((np.random.RandomState(0).rand(224, 224, 3) * 255).astype("uint8"))))
    ood_items.append(("SolidWhite", Image.new("RGB", (224, 224), (255, 255, 255))))
    ood_items.append(("SolidBlack", Image.new("RGB", (224, 224), (0, 0, 0))))
    arr = np.zeros((224, 224, 3), dtype="uint8")
    arr[::16, :, :] = 255
    arr[:, ::16, :] = 255
    ood_items.append(("GridPattern", Image.fromarray(arr)))

    up_dir = r"C:\Users\REECHU\.gemini\antigravity\brain\5b65f9d6-8805-4cf7-a682-a7aed0838248\.user_uploaded"
    if os.path.isdir(up_dir):
        for fn in sorted(os.listdir(up_dir)):
            if fn.lower().endswith((".jpg", ".png")):
                ood_items.append((fn, Image.open(os.path.join(up_dir, fn)).convert("RGB")))

    print("\n=== TEST CASES (Synthetic OOD + User Uploaded Screenshots) ===")
    for label, img in ood_items:
        x = EVAL_TRANSFORM(img).unsqueeze(0)
        cs, md, mp, en, ml, eg = score_tensor(x)
        _, logits = extract_cls_and_logits(model, x)
        pred = CLASS_NAMES[int(logits.argmax(1).item())]
        print(f"  {label:38s} | pred={pred:14s} cos={cs[0]:.3f} maha={md[0]:5.2f} prob={mp[0]:.3f} ent={en[0]:.3f} maxL={ml[0]:5.2f} eng={eg[0]:5.2f}")

    os.makedirs("outputs", exist_ok=True)
    torch.save(
        {
            "prototypes": prototypes.cpu(),
            "raw_means": torch.from_numpy(raw_means),
            "inv_cov": torch.from_numpy(inv_cov),
            "id_p5_cos": float(np.percentile(id_scores[0], 5)),
            "id_p95_maha": float(np.percentile(id_scores[1], 95)),
            "id_p99_maha": float(np.percentile(id_scores[1], 99)),
            "id_p5_energy": float(np.percentile(id_scores[5], 5)),
        },
        "outputs/ood_stats.pt",
    )
    print("\nSaved outputs/ood_stats.pt")


if __name__ == "__main__":
    main()
