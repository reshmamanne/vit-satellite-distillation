"""Shared ViT preprocessing and explainability utilities (Grad-CAM & Attention Rollout)."""

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision import transforms

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def load_vit_model(arch: str, ckpt_path: str, device: torch.device, num_classes: int = len(CLASS_NAMES)):
    """Create a timm ViT model and load a state_dict checkpoint in eval mode."""
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def _normalize_cam_grid(vec: np.ndarray) -> np.ndarray:
    grid_size = int(np.sqrt(vec.shape[0]))
    cam_2d = vec.reshape(grid_size, grid_size)
    cam_min, cam_max = cam_2d.min(), cam_2d.max()
    if cam_max - cam_min > 1e-6:
        return (cam_2d - cam_min) / (cam_max - cam_min)
    return np.zeros_like(cam_2d)


def overlay_heatmap(cam_2d: np.ndarray, rgb_img: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Resize a normalized [0, 1] 2D attribution map and blend a JET heatmap onto rgb_img."""
    cam_resized = cv2.resize(cam_2d, (224, 224))
    cam_uint8 = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    return np.clip((1.0 - alpha) * rgb_img + alpha * heatmap, 0.0, 1.0)


def compute_gradcam_map(
    model: torch.nn.Module, input_tensor: torch.Tensor, target_class: int | None = None
) -> tuple[np.ndarray, int, float]:
    """Compute normalized 2D ViT Grad-CAM map at the input of the final transformer block."""
    model.eval()
    activations = []
    gradients = []

    # Hook the INPUT to the last block: only the CLS token feeds the head, so patch
    # tokens at the final block's output have zero gradient, while its input patch
    # tokens carry gradients mixed via self-attention into CLS.
    def fwd_pre_hook(module, inp):
        activations.append(inp[0])

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_in[0])

    handle_f = model.blocks[-1].register_forward_pre_hook(fwd_pre_hook)
    handle_b = model.blocks[-1].register_full_backward_hook(bwd_hook)

    x = input_tensor.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)

    try:
        with torch.enable_grad():
            outputs = model(x)
            probs = F.softmax(outputs, dim=1)[0]
            if target_class is None:
                target_class = int(outputs.argmax(dim=1).item())
            conf = float(probs[target_class].item())
            outputs[0, target_class].backward()
    finally:
        handle_f.remove()
        handle_b.remove()

    feat = activations[0][0, 1:, :]
    grad = gradients[0][0, 1:, :]
    weights = grad.mean(dim=0)
    cam = F.relu((feat * weights).sum(dim=-1)).detach().cpu().numpy()
    return _normalize_cam_grid(cam), int(target_class), conf


def compute_attention_rollout_map(
    model: torch.nn.Module, input_tensor: torch.Tensor, discard_ratio: float = 0.0
) -> np.ndarray:
    """Compute normalized 2D Attention Rollout (Abnar & Zuidema, 2020) for the CLS token."""
    model.eval()
    original_fused = []
    for blk in model.blocks:
        original_fused.append(getattr(blk.attn, "fused_attn", None))
        if hasattr(blk.attn, "fused_attn"):
            blk.attn.fused_attn = False

    attn_maps = []

    def capture_hook(module, inp):
        attn_maps.append(inp[0].detach())

    handles = [blk.attn.attn_drop.register_forward_pre_hook(capture_hook) for blk in model.blocks]
    try:
        with torch.no_grad():
            _ = model(input_tensor)
    finally:
        for h in handles:
            h.remove()
        for blk, fused in zip(model.blocks, original_fused):
            if fused is not None:
                blk.attn.fused_attn = fused

    num_tokens = attn_maps[0].shape[-1]
    result = torch.eye(num_tokens, device=attn_maps[0].device)

    for attn in attn_maps:
        attn_heads = attn.mean(dim=1)[0]
        if discard_ratio > 0:
            flat = attn_heads.view(-1)
            n_discard = int(flat.numel() * discard_ratio)
            if n_discard > 0:
                _, idx = flat.topk(n_discard, largest=False)
                flat[idx] = 0
        identity = torch.eye(num_tokens, device=attn_heads.device)
        a = (attn_heads + identity) / 2
        a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result

    mask = result[0, 1:].cpu().numpy()
    return _normalize_cam_grid(mask)


def generate_gradcam(model, input_tensor, rgb_img, target_class=None):
    """Return a 224x224 RGB Grad-CAM overlay in [0, 1]."""
    cam_2d, _, _ = compute_gradcam_map(model, input_tensor, target_class=target_class)
    return overlay_heatmap(cam_2d, rgb_img)


def generate_attention_rollout(model, input_tensor, rgb_img, discard_ratio=0.0):
    """Return a 224x224 RGB Attention Rollout overlay in [0, 1]."""
    cam_2d = compute_attention_rollout_map(model, input_tensor, discard_ratio=discard_ratio)
    return overlay_heatmap(cam_2d, rgb_img)


def evaluate_ood_guardrail(
    student_model: torch.nn.Module,
    input_tensor: torch.Tensor,
    rgb_img: np.ndarray,
    ood_stats: dict | None,
    maha_limit: float = 45.5,
    cos_limit: float = 0.70,
) -> dict:
    """
    Detect non-satellite / Out-of-Distribution (OOD) inputs using spatial texture
    checks (variance + adjacent-pixel correlation) plus calibrated [CLS] feature
    Mahalanobis distance and prototype cosine similarity.
    """
    std = float(np.std(rgb_img))
    if std < 0.03:
        return {
            "status": "ood",
            "reason": "Blank or near-uniform image detected (no spatial texture).",
            "maha_dist": None,
            "cos_sim": None,
        }

    a, b = rgb_img[:, :-1, :].ravel(), rgb_img[:, 1:, :].ravel()
    pixel_corr = float(np.corrcoef(a, b)[0, 1])
    if pixel_corr < 0.25:
        return {
            "status": "ood",
            "reason": f"Uncorrelated noise / synthetic pattern detected (spatial corr = {pixel_corr:.2f}).",
            "maha_dist": None,
            "cos_sim": None,
        }

    if ood_stats is None:
        return {"status": "valid", "reason": "ok", "maha_dist": None, "cos_sim": None}

    device = input_tensor.device
    with torch.no_grad():
        feats = student_model.forward_features(input_tensor)
        cls_f = feats[:, 0, :]
        cls_norm = F.normalize(cls_f, dim=-1)
        prototypes = ood_stats["prototypes"].to(device)
        raw_means = ood_stats["raw_means"].to(device)
        inv_cov = ood_stats["inv_cov"].to(device)

        cos_sim = float((cls_norm @ prototypes.T).max().item())
        diffs = raw_means - cls_f
        dists = torch.einsum("ij,jk,ik->i", diffs, inv_cov, diffs)
        maha_dist = float(torch.sqrt(dists.min().clamp_min(0.0)).item())

    is_ood = (
        (maha_dist > maha_limit)
        or (maha_dist > 32.0 and cos_sim < cos_limit)
        or (cos_sim < 0.60)
    )
    if is_ood:
        return {
            "status": "ood",
            "reason": (
                f"Input lies outside EuroSAT satellite distribution "
                f"(Mahalanobis = {maha_dist:.1f}, domain similarity = {cos_sim:.3f})."
            ),
            "maha_dist": maha_dist,
            "cos_sim": cos_sim,
        }

    return {
        "status": "valid",
        "reason": "ok",
        "maha_dist": maha_dist,
        "cos_sim": cos_sim,
    }
