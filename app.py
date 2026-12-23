import json
import os
import re
import time

import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import datasets

from explainability import (
    CLASS_NAMES,
    EVAL_TRANSFORM,
    compute_attention_rollout_map,
    compute_gradcam_map,
    evaluate_ood_guardrail,
    load_vit_model,
    overlay_heatmap,
)

# ------------------------------------------------------------------------------
# Page Config & Balanced Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="ViT Satellite Analysis | Knowledge Distillation & Explainability",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {
        padding-top: 3.75rem;
        padding-bottom: 1.5rem;
      }
      .top-header {
        border-bottom: 1px solid rgba(148, 163, 184, 0.20);
        padding-bottom: 0.65rem;
        margin-bottom: 0.85rem;
      }
      .top-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.015em;
      }
      .top-sub {
        font-size: 0.90rem;
        color: #94a3b8;
        margin: 0.2rem 0 0 0;
      }
      .kpi-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.8rem 1rem;
      }
      .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.15rem;
      }
      .kpi-val {
        font-size: 1.35rem;
        font-weight: 700;
        color: #38bdf8;
      }
      .kpi-note {
        font-size: 0.78rem;
        color: #cbd5e1;
      }
      [data-testid="stMetricValue"] {
        font-size: 1.4rem;
      }
      .badge-ok {
        display: inline-block;
        padding: 0.22rem 0.70rem;
        border-radius: 999px;
        background: rgba(34, 197, 94, 0.15);
        border: 1px solid rgba(34, 197, 94, 0.45);
        color: #86efac;
        font-size: 0.84rem;
        font-weight: 600;
      }
      .badge-warn {
        display: inline-block;
        padding: 0.22rem 0.70rem;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #fcd34d;
        font-size: 0.84rem;
        font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Cached Loaders
# ------------------------------------------------------------------------------
@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        "student_kd": load_vit_model("vit_tiny_patch16_224", "student_vit_tiny.pth", device),
    }
    if os.path.exists("teacher_vit_base.pth"):
        models["teacher"] = load_vit_model("vit_base_patch16_224", "teacher_vit_base.pth", device)
    if os.path.exists("student_vit_tiny_noKD.pth"):
        models["student_noKD"] = load_vit_model(
            "vit_tiny_patch16_224", "student_vit_tiny_noKD.pth", device
        )
    return models, device


@st.cache_data
def load_json_if_exists(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_ood_stats():
    p = os.path.join("outputs", "ood_stats.pt")
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.exists(p) else None


@st.cache_data
def load_test_sample_index():
    """Return {class_name: [image_path, ...]} from split.pt or bundled samples/."""
    split_path = os.path.join("outputs", "split.pt")
    data_dir = os.path.join("data", "eurosat", "2750")
    if os.path.exists(split_path) and os.path.isdir(data_dir):
        split = torch.load(split_path, weights_only=False)
        ds = datasets.EuroSAT(root="./data", download=False)
        by_class = {c: [] for c in CLASS_NAMES}
        for idx in split["test"]:
            img_path, lbl = ds.samples[int(idx)]
            cname = CLASS_NAMES[lbl]
            if len(by_class[cname]) < 6:
                by_class[cname].append(img_path)
            if all(len(v) >= 6 for v in by_class.values()):
                break
        return by_class

    samples_dir = "samples"
    if os.path.isdir(samples_dir):
        by_class = {}
        for cname in CLASS_NAMES:
            cdir = os.path.join(samples_dir, cname)
            if os.path.isdir(cdir):
                imgs = sorted(
                    os.path.join(cdir, f)
                    for f in os.listdir(cdir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                )
                if imgs:
                    by_class[cname] = imgs
        return by_class

    return {}


@st.cache_data
def load_aws_telemetry():
    """Load Locust summary CSVs, ramp history, and nvidia-smi GPU telemetry."""
    stats_files = [
        ("Student Only", "aws_student_stats.csv"),
        ("Teacher Only", "aws_teacher_stats.csv"),
        ("Mixed 3:1 (10 Users)", "aws_mix_stats.csv"),
        ("Ramp Stress (50 Users)", "aws_ramp_stats.csv"),
    ]
    summary_rows = []
    for label, path in stats_files:
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, skip_blank_lines=True)
        for _, row in df.iterrows():
            summary_rows.append(
                {
                    "Scenario": label,
                    "Endpoint": row["Name"] if pd.notna(row["Name"]) and row["Name"] else "Aggregated",
                    "Requests": int(row["Request Count"]),
                    "Failures": int(row["Failure Count"]),
                    "RPS": round(float(row["Requests/s"]), 2),
                    "Median (ms)": int(row["Median Response Time"]),
                    "p95 (ms)": int(row["95%"]),
                }
            )

    ramp_hist = None
    if os.path.exists("aws_ramp_stats_history.csv"):
        rh = pd.read_csv("aws_ramp_stats_history.csv", skip_blank_lines=True)
        rh = rh[rh["Name"] == "Aggregated"].copy()
        if not rh.empty:
            rh["Elapsed (s)"] = rh["Timestamp"] - rh["Timestamp"].min()
            ramp_hist = rh

    gpu_df = None
    if os.path.exists("gpu_log.csv"):
        raw = open("gpu_log.csv", "rb").read().replace(b"\x00", b"").decode(errors="ignore")
        rows = re.findall(r"(\d+)\s*%\s*,\s*(\d+)\s*MiB", raw)
        if rows:
            gpu_df = pd.DataFrame(
                {
                    "Snapshot": np.arange(len(rows)),
                    "GPU Util (%)": [int(u) for u, _ in rows],
                    "VRAM (MiB)": [int(m) for _, m in rows],
                }
            )

    return pd.DataFrame(summary_rows), ramp_hist, gpu_df


# ------------------------------------------------------------------------------
# Inference Helpers
# ------------------------------------------------------------------------------
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def predict_with_telemetry(model: torch.nn.Module, input_tensor: torch.Tensor, warmup_runs: int = 3):
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_tensor)
    _sync(input_tensor.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)[0]
        conf, pred_idx = torch.max(probs, dim=0)
    _sync(input_tensor.device)
    latency_ms = (time.perf_counter() - start) * 1000.0
    return CLASS_NAMES[pred_idx.item()], float(conf.item() * 100.0), probs.cpu().numpy(), latency_ms


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.flatten().astype(np.float64), b.flatten().astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 1e-12 else 0.0


def _center_crop_pct(img: Image.Image, pct: int) -> Image.Image:
    if pct >= 100:
        return img
    w, h = img.size
    frac = pct / 100.0
    cw, ch = max(16, int(w * frac)), max(16, int(h * frac))
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


# ------------------------------------------------------------------------------
# Load Models & Artifacts
# ------------------------------------------------------------------------------
try:
    models, device = load_models()
except Exception as e:
    st.error(f"Error loading checkpoints: {e}")
    st.stop()

results_json = load_json_if_exists(os.path.join("outputs", "results.json"))
history_json = load_json_if_exists(os.path.join("outputs", "history.json"))
gradcam_json = load_json_if_exists(os.path.join("outputs", "gradcam_eval.json"))
ood_stats = load_ood_stats()
sample_index = load_test_sample_index()

# ------------------------------------------------------------------------------
# Clean Compact Header
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="top-header">
      <div class="top-title">🛰️ ViT Satellite Image Analysis — Knowledge Distillation &amp; Explainability</div>
      <p class="top-sub">
        ViT-Base (85.81M) → ViT-Tiny (5.53M) on EuroSAT Sentinel-2 &nbsp;•&nbsp; Grad-CAM &amp; Attention Rollout &nbsp;•&nbsp; AWS EC2 T4 Validated
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Clean Sidebar
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Input Image")
    st.caption(f"Runtime: `{str(device).upper()}` | `{len(models)}` checkpoints ready")

    input_mode = st.radio(
        "Source",
        ["Upload External Image", "EuroSAT Test Sample"],
        index=0,
    )

    selected_image = None
    sample_true_label = None
    crop_pct = 100

    if input_mode == "Upload External Image":
        uploaded_file = st.file_uploader(
            "Upload satellite / aerial tile",
            type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        )
        if uploaded_file is not None:
            selected_image = Image.open(uploaded_file).convert("RGB")
        crop_pct = st.slider(
            "Center-Crop Zoom (%)",
            min_value=25,
            max_value=100,
            value=100,
            step=5,
            help="Crop the center patch when testing wide Sentinel-2 or Google Maps images.",
        )
    else:
        if sample_index:
            chosen_cls = st.selectbox("EuroSAT Class", list(sample_index.keys()))
            cls_paths = sample_index.get(chosen_cls, [])
            if cls_paths:
                sample_num = st.slider("Sample #", 1, len(cls_paths), 1) if len(cls_paths) > 1 else 1
                selected_image = Image.open(cls_paths[sample_num - 1]).convert("RGB")
                sample_true_label = chosen_cls
        else:
            st.warning("No test samples found (`data/eurosat/2750` or `samples/`).")

    with st.expander("Advanced Options", expanded=False):
        enable_ood = st.checkbox(
            "Non-Satellite OOD Guardrail",
            value=True,
            help="Rejects non-satellite images (selfies, documents, UI screenshots, blank tiles) via [CLS] Mahalanobis distance.",
        )
        overlay_alpha = st.slider("Heatmap Opacity", 0.20, 0.80, 0.50, 0.05)
        target_mode = st.selectbox(
            "Grad-CAM Target Class",
            ["Model's Own Prediction", *CLASS_NAMES],
        )
        show_nokd = st.checkbox(
            "Compare Student no-KD",
            value=False,
            disabled="student_noKD" not in models,
        )


# ------------------------------------------------------------------------------
# Balanced 3-Tab Layout
# ------------------------------------------------------------------------------
tab_live, tab_bench, tab_cloud = st.tabs(
    [
        "🔬 Live Inference & Explainability",
        "📊 Model & KD Benchmarks",
        "☁️ AWS Cloud Telemetry",
    ]
)

# ==================== TAB 1: LIVE INFERENCE & EXPLAINABILITY ==================
with tab_live:
    if selected_image is None:
        st.info(
            "Upload a satellite/aerial image in the sidebar **or** switch to **EuroSAT Test Sample** "
            "to inspect Teacher vs. Student predictions, Grad-CAM, and Attention Rollout."
        )
    else:
        proc_image = _center_crop_pct(selected_image, crop_pct)
        rgb_img = np.float32(proc_image.resize((224, 224))) / 255.0
        img_tensor = EVAL_TRANSFORM(proc_image).unsqueeze(0).to(device)

        ood = (
            evaluate_ood_guardrail(models["student_kd"], img_tensor, rgb_img, ood_stats)
            if enable_ood
            else {"status": "valid", "reason": "ok", "maha_dist": None, "cos_sim": None}
        )

        def _render_live_predictions() -> None:
            has_teacher = "teacher" in models
            s_pred, s_conf, s_probs, s_lat = predict_with_telemetry(models["student_kd"], img_tensor)
            target_idx = None if target_mode == "Model's Own Prediction" else CLASS_NAMES.index(target_mode)
            s_cam, _, _ = compute_gradcam_map(
                models["student_kd"],
                img_tensor,
                target_class=(target_idx if target_idx is not None else CLASS_NAMES.index(s_pred)),
            )
            s_roll = compute_attention_rollout_map(models["student_kd"], img_tensor)

            t_pred = t_conf = t_probs = t_lat = t_cam = t_roll = None
            if has_teacher:
                t_pred, t_conf, t_probs, t_lat = predict_with_telemetry(models["teacher"], img_tensor)
                speedup = t_lat / s_lat if s_lat > 0 else 1.0
                t_cam, _, _ = compute_gradcam_map(
                    models["teacher"],
                    img_tensor,
                    target_class=(target_idx if target_idx is not None else CLASS_NAMES.index(t_pred)),
                )
                t_roll = compute_attention_rollout_map(models["teacher"], img_tensor)
                cam_cos = _cosine_sim(t_cam, s_cam)
                roll_cos = _cosine_sim(t_roll, s_roll)

                s1, s2, s3 = st.columns([2.2, 1, 1])
                with s1:
                    if t_pred == s_pred:
                        st.markdown(
                            f'<span class="badge-ok">Teacher &amp; Student Agree: {s_pred}</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<span class="badge-warn">Disagreement: Teacher={t_pred} | Student={s_pred}</span>',
                            unsafe_allow_html=True,
                        )
                    if sample_true_label:
                        st.caption(f"Ground Truth: **{sample_true_label}**")
                with s2:
                    st.caption(f"Grad-CAM Alignment: **{cam_cos:.3f}** (Cosine)")
                with s3:
                    st.caption(f"Rollout Alignment: **{roll_cos:.3f}** (Cosine)")

                col_in, col_t, col_s = st.columns([0.9, 1.35, 1.35])
                with col_in:
                    st.markdown("#### Input Tile")
                    cap = f"Center Crop: {crop_pct}%" if crop_pct < 100 else "224×224 Normalized View"
                    st.image(proc_image.resize((224, 224)), caption=cap, use_column_width=True)

                with col_t:
                    st.markdown("#### Teacher (`ViT-Base`)")
                    st.markdown(f"**Prediction:** `{t_pred}`")
                    tm1, tm2 = st.columns(2)
                    tm1.metric("Confidence", f"{t_conf:.1f}%")
                    tm2.metric("Latency", f"{t_lat:.1f} ms")
                    tg1, tg2 = st.columns(2)
                    tg1.image(overlay_heatmap(t_cam, rgb_img, alpha=overlay_alpha), caption="Grad-CAM", use_column_width=True)
                    tg2.image(overlay_heatmap(t_roll, rgb_img, alpha=overlay_alpha), caption="Attention Rollout", use_column_width=True)

                with col_s:
                    st.markdown("#### Student KD (`ViT-Tiny`)")
                    st.markdown(f"**Prediction:** `{s_pred}`")
                    sm1, sm2 = st.columns(2)
                    sm1.metric("Confidence", f"{s_conf:.1f}%")
                    sm2.metric("Latency", f"{s_lat:.1f} ms", delta=f"{speedup:.1f}× Faster")
                    sg1, sg2 = st.columns(2)
                    sg1.image(overlay_heatmap(s_cam, rgb_img, alpha=overlay_alpha), caption="Grad-CAM", use_column_width=True)
                    sg2.image(overlay_heatmap(s_roll, rgb_img, alpha=overlay_alpha), caption="Attention Rollout", use_column_width=True)
            else:
                st.markdown(
                    f'<span class="badge-ok">Student KD Prediction: {s_pred} ({s_conf:.1f}%)</span>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    ("Ground Truth: **" + sample_true_label + "**  •  " if sample_true_label else "")
                    + "Cloud Edge Mode (`ViT-Tiny` 5.53M / 22.2 MB) — full Teacher vs. Student benchmarks in Tab 2."
                )
                col_in, col_s = st.columns([0.9, 1.8])
                with col_in:
                    st.markdown("#### Input Tile")
                    cap = f"Center Crop: {crop_pct}%" if crop_pct < 100 else "224×224 Normalized View"
                    st.image(proc_image.resize((224, 224)), caption=cap, use_column_width=True)
                with col_s:
                    st.markdown("#### Distilled Student (`ViT-Tiny`)")
                    st.markdown(f"**Prediction:** `{s_pred}`")
                    sm1, sm2 = st.columns(2)
                    sm1.metric("Confidence", f"{s_conf:.1f}%")
                    sm2.metric("Latency", f"{s_lat:.1f} ms")
                    sg1, sg2 = st.columns(2)
                    sg1.image(overlay_heatmap(s_cam, rgb_img, alpha=overlay_alpha), caption="Grad-CAM", use_column_width=True)
                    sg2.image(overlay_heatmap(s_roll, rgb_img, alpha=overlay_alpha), caption="Attention Rollout", use_column_width=True)

            if ood["status"] == "valid" and s_conf < 70.0:
                st.warning(
                    "Borderline / mixed scene (Student confidence < 70%). If this is a wide map, try adjusting **Center-Crop Zoom (%)**."
                )

            sn_probs = None
            if show_nokd and "student_noKD" in models:
                sn_pred, sn_conf, sn_probs, sn_lat = predict_with_telemetry(models["student_noKD"], img_tensor)
                sn_cam, _, _ = compute_gradcam_map(
                    models["student_noKD"],
                    img_tensor,
                    target_class=(target_idx if target_idx is not None else CLASS_NAMES.index(sn_pred)),
                )
                sn_roll = compute_attention_rollout_map(models["student_noKD"], img_tensor)
                st.markdown("---")
                nc1, nc2, nc3 = st.columns([1.2, 1, 1])
                with nc1:
                    st.markdown("##### Student no-KD Baseline (`ViT-Tiny`)")
                    st.write(f"**Prediction:** {sn_pred} ({sn_conf:.2f}%) | **Latency:** {sn_lat:.1f} ms")
                    if t_cam is not None:
                        st.caption(f"Grad-CAM Alignment vs. Teacher: `{_cosine_sim(t_cam, sn_cam):.3f}`")
                    else:
                        st.caption(f"Grad-CAM Similarity vs. Student KD: `{_cosine_sim(s_cam, sn_cam):.3f}`")
                with nc2:
                    st.image(overlay_heatmap(sn_cam, rgb_img, alpha=overlay_alpha), caption="no-KD Grad-CAM", use_column_width=True)
                with nc3:
                    st.image(overlay_heatmap(sn_roll, rgb_img, alpha=overlay_alpha), caption="no-KD Attention Rollout", use_column_width=True)

            fig_prob = go.Figure()
            if t_probs is not None:
                fig_prob.add_trace(go.Bar(name="Teacher (ViT-Base)", x=CLASS_NAMES, y=t_probs * 100, marker_color="#38BDF8"))
            fig_prob.add_trace(go.Bar(name="Student KD (ViT-Tiny)", x=CLASS_NAMES, y=s_probs * 100, marker_color="#F59E0B"))
            if sn_probs is not None:
                fig_prob.add_trace(
                    go.Bar(name="Student no-KD (ViT-Tiny)", x=CLASS_NAMES, y=sn_probs * 100, marker_color="#94A3B8")
                )
            fig_prob.update_layout(
                title="Class Confidence Distribution (%)",
                barmode="group",
                yaxis_title="Probability (%)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.65)",
                height=300,
                margin=dict(l=20, r=20, t=40, b=30),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        if ood["status"] == "ood":
            st.error(
                f"**Non-Satellite / Out-of-Distribution Input Detected** — {ood['reason']}\n\n"
                "Prediction withheld to prevent false closed-set classification. Please upload a clean top-down "
                "satellite/aerial land-cover image (or zoom in on a single patch with **Center-Crop Zoom (%)** if using a wide map)."
            )
            st.image(proc_image.resize((224, 224)), caption="Uploaded Input (Rejected by OOD Guardrail)", width=240)
            with st.expander("Inspect Raw Tentative Model Output (Unverified OOD)", expanded=False):
                _render_live_predictions()
        else:
            _render_live_predictions()

# ==================== TAB 2: MODEL & KD BENCHMARKS ============================
with tab_bench:
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            """<div class="kpi-card"><div class="kpi-label">Test Top-1 Accuracy</div>
            <div class="kpi-val">98.59%</div><div class="kpi-note">0.00% drop vs. Teacher (N=2,700)</div></div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            """<div class="kpi-card"><div class="kpi-label">Compression</div>
            <div class="kpi-val">15.5× / 14.0×</div><div class="kpi-note">5.53M Params &amp; 2.51 GFLOPs</div></div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            """<div class="kpi-card"><div class="kpi-label">Explainability Gain</div>
            <div class="kpi-val">&gt;2.4× Align</div><div class="kpi-note">Grad-CAM Pearson vs. no-KD</div></div>""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            """<div class="kpi-card"><div class="kpi-label">GPU Forward Speedup</div>
            <div class="kpi-val">3.2× Faster</div><div class="kpi-note">5.42 ms vs. 17.33 ms (Tesla T4)</div></div>""",
            unsafe_allow_html=True,
        )

    st.write("")

    if results_json:
        rows = []
        for k, v in results_json.items():
            if k.startswith("_"):
                continue
            rows.append(
                {
                    "Model": k,
                    "Params (M)": v["params_M"],
                    "Size (MB)": v["size_on_disk_MB"],
                    "GFLOPs": v["GFLOPs_per_forward"],
                    "Test Acc (%)": v["test_accuracy_pct"],
                    "Macro F1": v["macro_f1"],
                    "p50 Latency (ms)": v["latency_ms_p50"],
                    "p95 Latency (ms)": v["latency_ms_p95"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    if history_json:
        fig_hist = make_subplots(rows=1, cols=2, subplot_titles=("Validation Accuracy (%)", "Validation Loss (CE)"))
        palette = {
            "teacher": ("Teacher (ViT-Base)", "#38BDF8"),
            "student_kd": ("Student KD (ViT-Tiny)", "#F59E0B"),
            "student_noKD": ("Student no-KD (ViT-Tiny)", "#94A3B8"),
        }
        for key, (label, color) in palette.items():
            if key not in history_json:
                continue
            h = history_json[key]
            epochs = list(range(1, len(h["val_acc"]) + 1))
            fig_hist.add_trace(
                go.Scatter(x=epochs, y=h["val_acc"], mode="lines+markers", name=label, line=dict(color=color)),
                row=1,
                col=1,
            )
            fig_hist.add_trace(
                go.Scatter(
                    x=epochs, y=h["val_loss"], mode="lines+markers", name=label, line=dict(color=color), showlegend=False
                ),
                row=1,
                col=2,
            )
        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.65)",
            height=340,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    if gradcam_json:
        st.markdown(f"#### Quantitative Explainability Alignment (`N={gradcam_json['num_samples']}` Test Samples)")
        gm = gradcam_json["means"]
        exp_df = pd.DataFrame(
            [
                {
                    "Comparison": "Teacher vs. Student KD (Grad-CAM)",
                    "Cosine Sim": gm["teacher_vs_student_kd_gradcam_cos"],
                    "Pearson Corr": gm["teacher_vs_student_kd_gradcam_pearson"],
                    "Top-25% IoU": gm["teacher_vs_student_kd_gradcam_iou25"],
                    "Del@20% Conf Drop": gm["student_kd_gradcam_del20_conf_drop"],
                },
                {
                    "Comparison": "Teacher vs. Student no-KD (Grad-CAM)",
                    "Cosine Sim": gm["teacher_vs_student_noKD_gradcam_cos"],
                    "Pearson Corr": gm["teacher_vs_student_noKD_gradcam_pearson"],
                    "Top-25% IoU": gm["teacher_vs_student_noKD_gradcam_iou25"],
                    "Del@20% Conf Drop": gm["student_noKD_gradcam_del20_conf_drop"],
                },
                {
                    "Comparison": "Teacher vs. Student KD (Attention Rollout)",
                    "Cosine Sim": gm["teacher_vs_student_kd_rollout_cos"],
                    "Pearson Corr": gm["teacher_vs_student_kd_rollout_pearson"],
                    "Top-25% IoU": gm["teacher_vs_student_kd_rollout_iou25"],
                    "Del@20% Conf Drop": gm["teacher_gradcam_del20_conf_drop"],
                },
            ]
        )
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

    with st.expander("View Confusion Matrices & Multi-Class Grad-CAM Grid"):
        c1, c2 = st.columns(2)
        if os.path.exists("outputs/confusion_matrix_teacher.png"):
            c1.image("outputs/confusion_matrix_teacher.png", caption="Teacher (ViT-Base)", use_column_width=True)
        if os.path.exists("outputs/confusion_matrix_student_KD.png"):
            c2.image("outputs/confusion_matrix_student_KD.png", caption="Student KD (ViT-Tiny)", use_column_width=True)
        if os.path.exists("outputs/fig4_gradcam_comparison.png"):
            st.image("outputs/fig4_gradcam_comparison.png", caption="Multi-Class Grad-CAM & Attention Rollout Grid", use_column_width=True)

# ==================== TAB 3: AWS CLOUD TELEMETRY ==============================
with tab_cloud:
    st.markdown("### AWS EC2 `g4dn.xlarge` (NVIDIA T4) Load-Testing & Telemetry")
    aws_summary, ramp_hist, gpu_df = load_aws_telemetry()

    if not aws_summary.empty:
        st.dataframe(aws_summary, use_container_width=True, hide_index=True)
        st.caption(
            "Note: Single-image HTTP median latency (~300 ms) is dominated by network round-trip and JPEG decode/CPU "
            "preprocessing overhead, while pure GPU forward inference drops 3.2× (17.33 ms → 5.42 ms) with peak VRAM bounded at 689 MiB."
        )

    col_r, col_g = st.columns(2)
    with col_r:
        if ramp_hist is not None and not ramp_hist.empty:
            fig_ramp = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ramp.add_trace(
                go.Scatter(x=ramp_hist["Elapsed (s)"], y=ramp_hist["Requests/s"], name="Throughput (RPS)", line=dict(color="#38BDF8")),
                secondary_y=False,
            )
            fig_ramp.add_trace(
                go.Scatter(x=ramp_hist["Elapsed (s)"], y=ramp_hist["User Count"], name="Users", line=dict(color="#F59E0B", dash="dot")),
                secondary_y=True,
            )
            fig_ramp.update_layout(
                title="50-User Ramp Stress Test (58.00 RPS Peak, 0% Failures)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.65)",
                height=340,
            )
            fig_ramp.update_yaxes(title_text="Requests / sec", secondary_y=False)
            fig_ramp.update_yaxes(title_text="Concurrent Users", secondary_y=True)
            st.plotly_chart(fig_ramp, use_container_width=True)

    with col_g:
        if gpu_df is not None and not gpu_df.empty:
            sampled = gpu_df.iloc[::5]
            fig_gpu = make_subplots(specs=[[{"secondary_y": True}]])
            fig_gpu.add_trace(
                go.Scatter(x=sampled["Snapshot"], y=sampled["GPU Util (%)"], name="GPU Compute (%)", line=dict(color="#22C55E")),
                secondary_y=False,
            )
            fig_gpu.add_trace(
                go.Scatter(x=sampled["Snapshot"], y=sampled["VRAM (MiB)"], name="VRAM (MiB)", line=dict(color="#A855F7")),
                secondary_y=True,
            )
            fig_gpu.update_layout(
                title=f"NVIDIA T4 Telemetry ({len(gpu_df):,} nvidia-smi Snapshots)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.65)",
                height=340,
            )
            fig_gpu.update_yaxes(title_text="GPU Util (%)", secondary_y=False)
            fig_gpu.update_yaxes(title_text="VRAM (MiB)", secondary_y=True)
            st.plotly_chart(fig_gpu, use_container_width=True)
