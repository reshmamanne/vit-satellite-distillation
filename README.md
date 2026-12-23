# Vision Transformer Scalability and Efficiency via Knowledge Distillation (EuroSAT)

**Enhanced via Patch-Token Grad-CAM & Attention Rollout Explainability and Validated on AWS EC2 T4 GPU**

🔗 **Live Interactive Demo:** https://vit-satellite-distillation-jv7relqfijcln3hnpzrr8z.streamlit.app/

---

## Project Overview

1. **Baseline Methodology:** Teacher–Student Knowledge Distillation (`ViT-Base` → `ViT-Tiny`) evaluated on the 10-class EuroSAT Sentinel-2 RGB satellite dataset (27,000 images, stratified 80/10/10 split).
2. **Explainability Extension:** Class-specific **ViT Patch-Token Grad-CAM** (hooking `blocks[-1]` input tokens) and gradient-free **Attention Rollout**, plus a calibrated **`[CLS]` Mahalanobis OOD guardrail** to reject non-satellite uploads.
3. **Real-Time Cloud Test System:** Asynchronous FastAPI inference microservice (`server.py`) deployed on **AWS EC2 `g4dn.xlarge` (NVIDIA T4 GPU)** and load-tested with **Locust** (`locustfile.py`) + `nvidia-smi` telemetry (`gpu_log.csv`).

---

## Key Results

| Metric | Teacher (`ViT-Base`) | Student KD (`ViT-Tiny`) | Impact |
|---|---|---|---|
| **Test Top-1 Accuracy** (`N=2,700`) | `98.59%` | `98.59%` | **0.00% drop** |
| **Macro F1** | `0.9855` | `0.9855` | Parity |
| **Parameters** | `85.81 M` | `5.53 M` | **15.5× smaller** |
| **Compute (GFLOPs / forward)** | `35.13` | `2.51` | **14.0× fewer FLOPs** |
| **Tesla T4 Latency (p50, batch=1)** | `17.33 ms` | `5.42 ms` | **3.2× faster** |
| **Grad-CAM Alignment vs. no-KD** | — | `0.1337` vs `0.0553` Pearson | **>2.4× higher** |
| **AWS T4 50-User Stress Test** | — | `58.00 RPS`, `0.00%` fail | `689 MiB` peak VRAM |

---

## Repository Structure

| File / Folder | Purpose |
|---|---|
| `app.py` | Interactive 3-tab Streamlit dashboard (Live Inference & Explainability, KD Benchmarks, AWS Cloud Telemetry) |
| `explainability.py` | Shared ViT model loader, Grad-CAM, Attention Rollout, and OOD guardrail |
| `calibrate_ood.py` | Calibrates `[CLS]` Mahalanobis & cosine OOD thresholds into `outputs/ood_stats.pt` |
| `train.py` | Reproducible Teacher (`ViT-Base`), Student KD (`ViT-Tiny`), and Student no-KD training + evaluation |
| `eval_gradcam.py` | Quantitative Grad-CAM & Attention Rollout alignment + faithfulness evaluation |
| `server.py` | FastAPI inference service (`/`, `/predict`, `/predict/student`, `/predict/teacher`) |
| `locustfile.py` | Distributed Locust load-testing script (`3:1` student:teacher traffic) |
| `gpu_summary.py` | Parses `gpu_log.csv` (`nvidia-smi`) for peak GPU utilization and VRAM |
| `dataset.py` | Standalone EuroSAT download & 80/20 loader script |
| `samples/` | Held-out EuroSAT test samples across all 10 classes for live cloud demo |
| `outputs/` | Metrics (`results.json`, `history.json`, `gradcam_eval.json`, `ood_stats.pt`), curves, and confusion matrices |

---

## Local Setup & Usage

```bash
pip install -r requirements.txt
```

### 1. Launch Interactive Explainability Dashboard
```bash
streamlit run app.py
```

### 2. Run Cloud Inference API & Locust Load Test
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
locust -f locustfile.py --host http://localhost:8000
```

### 3. Train Models / Run Grad-CAM Evaluation (Full Dataset Required)
```bash
python train.py
python eval_gradcam.py --samples-per-class 5
```
