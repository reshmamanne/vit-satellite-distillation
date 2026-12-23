# Vision Transformer Scalability and Efficiency via Knowledge Distillation (EuroSAT)

**Enhanced via Explainability (Patch-Token Grad-CAM & Attention Rollout) and Validated on Public Cloud GPU Inference Load-Testing (AWS EC2 T4)**

---

## Project Overview

1. **Baseline Methodology:** Teacher–Student Knowledge Distillation (`ViT-Base` → `ViT-Tiny`) evaluated on the 10-class EuroSAT Sentinel-2 RGB satellite dataset (27,000 images, stratified 80/10/10 split).
2. **Explainability Extension:** Class-specific **ViT Grad-CAM** (hooking `blocks[-1]` input patch tokens) and gradient-free **Attention Rollout**, exposed interactively in `app.py` and quantitatively evaluated in `eval_gradcam.py`.
3. **Real-Time Cloud Test System:** Asynchronous FastAPI inference microservice (`server.py`) deployed on **AWS EC2 `g4dn.xlarge` (NVIDIA T4 GPU)** and load-tested with **Locust** (`locustfile.py`) + `nvidia-smi` telemetry (`gpu_log.csv`).
4. **Paper Generation:** Automated IEEE-style `.docx` generator (`gen_paper.py`) backed directly by `outputs/results.json`, `outputs/gradcam_eval.json`, AWS Locust CSVs, and `gpu_log.csv`.

---

## Repository Structure

| File | Purpose |
|---|---|
| `train.py` | Reproducible Teacher (`ViT-Base`), Student KD (`ViT-Tiny`), and Student no-KD training + test evaluation |
| `dataset.py` | Standalone EuroSAT download & 80/20 loader smoke test |
| `explainability.py` | Shared ViT model loader, Grad-CAM, and Attention Rollout utilities |
| `eval_gradcam.py` | Checkpoint verification + stratified test explainability evaluation (`outputs/gradcam_eval.json`, `outputs/fig4_gradcam_comparison.png`) |
| `app.py` | Interactive Streamlit dashboard comparing Teacher vs. Student predictions, latency, Grad-CAM, and Attention Rollout |
| `server.py` | FastAPI inference service (`/`, `/predict`, `/predict/student`, `/predict/teacher`) |
| `locustfile.py` | Distributed Locust load-testing script (`3:1` student:teacher traffic) |
| `gpu_summary.py` | Parses `gpu_log.csv` (`nvidia-smi`) for peak GPU utilization and VRAM |
| `gen_paper.py` | Generates `IEEE_Research_Paper_ViT_Distillation_EuroSAT.docx` from live artifacts |
| `outputs/` | Saved split (`split.pt`), metrics (`results.json`, `history.json`, `gradcam_eval.json`), reports, confusion matrices, curves, and Grad-CAM grid |

---

## Setup & Usage

```bash
pip install -r requirements.txt
```

### 1. Train & Evaluate Models (GPU recommended)
```bash
python train.py
```

### 2. Run Quantitative & Visual Explainability Evaluation
```bash
python eval_gradcam.py --samples-per-class 5
```

### 3. Launch Interactive Explainability Dashboard
```bash
streamlit run app.py
```

### 4. Run Cloud Inference API & Locust Load Test
```bash
uvicorn server:app --host 0.0.0.0 --port 8000
locust -f locustfile.py --host http://localhost:8000
```

### 5. Generate IEEE Research Paper (.docx)
```bash
python gen_paper.py
```
