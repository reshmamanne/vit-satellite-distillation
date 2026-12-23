import io
import torch
import timm
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from torchvision import transforms

app = FastAPI(title="ViT Satellite Inference API")

# EuroSAT Dataset Class Names
CLASS_NAMES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
    'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
    'River', 'SeaLake'
]

num_classes = len(CLASS_NAMES)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load both models so the paper's teacher-vs-student comparison can be served
# identically, on the same host, under the same load test.
student_model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=num_classes)
student_model.load_state_dict(torch.load('student_vit_tiny.pth', map_location=device))
student_model.to(device)
student_model.eval()

teacher_model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
teacher_model.load_state_dict(torch.load('teacher_vit_base.pth', map_location=device))
teacher_model.to(device)
teacher_model.eval()

MODELS = {"student": student_model, "teacher": teacher_model}

# Image Preprocessing Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


@app.get("/")
def home():
    return {"status": "Inference API is running", "device": str(device), "models": list(MODELS)}


def _run_inference(model, img_bytes: bytes) -> dict:
    """
    Blocking (CPU/GPU-bound) work: decode image, preprocess, forward pass.
    Kept as a plain sync function so it can be off-loaded to a worker thread
    via run_in_threadpool below, instead of blocking the async event loop.
    """
    try:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError("Uploaded file is not a valid image")

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        conf, predicted = torch.max(probs, dim=0)

    return {
        "class_name": CLASS_NAMES[predicted.item()],
        "confidence_pct": round(conf.item() * 100, 2),
        "status": "success",
    }


async def _predict(model_key: str, file: UploadFile) -> dict:
    contents = await file.read()
    if not contents:
        # 400 Bad Request: client sent no data. Previously this and every
        # other failure mode returned HTTP 200 with status:"failed" in the
        # body, so Locust (and any real client checking status codes) would
        # count these as successful requests.
        raise HTTPException(status_code=400, detail="Empty file upload")
    try:
        # Off-load the blocking decode + forward pass to a worker thread so
        # this request doesn't stall the event loop for every other
        # concurrent request while the model runs.
        return await run_in_threadpool(_run_inference, MODELS[model_key], contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    """Default endpoint, kept for backward compatibility: serves the Student (ViT-Tiny)."""
    return await _predict("student", file)


@app.post("/predict/student")
async def predict_student_endpoint(file: UploadFile = File(...)):
    return await _predict("student", file)


@app.post("/predict/teacher")
async def predict_teacher_endpoint(file: UploadFile = File(...)):
    return await _predict("teacher", file)