from __future__ import annotations

import os
import json
import time
import uuid
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "model" / "solar_resnet18_best.pth"
UPLOAD_FOLDER = PROJECT_DIR / "backend" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "bottom dirt",
    "break",
    "debris cover",
    "junction box heat",
    "hot cell",
    "shadow",
    "short circuit panel",
    "string short circuit",
    "substring open circuit",
    "healthy panel",
]

MODEL_INFO = {
    "name": "ResNet-18",
    "checkpoint": "solar_resnet18_best.pth",
}
DATASET_NAME = "PVF-10"

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


MODEL, DEVICE = load_model()

app = FastAPI(
    title="SolarGuard AI",
    description="Thermal Image Fault Detection Backend",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "SolarGuard AI backend is running with the trained ResNet-18 model.",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "SolarGuard AI Thermal Analysis",
        "model_loaded": True,
        "device": str(DEVICE),
        "model": MODEL_INFO,
        "dataset": DATASET_NAME,
    }


@app.get("/model-performance")
def model_performance():
    evaluation_path = PROJECT_DIR / "model" / "evaluation_results.json"
    history_path = PROJECT_DIR / "model" / "training_history.json"

    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        training_history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Model performance data is currently unavailable. Make sure the FastAPI backend is running."
            },
        )

    return {"evaluation": evaluation, "training_history": training_history}


def get_maintenance_guidance(label: str) -> str:
    guidance_map = {
        "bottom dirt": "Inspect the module surface for dirt or debris and clean according to site safety procedures.",
        "break": "Inspect the module for mechanical damage and verify the panel integrity before maintenance.",
        "debris cover": "Inspect for surface debris or obstruction and remove it using approved cleaning procedures.",
        "junction box heat": "Inspect the junction box and nearby wiring for overheating or connection issues.",
        "hot cell": "Inspect the affected module for localized overheating and verify the electrical condition before maintenance.",
        "shadow": "Inspect the installation for persistent shading or obstruction affecting the module.",
        "short circuit panel": "Inspect the affected panel for electrical faults and verify the circuit condition before servicing.",
        "string short circuit": "Inspect the DC string and connections for short-circuit conditions and verify the electrical integrity.",
        "substring open circuit": "Inspect the affected circuit path for open connections and verify continuity before repair.",
        "healthy panel": "No fault class was identified by the model. Continue routine inspection.",
    }
    return guidance_map.get(label.strip().lower(), "Inspect the module and verify the electrical condition before maintenance.")


def build_analysis_payload(label: str, confidence: float, probabilities: list[dict]):
    normalized_label = label.strip().lower()
    severity = "Not determined by classification model"

    if normalized_label == "healthy panel":
        condition = "Healthy Panel"
        fault_type = "No Fault Detected"
        recommendation = "No fault class was identified by the model. Continue routine inspection."
    else:
        condition = label.title()
        fault_type = label.title()
        recommendation = get_maintenance_guidance(normalized_label)

    return {
        "condition": condition,
        "fault_type": fault_type,
        "severity": severity,
        "predicted_class": label,
        "confidence": round(confidence * 100, 2),
        "recommendation": recommendation,
        "probabilities": probabilities,
    }


@app.post("/analyze")
async def analyze_thermal_image(file: UploadFile = File(...)):
    start_time = time.perf_counter()

    try:
        allowed_types = {"image/jpeg", "image/jpg", "image/jfif", "image/png", "image/tiff", "image/webp"}
        filename = (file.filename or "").lower()

        if file.content_type not in allowed_types and not filename.endswith((".jpg", ".jpeg", ".jfif", ".png", ".tif", ".tiff", ".webp")):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please upload a valid image file (.png, .jpg, .jpeg, .jfif, .tif, .tiff, or .webp).",
                },
            )

        image_bytes = await file.read()

        try:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": f"Unable to decode the uploaded image. Please use a valid image file.",
                },
            )

        image_width, image_height = image.size
        input_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = MODEL(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        probability_entries = [
            {
                "label": CLASS_NAMES[index],
                "confidence": round(float(probability.item() * 100), 2),
                "probability": round(float(probability.item()), 6),
                "rank": index + 1,
            }
            for index, probability in enumerate(probabilities)
        ]

        probability_entries.sort(key=lambda item: item["probability"], reverse=True)
        top_prediction = probability_entries[0]
        top_label = top_prediction["label"]
        top_confidence = float(top_prediction["probability"])

        probability_dict = {entry["label"]: float(entry["probability"]) for entry in probability_entries}
        analysis = build_analysis_payload(top_label, top_confidence, probability_entries)

        original_filename = file.filename or "thermal_image"
        extension = os.path.splitext(original_filename)[1] or ".png"
        save_name = f"{uuid.uuid4()}{extension}"
        image.save(UPLOAD_FOLDER / save_name)

        processing_time = round(time.perf_counter() - start_time, 4)

        return {
            "success": True,
            "filename": original_filename,
            "saved_filename": save_name,
            "model": MODEL_INFO,
            "dataset": DATASET_NAME,
            "image": {
                "width": image_width,
                "height": image_height,
            },
            "prediction": {
                "class": top_label,
                "confidence": round(top_confidence, 6),
                "label": top_label,
            },
            "probabilities": probability_dict,
            "class_probabilities": probability_entries,
            "confidence": round(top_confidence * 100, 2),
            "processing_time": processing_time,
            "analysis": analysis,
        }

    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "The image could not be analyzed. Please check the file and try again.",
            },
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
