import os, json, uuid, time, shutil
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from PIL import Image
import torch
from anomalib.models.image.patchcore import Patchcore
from anomalib.models.image.stfpm import Stfpm
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
HISTORY = ROOT / "backend" / "history"
HEATMAPS = ROOT / "backend" / "heatmaps"
OVERLAYS = ROOT / "backend" / "overlays"
MASKS = ROOT / "backend" / "masks"
REPORTS = ROOT / "backend" / "reports"
for d in (HISTORY, HEATMAPS, OVERLAYS, MASKS, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

CATEGORIES = ["bottle", "cable", "metal_nut", "screw", "tile"]

CKPT = {
    "patchcore": {
        "bottle": ROOT/"results"/"patchcore"/"bottle"/"Patchcore"/"MVTecAD"/"bottle"/"v0"/"weights"/"lightning"/"model.ckpt",
        "cable": ROOT/"results"/"patchcore"/"cable"/"Patchcore"/"MVTecAD"/"cable"/"v0"/"weights"/"lightning"/"model.ckpt",
        "metal_nut": ROOT/"results"/"patchcore"/"metal_nut"/"Patchcore"/"MVTecAD"/"metal_nut"/"v2"/"weights"/"lightning"/"model.ckpt",
        "screw": ROOT/"results"/"patchcore"/"screw"/"Patchcore"/"MVTecAD"/"screw"/"v0"/"weights"/"lightning"/"model.ckpt",
        "tile": ROOT/"results"/"patchcore"/"tile"/"Patchcore"/"MVTecAD"/"tile"/"v0"/"weights"/"lightning"/"model.ckpt",
    },
    "stfpm": {
        "bottle": ROOT/"results"/"stfpm"/"bottle"/"Stfpm"/"MVTecAD"/"bottle"/"v0"/"weights"/"lightning"/"model.ckpt",
        "cable": ROOT/"results"/"stfpm"/"cable"/"Stfpm"/"MVTecAD"/"cable"/"v0"/"weights"/"lightning"/"model.ckpt",
        "metal_nut": ROOT/"results"/"stfpm"/"metal_nut"/"Stfpm"/"MVTecAD"/"metal_nut"/"v1"/"weights"/"lightning"/"model.ckpt",
        "screw": ROOT/"results"/"stfpm"/"screw"/"Stfpm"/"MVTecAD"/"screw"/"v0"/"weights"/"lightning"/"model.ckpt",
        "tile": ROOT/"results"/"stfpm"/"tile"/"Stfpm"/"MVTecAD"/"tile"/"v0"/"weights"/"lightning"/"model.ckpt",
    },
}

MODELS = {
    "patchcore": lambda: Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"], pre_trained=True, coreset_sampling_ratio=0.01, num_neighbors=9),
    "stfpm": lambda: Stfpm(backbone="resnet18", layers=["layer1","layer2","layer3"]),
}

app = FastAPI(title="Defect Detection Backend")
app.mount("/files", StaticFiles(directory=str(ROOT/"backend")), name="files")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def load_model(model_name, category):
    model = MODELS[model_name]()
    ckpt = CKPT[model_name][category]
    return model, ckpt

def infer(model_name, category, img_path):
    model, ckpt = load_model(model_name, category)
    engine = Engine(accelerator="cpu", devices=1)
    preds = engine.predict(model=model, ckpt_path=str(ckpt), data_path=str(img_path))
    p = preds[0]
    score = float(p.pred_score)
    amap = p.anomaly_map
    if isinstance(amap, torch.Tensor):
        amap = amap.detach().cpu().numpy()
    amap = np.asarray(amap).squeeze()
    # normalize to 0-1
    mn, mx = amap.min(), amap.max()
    if mx - mn > 0:
        amap_n = (amap - mn) / (mx - mn)
    else:
        amap_n = amap
    orig = Image.open(img_path).convert("RGB")
    amap_img = Image.fromarray((amap_n * 255).astype(np.uint8)).resize(orig.size)
    heatmap = amap_img.convert("RGB")
    # overlay
    overlay = Image.blend(orig, heatmap, 0.5)
    return score, amap, amap_n, orig, heatmap, overlay

@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.get("/categories")
def categories():
    return {"categories": CATEGORIES}

@app.get("/models")
def models():
    return {"models": list(MODELS.keys())}

@app.post("/predict")
async def predict(category: str = Form(...), model: str = Form(...), file: UploadFile = File(...)):
    if category not in CATEGORIES:
        raise HTTPException(400, "unsupported category")
    if model not in MODELS:
        raise HTTPException(400, "unsupported model")
    pid = str(uuid.uuid4())
    tmp = ROOT / "backend" / "tmp_uploads"
    tmp.mkdir(exist_ok=True)
    fpath = tmp / f"{pid}.png"
    with open(fpath, "wb") as f:
        shutil.copyfileobj(file.file, f)
    score, amap, amap_n, orig, heatmap, overlay = infer(model, category, fpath)
    # save artifacts
    heatmap_path = HEATMAPS / f"{pid}.png"
    overlay_path = OVERLAYS / f"{pid}.png"
    heatmap.save(heatmap_path)
    overlay.save(overlay_path)
    mask_path = None
    # severity classification by anomaly score ranges
    if score is None or not isinstance(score, (int, float)):
        cls = "unavailable"
    elif score <= 0.25:
        cls = "Normal"
    elif score <= 0.50:
        cls = "Light Damage"
    elif score <= 0.75:
        cls = "Medium Damage"
    else:
        cls = "High Damage"
    record = {
        "prediction_id": pid,
        "timestamp": datetime.utcnow().isoformat(),
        "category": category,
        "model": model,
        "anomaly_score": score,
        "classification": cls,
        "heatmap_path": str(heatmap_path),
        "overlay_path": str(overlay_path),
        "mask_path": mask_path,
    }
    with open(HISTORY / f"{pid}.json", "w") as f:
        json.dump(record, f, indent=2)
    return record

@app.post("/predict/batch")
async def predict_batch(category: str = Form(...), model: str = Form(...), files: list[UploadFile] = File(...)):
    results = []
    for uf in files:
        # reuse predict logic by saving
        pid = str(uuid.uuid4())
        tmp = ROOT / "backend" / "tmp_uploads"
        tmp.mkdir(exist_ok=True)
        fpath = tmp / f"{pid}.png"
        with open(fpath, "wb") as f:
            shutil.copyfileobj(uf.file, f)
        score, amap, amap_n, orig, heatmap, overlay = infer(model, category, fpath)
        heatmap_path = HEATMAPS / f"{pid}.png"
        overlay_path = OVERLAYS / f"{pid}.png"
        heatmap.save(heatmap_path)
        overlay.save(overlay_path)
        mask_path = None
        if score is None or not isinstance(score, (int, float)):
            cls = "unavailable"
        elif score <= 0.25:
            cls = "Normal"
        elif score <= 0.50:
            cls = "Light Damage"
        elif score <= 0.75:
            cls = "Medium Damage"
        else:
            cls = "High Damage"
        record = {
            "prediction_id": pid,
            "timestamp": datetime.utcnow().isoformat(),
            "category": category,
            "model": model,
            "anomaly_score": score,
            "classification": cls,
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path),
            "mask_path": None,
        }
        with open(HISTORY / f"{pid}.json", "w") as f:
            json.dump(record, f, indent=2)
        results.append(record)
    return {"results": results}

@app.get("/history")
def history():
    recs = []
    for p in sorted(HISTORY.glob("*.json")):
        recs.append(json.loads(p.read_text()))
    return {"history": recs}

@app.get("/history/{prediction_id}")
def get_history(prediction_id: str):
    p = HISTORY / f"{prediction_id}.json"
    if not p.exists():
        raise HTTPException(404, "not found")
    return json.loads(p.read_text())

@app.delete("/history/{prediction_id}")
def del_history(prediction_id: str):
    p = HISTORY / f"{prediction_id}.json"
    if not p.exists():
        raise HTTPException(404, "not found")
    p.unlink()
    return {"deleted": prediction_id}

@app.get("/sample-images")
def sample_images():
    samples = []
    for c in CATEGORIES:
        d = DATASET / c / "test"
        if d.exists():
            imgs = list(d.rglob("*.png"))[:3]
            for im in imgs:
                samples.append({"category": c, "path": str(im)})
    return {"samples": samples}

@app.get("/reports/{prediction_id}")
def report(prediction_id: str):
    rec = get_history(prediction_id)
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Defect Detection Inspection Report", ln=True)
    pdf.cell(0, 10, f"Prediction ID: {rec['prediction_id']}", ln=True)
    pdf.cell(0, 10, f"Timestamp: {rec['timestamp']}", ln=True)
    pdf.cell(0, 10, f"Category: {rec['category']}", ln=True)
    pdf.cell(0, 10, f"Model: {rec['model']}", ln=True)
    pdf.cell(0, 10, f"Anomaly Score: {rec['anomaly_score']}", ln=True)
    pdf.cell(0, 10, f"Classification: {rec['classification']}", ln=True)
    # images
    for label, key in [("Original", None), ("Heatmap", "heatmap_path"), ("Overlay", "overlay_path")]:
        path = rec.get(key) if key else None
        if path and Path(path).exists():
            pdf.cell(0, 10, label, ln=True)
            pdf.image(path, w=80)
    out = REPORTS / f"{prediction_id}.pdf"
    pdf.output(str(out))
    return FileResponse(str(out), media_type="application/pdf", filename=f"{prediction_id}.pdf")
