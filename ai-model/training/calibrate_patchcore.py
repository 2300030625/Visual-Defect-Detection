import argparse, json, random, shutil, time
from pathlib import Path
import numpy as np
from anomalib.data import MVTecAD
from anomalib.models.image.patchcore import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
OUTROOT = ROOT / "results" / "patchcore_calibrated"
SEED = 42

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    args = ap.parse_args()
    cat = args.category
    good_dir = DATASET / cat / "train" / "good"
    imgs = sorted(good_dir.glob("*.png"))
    random.seed(SEED)
    random.shuffle(imgs)
    n = len(imgs)
    split = int(0.8 * n)
    train_subset = imgs[:split]
    val_subset = imgs[split:]
    tmp = ROOT / "tmp_calib"
    catdir = tmp / cat
    if catdir.exists(): shutil.rmtree(catdir)
    (catdir / "train" / "good").mkdir(parents=True, exist_ok=True)
    (catdir / "test" / "good").mkdir(parents=True, exist_ok=True)
    for p in train_subset:
        shutil.copy(p, catdir / "train" / "good" / p.name)
    for p in val_subset:
        shutil.copy(p, catdir / "test" / "good" / p.name)
    outdir = OUTROOT / cat
    outdir.mkdir(parents=True, exist_ok=True)
    model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"], pre_trained=True, coreset_sampling_ratio=0.01, num_neighbors=9)
    dm = MVTecAD(root=str(tmp), category=cat, train_batch_size=4, eval_batch_size=4, num_workers=0)
    engine = Engine(accelerator="cpu", devices=1, default_root_dir=str(outdir))
    t0 = time.time()
    engine.fit(model=model, datamodule=dm)
    train_time = time.time() - t0
    ckpts = list((outdir).rglob("*.ckpt"))
    ckpt = str(sorted(ckpts, key=lambda x: x.stat().st_mtime)[-1])
    preds = engine.predict(model=model, ckpt_path=ckpt, data_path=str(catdir / "test" / "good"))
    scores = [float(p.pred_score) for p in preds]
    thr = float(np.percentile(scores, 95))
    meta = {
        "category": cat,
        "model": "patchcore",
        "fpr_criterion": 0.05,
        "validation_count": len(scores),
        "train_count": len(train_subset),
        "threshold": thr,
        "score_min": float(min(scores)),
        "score_max": float(max(scores)),
        "score_mean": float(np.mean(scores)),
        "checkpoint": ckpt,
        "seed": SEED,
        "train_time_seconds": train_time,
    }
    with open(outdir / "threshold.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(outdir / "ckpt_path.txt", "w") as f:
        f.write(ckpt)
    print(json.dumps(meta, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
