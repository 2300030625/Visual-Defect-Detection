import json, time
from pathlib import Path
from anomalib.data import MVTecAD
from anomalib.models.image.patchcore import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
CKPT = ROOT / "results" / "patchcore" / "metal_nut" / "Patchcore" / "MVTecAD" / "metal_nut" / "v2" / "weights" / "lightning" / "model.ckpt"
OUT = ROOT / "results" / "patchcore" / "metal_nut"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    datamodule = MVTecAD(root=str(DATASET), category="metal_nut", train_batch_size=4, eval_batch_size=4, num_workers=0)
    model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"], pre_trained=True, coreset_sampling_ratio=0.01, num_neighbors=9)
    engine = Engine(accelerator="cpu", devices=1, default_root_dir=str(OUT))
    t0 = time.time()
    results = engine.test(model=model, datamodule=datamodule, ckpt_path=str(CKPT))
    t = time.time() - t0
    print("RESULTS:", results)
    print("TEST TIME:", t)
    # normalize
    r = results[0] if isinstance(results, list) else results
    r["test_time_seconds"] = t
    with open(OUT / "metrics.json", "w") as f:
        json.dump(r, f, indent=2, default=str)
    # csv
    import csv
    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(r.keys()))
        w.writerow([r[k] for k in r.keys()])

if __name__ == "__main__":
    main()
