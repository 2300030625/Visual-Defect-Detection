import argparse, json, time, csv
from pathlib import Path
from anomalib.data import MVTecAD
from anomalib.models.image.patchcore import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True)
    args = parser.parse_args()
    cat = args.category
    OUT = ROOT / "results" / "patchcore" / cat
    OUT.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(root=str(DATASET), category=cat, train_batch_size=4, eval_batch_size=4, num_workers=0)
    model = Patchcore(backbone="wide_resnet50_2", layers=["layer2","layer3"], pre_trained=True, coreset_sampling_ratio=0.01, num_neighbors=9)
    engine = Engine(max_epochs=1, accelerator="cpu", devices=1, default_root_dir=str(OUT))
    t0 = time.time()
    engine.fit(model=model, datamodule=datamodule)
    train_time = time.time() - t0
    ckpt = engine.trainer.checkpoint_callback.best_model_path
    print(f"[{cat}] Training time: {train_time:.2f}s")
    print(f"[{cat}] Checkpoint: {ckpt}")

    t1 = time.time()
    results = engine.test(model=model, datamodule=datamodule, ckpt_path=ckpt)
    test_time = time.time() - t1
    r = results[0] if isinstance(results, list) else results
    r["training_time_seconds"] = train_time
    r["test_time_seconds"] = test_time
    r["category"] = cat
    print(f"[{cat}] Test results: {r}")
    print(f"[{cat}] Test time: {test_time:.2f}s")

    with open(OUT / "metrics.json", "w") as f:
        json.dump(r, f, indent=2, default=str)
    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(r.keys()))
        w.writerow([r[k] for k in r.keys()])

    # save config
    cfg = {"model":"PatchCore","backbone":"wide_resnet50_2","layers":["layer2","layer3"],
           "pre_trained":True,"coreset_sampling_ratio":0.01,"num_neighbors":9,
           "category":cat,"checkpoint":str(ckpt)}
    with open(OUT / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    with open(OUT / "training_info.txt", "w") as f:
        f.write(f"category={cat}\ntrain_time={train_time}\ntest_time={test_time}\ncheckpoint={ckpt}\n")

if __name__ == "__main__":
    main()
