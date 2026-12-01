import time
from pathlib import Path
from anomalib.data import MVTecAD
from anomalib.models.image.patchcore import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
OUT = ROOT / "results" / "patchcore" / "metal_nut"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    datamodule = MVTecAD(
        root=str(DATASET),
        category="metal_nut",
        train_batch_size=4,
        eval_batch_size=4,
        num_workers=0,
    )
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=True,
        coreset_sampling_ratio=0.01,
        num_neighbors=9,
    )
    engine = Engine(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        default_root_dir=str(OUT),
    )
    t0 = time.time()
    engine.fit(model=model, datamodule=datamodule)
    train_time = time.time() - t0
    print(f"Training time: {train_time:.2f}s")
    # save model
    ckpt = engine.trainer.checkpoint_callback.best_model_path
    print("Best checkpoint:", ckpt)
    # test
    t1 = time.time()
    test_results = engine.test(model=model, datamodule=datamodule, ckpt_path=ckpt)
    test_time = time.time() - t1
    print("Test results:", test_results)
    print("Test time:", test_time)

if __name__ == "__main__":
    main()
