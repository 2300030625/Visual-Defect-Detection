import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
for c in ["bottle","cable","screw","tile"]:
    m = json.load(open(ROOT/"results"/"patchcore"/c/"metrics.json"))
    lines = [f"PatchCore Baseline Report - {c}", "="*40,
        f"image_AUROC: {m['image_AUROC']:.4f}",
        f"image_F1Score: {m['image_F1Score']:.4f}",
        f"pixel_AUROC: {m['pixel_AUROC']:.4f}",
        f"pixel_F1Score: {m['pixel_F1Score']:.4f}",
        f"training_time_seconds: {m['training_time_seconds']:.2f}",
        f"test_time_seconds: {m['test_time_seconds']:.2f}"]
    (ROOT/"reports"/f"patchcore_{c}_report.txt").write_text("\n".join(lines))
print("done")
