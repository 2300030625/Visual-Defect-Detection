import json, csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "patchcore"
cats = ["metal_nut","bottle","cable","screw","tile"]
# metal_nut metrics from earlier saved file
metal = json.load(open(ROOT/"results"/"patchcore"/"metal_nut"/"metrics.json"))
rows = [metal]
for c in ["bottle","cable","screw","tile"]:
    rows.append(json.load(open(OUT/c/"metrics.json")))

# metal_nut doesn't have training_time in metrics? it does? check
for r in rows:
    print(r["category"], r.get("training_time_seconds"))

# build comparison
comp = []
for r in rows:
    comp.append({
        "category": r["category"],
        "train_good": {"metal_nut":220,"bottle":209,"cable":224,"screw":320,"tile":230}[r["category"]],
        "test_total": {"metal_nut":115,"bottle":83,"cable":150,"screw":160,"tile":117}[r["category"]],
        "image_AUROC": r["image_AUROC"],
        "image_F1Score": r["image_F1Score"],
        "pixel_AUROC": r["pixel_AUROC"],
        "pixel_F1Score": r["pixel_F1Score"],
        "training_time_seconds": r.get("training_time_seconds"),
        "test_time_seconds": r.get("test_time_seconds"),
        "avg_inference_time_seconds": r.get("test_time_seconds",0)/{"metal_nut":115,"bottle":83,"cable":150,"screw":160,"tile":117}[r["category"]],
    })

with open(OUT/"patchcore_five_category_comparison.json","w") as f:
    json.dump(comp, f, indent=2)
with open(OUT/"patchcore_five_category_comparison.csv","w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(comp[0].keys()))
    w.writeheader(); w.writerows(comp)

# report
lines = ["PatchCore Five-Category Summary","="*40]
for c in comp:
    lines.append(f"{c['category']}: imgAUROC={c['image_AUROC']:.4f} imgF1={c['image_F1Score']:.4f} pixAUROC={c['pixel_AUROC']:.4f} pixF1={c['pixel_F1Score']:.4f} train={c['training_time_seconds']:.1f}s")
with open(ROOT/"reports"/"patchcore_five_category_summary.txt","w") as f:
    f.write("\n".join(lines))
print("\n".join(lines))
