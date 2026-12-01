import json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results"/"stfpm"
cats = ["metal_nut","bottle","cable","screw","tile"]
rows=[]
for c in cats:
    m=json.load(open(OUT/c/"metrics.json"))
    rows.append(m)
comp=[]
for r in rows:
    comp.append({
        "category": r["category"],
        "train_good": {"metal_nut":220,"bottle":209,"cable":224,"screw":320,"tile":230}[r["category"]],
        "test_total": {"metal_nut":115,"bottle":83,"cable":150,"screw":160,"tile":117}[r["category"]],
        "image_AUROC": r["image_AUROC"],
        "image_F1Score": r["image_F1Score"],
        "pixel_AUROC": r["pixel_AUROC"],
        "pixel_F1Score": r["pixel_F1Score"],
        "training_time_seconds": r["training_time_seconds"],
        "test_time_seconds": r["test_time_seconds"],
        "avg_inference_time_seconds": r["test_time_seconds"]/{"metal_nut":115,"bottle":83,"cable":150,"screw":160,"tile":117}[r["category"]],
    })
with open(OUT/"stfpm_five_category_comparison.json","w") as f:
    json.dump(comp, f, indent=2)
with open(OUT/"stfpm_five_category_comparison.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(comp[0].keys())); w.writeheader(); w.writerows(comp)
lines=["STFPM Five-Category Summary","="*40]
for c in comp:
    lines.append(f"{c['category']}: imgAUROC={c['image_AUROC']:.4f} imgF1={c['image_F1Score']:.4f} pixAUROC={c['pixel_AUROC']:.4f} pixF1={c['pixel_F1Score']:.4f} train={c['training_time_seconds']:.1f}s")
(ROOT/"reports"/"stfpm_five_category_summary.txt").write_text("\n".join(lines))
print("\n".join(lines))
# PatchCore vs STFPM
pc=json.load(open(ROOT/"results"/"patchcore"/"patchcore_five_category_comparison.json"))
cmp_rows=[]
for p in pc:
    s=next(x for x in comp if x["category"]==p["category"])
    cmp_rows.append({
        "category": p["category"],
        "patchcore_image_AUROC": p["image_AUROC"],
        "stfpm_image_AUROC": s["image_AUROC"],
        "patchcore_pixel_AUROC": p["pixel_AUROC"],
        "stfpm_pixel_AUROC": s["pixel_AUROC"],
        "patchcore_image_F1": p["image_F1Score"],
        "stfpm_image_F1": s["image_F1Score"],
        "patchcore_pixel_F1": p["pixel_F1Score"],
        "stfpm_pixel_F1": s["pixel_F1Score"],
        "patchcore_train_s": p["training_time_seconds"],
        "stfpm_train_s": s["training_time_seconds"],
        "patchcore_avg_inf_s": p["avg_inference_time_seconds"],
        "stfpm_avg_inf_s": s["avg_inference_time_seconds"],
    })
mcd=ROOT/"results"/"model_comparison"; mcd.mkdir(parents=True,exist_ok=True)
with open(mcd/"patchcore_vs_stfpm.json","w") as f: json.dump(cmp_rows,f,indent=2)
with open(mcd/"patchcore_vs_stfpm.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(cmp_rows[0].keys())); w.writeheader(); w.writerows(cmp_rows)
rep=["PatchCore vs STFPM","="*40]
for r in cmp_rows:
    rep.append(f"{r['category']}: PC imgAUROC={r['patchcore_image_AUROC']:.4f} STFPM imgAUROC={r['stfpm_image_AUROC']:.4f}")
(ROOT/"reports"/"patchcore_vs_stfpm_report.txt").write_text("\n".join(rep))
print("\n".join(rep))
