import os, json, csv
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT/"dataset"
RESULTS = ROOT/"results"
SAMPLES = RESULTS/"dataset_samples"
SAMPLES.mkdir(parents=True, exist_ok=True)
EXTS = {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}

def is_img(p): return p.is_file() and p.suffix.lower() in EXTS

def count(p):
    return sum(1 for f in p.rglob("*") if is_img(f)) if p.exists() else 0

def mask_for_test(cat, defect_type, name):
    # ground_truth/<defect_type>/<name without ext>_mask.png
    stem = Path(name).stem
    gt_dir = cat/"ground_truth"/defect_type
    if not gt_dir.exists(): return None
    for f in gt_dir.iterdir():
        if f.is_file() and f.stem.startswith(stem) and "mask" in f.name:
            return f
    # fallback: any file starting with stem
    for f in gt_dir.iterdir():
        if f.is_file() and f.stem.startswith(stem):
            return f
    return None

cats = sorted(d for d in DATASET.iterdir() if d.is_dir() and d.name != "dataset" and (d/"train").exists())
assert len(cats)==15, f"Expected 15 categories, found {len(cats)}"

rows=[]
issues=[]
corrupt=[]
dims_counter={}
formats=set()
total_train=0; total_test=0; total_gt=0; total_normal_test=0; total_defect_test=0
missing_masks=[]

for cat in cats:
    train_good = cat/"train"/"good"
    test_dir = cat/"test"
    gt_dir = cat/"ground_truth"
    train_n = count(train_good)
    test_n = count(test_dir)
    gt_n = count(gt_dir)
    total_train += train_n
    total_test += test_n
    total_gt += gt_n

    # defect types from test subdirs
    defect_types = [d for d in test_dir.iterdir() if d.is_dir()] if test_dir.exists() else []
    cat_normal_test=0; cat_defect_test=0
    for dt in defect_types:
        imgs = [f for f in dt.iterdir() if is_img(f)]
        if dt.name=="good":
            cat_normal_test += len(imgs)
        else:
            cat_defect_test += len(imgs)
            for f in imgs:
                m = mask_for_test(cat, dt.name, f.name)
                if m is None:
                    missing_masks.append(f"{cat.name}/{dt.name}/{f.name}")
    total_normal_test += cat_normal_test
    total_defect_test += cat_defect_test

    # check image dims/formats/corrupt
    for sub in [train_good, test_dir]:
        if not sub.exists(): continue
        for f in sub.rglob("*"):
            if not is_img(f): continue
            try:
                with Image.open(f) as im:
                    im.verify()
                with Image.open(f) as im:
                    dims_counter[im.size]=dims_counter.get(im.size,0)+1
                    formats.add(im.format)
            except Exception as e:
                corrupt.append(str(f))
    # ground truth masks integrity
    if gt_dir.exists():
        for f in gt_dir.rglob("*"):
            if is_img(f):
                try:
                    with Image.open(f) as im: im.verify()
                except Exception as e:
                    corrupt.append(str(f))

    # mask count vs defective test count sanity
    if gt_n != cat_defect_test:
        issues.append(f"{cat.name}: ground_truth masks={gt_n} vs defective test images={cat_defect_test}")

    rows.append({
        "category": cat.name,
        "train_good": train_n,
        "test_total": test_n,
        "test_normal": cat_normal_test,
        "test_defective": cat_defect_test,
        "ground_truth_masks": gt_n,
        "defect_types": ",".join(d.name for d in defect_types),
    })

# Write CSV
with open(RESULTS/"dataset_summary.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
    w.writerow({"category":"TOTAL","train_good":total_train,"test_total":total_test,
                "test_normal":total_normal_test,"test_defective":total_defect_test,
                "ground_truth_masks":total_gt,"defect_types":""})

with open(RESULTS/"dataset_summary.json","w") as f:
    json.dump({"categories":rows,"totals":{"train_good":total_train,"test_total":total_test,
        "test_normal":total_normal_test,"test_defective":total_defect_test,
        "ground_truth_masks":total_gt},"dimensions":{str(k):v for k,v in dims_counter.items()},
        "formats":sorted(formats)}, f, indent=2)

# Visual samples for 5 categories
sample_cats = ["bottle","cable","metal_nut","screw","tile"]
for catname in sample_cats:
    cat = DATASET/catname
    # normal sample
    normal_files = sorted((cat/"test"/"good").glob("*")) if (cat/"test"/"good").exists() else []
    # defective: pick first defect type that has images
    defect_type=None; defect_file=None
    for dt in sorted((cat/"test").iterdir()):
        if dt.is_dir() and dt.name!="good":
            fs=[f for f in dt.iterdir() if is_img(f)]
            if fs:
                defect_type=dt.name; defect_file=sorted(fs)[0]; break
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    # normal
    if normal_files:
        with Image.open(normal_files[0]) as im:
            axes[0].imshow(im); axes[0].set_title(f"{catname} normal"); axes[0].axis("off")
    else:
        axes[0].text(0.5,0.5,"no normal",ha="center"); axes[0].axis("off")
    # defective
    if defect_file:
        with Image.open(defect_file) as im:
            axes[1].imshow(im); axes[1].set_title(f"{catname} defective ({defect_type})"); axes[1].axis("off")
        m = mask_for_test(cat, defect_type, defect_file.name)
        if m:
            with Image.open(m) as im:
                axes[2].imshow(im, cmap="gray"); axes[2].set_title("ground truth mask"); axes[2].axis("off")
        else:
            axes[2].text(0.5,0.5,"no mask",ha="center"); axes[2].axis("off")
    else:
        axes[1].text(0.5,0.5,"no defective",ha="center"); axes[1].axis("off")
        axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(SAMPLES/f"{catname}_samples.png", dpi=100)
    plt.close()

# report
lines=[]
lines.append("DATASET VALIDATION REPORT")
lines.append("="*60)
lines.append(f"Categories: {len(cats)}")
lines.append(f"Total train/good: {total_train}")
lines.append(f"Total test: {total_test} (normal={total_normal_test}, defective={total_defect_test})")
lines.append(f"Total ground-truth masks: {total_gt}")
lines.append(f"Missing masks for defective images: {len(missing_masks)}")
lines.append(f"Corrupt files: {len(corrupt)}")
lines.append(f"Image dimensions distribution: {dict(dims_counter)}")
lines.append(f"Image formats: {sorted(formats)}")
lines.append("")
lines.append("Category-wise:")
for r in rows:
    lines.append(f"  {r['category']}: train={r['train_good']} test={r['test_total']} (normal={r['test_normal']}, defect={r['test_defective']}) masks={r['ground_truth_masks']}")
lines.append("")
lines.append("Issues:")
if issues: 
    for i in issues: lines.append("  - "+i)
else:
    lines.append("  None (mask counts match defective counts).")
if missing_masks:
    lines.append("Missing masks:")
    for m in missing_masks: lines.append("  - "+m)
if corrupt:
    lines.append("Corrupt files:")
    for c in corrupt: lines.append("  - "+c)
with open(RESULTS/"dataset_validation_report.txt","w") as f:
    f.write("\n".join(lines))

print("\n".join(lines))
print("\nImage dims:", dims_counter)
print("Formats:", formats)
print("Missing masks:", len(missing_masks))
print("Corrupt:", len(corrupt))
