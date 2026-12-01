import argparse, json, time, csv
import torch
from pathlib import Path
from PIL import Image
import numpy as np
from torchvision import transforms
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.ms_patchcore import MSPatchCore

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT/"dataset"

def load_imgs(folder):
    exts={".png",".jpg",".jpeg"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--category",required=True); args=parser.parse_args()
    cat=args.category
    OUT=ROOT/"results"/"ms_patchcore"/cat; OUT.mkdir(parents=True,exist_ok=True)
    model=MSPatchCore()
    tfm=transforms.Compose([transforms.Resize((256,256)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    train_dir=DATASET/cat/"train"/"good"
    train_imgs=load_imgs(train_dir)
    # 80/20 split
    n=len(train_imgs); idx=list(range(n)); np.random.seed(42); np.random.shuffle(idx)
    split=int(0.8*n)
    tr_idx=idx[:split]; val_idx=idx[split:]
    tr_imgs=[train_imgs[i] for i in tr_idx]
    # build memory bank
    feats=[]
    t0=time.time()
    for p in tr_imgs:
        img=Image.open(p).convert("RGB")
        x=tfm(img).unsqueeze(0)
        f=model.extract(x)
        feats.append(f.squeeze(0).permute(1,2,0).reshape(-1,1536))
    model.build_memory_bank(feats, coreset_ratio=0.01)
    train_time=time.time()-t0
    # test
    test_dir=DATASET/cat/"test"
    gt_dir=DATASET/cat/"ground_truth"
    test_imgs=[]
    for sub in test_dir.iterdir():
        if sub.is_dir():
            for p in sub.iterdir():
                if p.suffix.lower() in {".png",".jpg",".jpeg"}:
                    test_imgs.append((p, sub.name))
    labels=[]; scores=[]; t1=time.time()
    for p, dt in test_imgs:
        img=Image.open(p).convert("RGB")
        x=tfm(img).unsqueeze(0)
        iscore, amap = model.score(x)
        scores.append(float(iscore))
        labels.append(0 if dt=="good" else 1)
    test_time=time.time()-t1
    # metrics
    try:
        img_auroc=roc_auc_score(labels, scores)
    except Exception as e:
        img_auroc=None
    r={"category":cat,"image_AUROC":img_auroc,"train_time":train_time,"test_time":test_time,
       "n_train":len(tr_imgs),"n_test":len(test_imgs)}
    with open(OUT/"metrics.json","w") as f: json.dump(r,f,indent=2)
    print(r)
    # save memory bank
    torch.save(model.memory_bank, OUT/"memory_bank.pt")

if __name__=="__main__":
    main()
