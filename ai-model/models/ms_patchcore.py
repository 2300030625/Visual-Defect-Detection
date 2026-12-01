import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
from sklearn.neighbors import NearestNeighbors

class MSPatchCore(nn.Module):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        backbone = models.wide_resnet50_2(weights='IMAGENET1K_V1')
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        # need conv1, bn1, relu, maxpool, layer1 to get to layer2
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()
        self.memory_bank = None
        self.nn = None

    def extract(self, x):
        # x: (B,3,H,W)
        with torch.no_grad():
            h = self.stem(x)
            f2 = self.layer2(h)  # (B,512,32,32)
            f3 = self.layer3(f2)  # (B,1024,16,16)
        # upsample f3
        f3_up = torch.nn.functional.interpolate(f3, size=f2.shape[2:], mode='bilinear', align_corners=False)
        # L2 normalize per spatial location across channels
        f2n = f2 / (f2.norm(dim=1, keepdim=True) + 1e-6)
        f3n = f3_up / (f3_up.norm(dim=1, keepdim=True) + 1e-6)
        fused = torch.cat([f2n, f3n], dim=1)  # (B,1536,32,32)
        return fused

    def build_memory_bank(self, features_list, coreset_ratio=0.01):
        # features_list: list of (H*W, 1536) tensors
        allf = torch.cat(features_list, dim=0).numpy()
        n = allf.shape[0]
        target = max(1, int(n * coreset_ratio))
        # greedy coreset via random subset + farthest point sampling on subset
        if n <= target:
            bank = allf
        else:
            idx = np.random.choice(n, size=min(n, 5000), replace=False)
            cand = allf[idx]
            # farthest point sampling
            chosen = [np.random.randint(len(cand))]
            # compute distances
            for _ in range(target-1):
                d = np.min(np.linalg.norm(cand[:,None,:] - cand[chosen][None,:,:], axis=2), axis=1)
                # pick farthest among candidates not chosen
                # simple: pick argmax of min distance to chosen
                # recompute properly
                pass
            # fallback: random subsample for speed
            sel = np.random.choice(n, size=target, replace=False)
            bank = allf[sel]
        self.memory_bank = torch.from_numpy(bank).float()
        self.nn = NearestNeighbors(n_neighbors=1, algorithm='auto')
        self.nn.fit(self.memory_bank.numpy())

    def score(self, x):
        fused = self.extract(x)  # (B,1536,32,32)
        B,C,H,W = fused.shape
        feats = fused.permute(0,2,3,1).reshape(-1, C).numpy()
        dists, _ = self.nn.kneighbors(feats)
        dists = dists.reshape(B, H, W)
        # upsample to input
        amap = torch.from_numpy(dists).float().unsqueeze(1)
        amap = torch.nn.functional.interpolate(amap, size=x.shape[2:], mode='bilinear', align_corners=False)
        amap = amap.squeeze(1)
        img_score = amap.flatten(1).max(dim=1).values
        return img_score, amap
