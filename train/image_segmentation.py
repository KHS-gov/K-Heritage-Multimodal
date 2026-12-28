"""이미지 : 건축 요소·장식 10개 클래스 분할 모델 학습과 평가(mIoU)

python train/image_segmentation.py --data /path/to/dataset --n-train 800 --epochs 4
전체 학습은 --n-train 0 (TIF 포함은 --tif)
"""
import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from khs_dataset import KHSDataset, decode_mask  # noqa: E402

# 큰 대상부터 칠해 작은 대상이 위에 남게 함. 0 은 배경
CLASSES = ['전각', '궁문', '정원', '석조물', '도면', '의례', '그림', '현판', '문양', '한자']
MEAN, STD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


class Seg(Dataset):
    def __init__(self, ds, split, n, size, tif):
        self.ds, self.size = ds, size
        self.labs = [x for x in ds.labels('image', split) if x['objects'] and (tif or x['file_format'] == 'jpg')]
        random.Random(0).shuffle(self.labs)
        self.labs = self.labs[:n or None]

    def __len__(self):
        return len(self.labs)

    def __getitem__(self, i):
        lab, s = self.labs[i], self.size
        img = self.ds.open_image(lab)
        img.draft('RGB', (s, s))  # JPG 는 작게 읽어 속도를 높임
        x = torch.from_numpy(np.array(img.convert('RGB').resize((s, s)))).permute(2, 0, 1) / 255
        y = np.zeros((s, s), np.int64)
        for o in sorted(lab['objects'], key=lambda o: CLASSES.index(o['class'])):
            m = Image.fromarray(decode_mask(o['mask'])).resize((s, s), Image.NEAREST)
            y[np.array(m) > 0] = CLASSES.index(o['class']) + 1
        return (x - MEAN) / STD, torch.from_numpy(y)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    k = len(CLASSES) + 1
    cm = torch.zeros(k, k, device=dev)
    for x, y in loader:
        p = model(x.to(dev))['out'].argmax(1)
        cm += torch.bincount(y.to(dev).flatten() * k + p.flatten(), minlength=k * k).view(k, k)
    iou = cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp(min=1)
    seen = cm.sum(1) > 0
    return {c: round(iou[i + 1].item(), 3) for i, c in enumerate(CLASSES) if seen[i + 1]}


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--n-train', type=int, default=800)
    a.add_argument('--n-test', type=int, default=200)
    a.add_argument('--epochs', type=int, default=4)
    a.add_argument('--batch', type=int, default=8)
    a.add_argument('--size', type=int, default=512)
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--tif', action='store_true')
    a.add_argument('--out', default='image_segmentation.pt')
    a = a.parse_args()
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = KHSDataset(a.data)
    tr = DataLoader(Seg(ds, 'train', a.n_train, a.size, a.tif), a.batch, shuffle=True, drop_last=True, num_workers=a.workers)
    te = DataLoader(Seg(ds, 'test', a.n_test, a.size, a.tif), a.batch, num_workers=a.workers)
    model = deeplabv3_resnet50(weights_backbone=ResNet50_Weights.IMAGENET1K_V1, num_classes=len(CLASSES) + 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=a.epochs * len(tr))
    for ep in range(a.epochs):
        model.train()
        tot = 0
        for x, y in tr:
            with torch.autocast(dev, torch.bfloat16):
                loss = F.cross_entropy(model(x.to(dev))['out'].float(), y.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tot += loss.item()
        print(f'epoch {ep + 1} loss {tot / len(tr):.3f}', flush=True)
    iou = evaluate(model, te, dev)
    print('class IoU', iou)
    print(f'mIoU {np.mean(list(iou.values())):.3f} (train {len(tr.dataset)}, test {len(te.dataset)})')
    torch.save(model.state_dict(), a.out)
