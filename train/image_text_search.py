"""영상·멀티모달 : 사진(장면)과 글을 짝지어 서로 찾게 하는 학습과 평가(Recall@k)

python train/image_text_search.py --data /path/to/dataset --type video       # 장면 대표 프레임 - 장면 설명
python train/image_text_search.py --data /path/to/dataset --type multimodal  # 사진 - 사진 설명
"""
import argparse
import os
import random
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from khs_dataset import KHSDataset  # noqa: E402


def pairs(ds, kind, split):
    out = []
    for lab in ds.labels(kind, split):
        if kind == 'video':
            out.append((Image.fromarray(ds.video_frame(lab)), lab['scenes'][0]['caption']))
        elif lab['modalities']['image']:
            m = lab['modalities']['image']
            img = ds.open_image({**lab, 'data_type': 'image', 'file_name': m['file_name']})
            img.draft('RGB', (512, 512))
            out.append((img.convert('RGB').resize((256, 256)), m['description']))
    return out


def encode(model, proc, batch, dev):
    x = proc(images=[b[0] for b in batch], text=[b[1] for b in batch], return_tensors='pt',
             padding='max_length', truncation=True, max_length=64).to(dev)
    o = model(**x)
    return F.normalize(o.image_embeds, dim=-1), F.normalize(o.text_embeds, dim=-1)


@torch.no_grad()
def recall(model, proc, data, dev):
    """글로 사진 찾기 : 정답 사진이 상위 k 안에 든 비율"""
    model.eval()
    e = [encode(model, proc, data[i:i + 16], dev) for i in range(0, len(data), 16)]
    img, txt = (torch.cat(v).float() for v in zip(*e))
    s = txt @ img.T
    rank = (s > s.diag()[:, None]).sum(1)
    return {f'R@{k}': round((rank < k).float().mean().item(), 3) for k in (1, 5, 10)}


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--type', choices=['video', 'multimodal'], default='multimodal')
    a.add_argument('--model', default='google/siglip2-base-patch16-224')
    a.add_argument('--epochs', type=int, default=5)
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--lr', type=float, default=1e-5)
    a.add_argument('--out', default='image_text_search')
    a = a.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = KHSDataset(a.data)
    tr, te = pairs(ds, a.type, 'train'), pairs(ds, a.type, 'test')
    proc, model = AutoProcessor.from_pretrained(a.model), AutoModel.from_pretrained(a.model).to(dev)
    print(f'train {len(tr)}, test {len(te)}\nbefore', recall(model, proc, te, dev), flush=True)
    opt = torch.optim.AdamW(model.parameters(), a.lr)
    for ep in range(a.epochs):
        model.train()
        random.shuffle(tr)
        tot, n = 0, 0
        for i in range(0, len(tr) - a.batch + 1, a.batch):
            with torch.autocast(dev, torch.bfloat16):
                img, txt = encode(model, proc, tr[i:i + a.batch], dev)
            s = img.float() @ txt.float().T * model.logit_scale.exp()
            y = torch.arange(len(s), device=dev)
            loss = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2
            opt.zero_grad(); loss.backward(); opt.step()
            tot, n = tot + loss.item(), n + 1
        print(f'epoch {ep + 1} loss {tot / n:.3f}', flush=True)
    print('after ', recall(model, proc, te, dev))
    model.save_pretrained(a.out); proc.save_pretrained(a.out)
