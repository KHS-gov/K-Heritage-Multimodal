"""텍스트 : 유산명·인물·건축부재 등 14종 개체명 인식 모델 학습과 평가(F1)

python train/text_ner.py --data /path/to/dataset --epochs 3
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from khs_dataset import KHSDataset  # noqa: E402

TYPES = ['건축부재', '유산명', '시대_연도', '문양', '문헌', '궁궐명', '인물', '건축양식', '사건', '기관', '문화재_지정', '의례', '장소', '직위']
TAGS = ['O'] + [f'{p}-{t}' for t in TYPES for p in 'BI']


def features(tok, labs):
    """본문을 512토큰씩 나누고 개체 위치(start·end)를 토큰 태그(B·I·O)로 바꿈"""
    out = []
    for lab in labs:
        enc = tok(lab['content'], truncation=True, max_length=512, stride=0, return_overflowing_tokens=True, return_offsets_mapping=True)
        for ids, off in zip(enc['input_ids'], enc['offset_mapping']):
            y = [-100 if s == e else 0 for s, e in off]
            for ent in lab['entities']:
                inside = [i for i, (s, e) in enumerate(off) if s < e and s >= ent['start'] and e <= ent['end']]
                for j, i in enumerate(inside):
                    y[i] = TAGS.index(('B-' if j == 0 else 'I-') + ent['type'])
            out.append((ids, y))
    return out


def collate(pad):
    def f(batch):
        n = max(len(x) for x, _ in batch)
        ids = torch.tensor([x + [pad] * (n - len(x)) for x, _ in batch])
        y = torch.tensor([t + [-100] * (n - len(t)) for _, t in batch])
        return ids, (torch.arange(n)[None] < torch.tensor([[len(x)] for x, _ in batch])).long(), y
    return f


def spans(tags):
    out, cur = set(), None
    for i, t in enumerate(list(tags) + [0]):
        name = TAGS[t] if t >= 0 else 'O'
        if cur and name != 'I-' + cur[1]:
            out.add((cur[0], i, cur[1])); cur = None
        if name.startswith('B-'):
            cur = (i, name[2:])
    return out


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    tp = fp = fn = 0
    for ids, att, y in loader:
        p = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu()
        for a, b in zip(p.masked_fill(y == -100, 0).tolist(), y.masked_fill(y == -100, 0).tolist()):
            a, b = spans(a), spans(b)
            tp += len(a & b); fp += len(a - b); fn += len(b - a)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return f'precision {pr:.3f} recall {rc:.3f} F1 {2 * pr * rc / max(pr + rc, 1e-9):.3f}'


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--model', default='klue/bert-base')
    a.add_argument('--epochs', type=int, default=3)
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--out', default='text_ner')
    a = a.parse_args()
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = KHSDataset(a.data)
    tok = AutoTokenizer.from_pretrained(a.model)
    co = collate(tok.pad_token_id)
    tr = DataLoader(features(tok, ds.labels('text', 'train')), a.batch, shuffle=True, collate_fn=co)
    te = DataLoader(features(tok, ds.labels('text', 'test')), a.batch, collate_fn=co)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(TAGS), id2label=dict(enumerate(TAGS)), label2id={t: i for i, t in enumerate(TAGS)}).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 5e-5)
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=a.epochs * len(tr))
    for ep in range(a.epochs):
        model.train()
        tot = 0
        for ids, att, y in tr:
            with torch.autocast(dev, torch.bfloat16):
                loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=y.to(dev)).loss
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            tot += loss.item()
        print(f'epoch {ep + 1} loss {tot / len(tr):.3f}', flush=True)
    print('test', evaluate(model, te, dev))
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
