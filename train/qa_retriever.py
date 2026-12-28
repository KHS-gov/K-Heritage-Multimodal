"""질의응답 : 질문으로 근거 문단을 찾는 검색 모델 학습과 평가(Recall@k)

python train/qa_retriever.py --data /path/to/dataset --epochs 1
"""
import argparse
import os
import random
import sys

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from khs_dataset import KHSDataset  # noqa: E402


def recall(model, qa, texts):
    """시험 질문마다 전체 문단을 검색해 정답 근거가 상위 k 안에 든 비율"""
    ids = list(texts)
    d = model.encode([texts[i] for i in ids], batch_size=32, convert_to_tensor=True, normalize_embeddings=True)
    q = model.encode([x['question'] for x in qa], batch_size=32, convert_to_tensor=True, normalize_embeddings=True)
    top = (q @ d.T).topk(10).indices.tolist()
    hit = lambda k: sum(any(ids[j] in x['evidence_text_id'] for j in t[:k]) for x, t in zip(qa, top)) / len(qa)
    return {f'R@{k}': round(hit(k), 3) for k in (1, 5, 10)}


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--model', default='nlpai-lab/KURE-v1')
    a.add_argument('--epochs', type=int, default=1)
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--lr', type=float, default=1e-5)
    a.add_argument('--max-len', type=int, default=512)
    a.add_argument('--train-layers', type=int, default=6, help='뒤에서부터 학습할 층 수(0 이면 전체, GPU 메모리가 더 필요)')
    a.add_argument('--out', default='qa_retriever')
    a = a.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = KHSDataset(a.data)
    texts = {t['data_id']: t['content'] for ref in (False, True) for t in ds.labels('text', reference=ref)}
    tr = [(x['question'], texts[x['evidence_text_id'][0]]) for x in ds.labels('qa', 'train') if x['evidence_text_id'][0] in texts]
    te = list(ds.labels('qa', 'test'))
    model = SentenceTransformer(a.model, device=dev)
    model.max_seq_length = a.max_len
    print(f'train {len(tr)}, test {len(te)}, passages {len(texts)}\nbefore', recall(model, te, texts), flush=True)

    if a.train_layers:
        enc = model[0].auto_model
        enc.requires_grad_(False)
        enc.encoder.layer[-a.train_layers:].requires_grad_(True)

    def emb(s):
        x = {k: v.to(dev) for k, v in model.tokenize(s).items() if torch.is_tensor(v)}
        return F.normalize(model(x)['sentence_embedding'].float(), dim=-1)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], a.lr)
    for ep in range(a.epochs):
        model.train()
        random.shuffle(tr)
        tot, n = 0, 0
        for i in range(0, len(tr) - a.batch + 1, a.batch):
            q, d = zip(*tr[i:i + a.batch])
            with torch.autocast(dev, torch.bfloat16):
                eq, ed = emb(list(q)), emb(list(d))
            s = eq @ ed.T * 20
            # 묶음 안에서 근거 문단이 겹치면 오답으로 세지 않음
            same = torch.tensor([[x == y for y in d] for x in d], device=dev) & ~torch.eye(len(d), dtype=torch.bool, device=dev)
            loss = F.cross_entropy(s.masked_fill(same, -1e4), torch.arange(len(d), device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot, n = tot + loss.item(), n + 1
        print(f'epoch {ep + 1} loss {tot / n:.3f}', flush=True)
    model.eval()
    print('after ', recall(model, te, texts))
    model.save(a.out)
