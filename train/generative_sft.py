"""생성형 : 근거 문단을 읽고 해설문·SNS 홍보문·전시패널 문구 등을 쓰는 언어모델 학습과 평가(시험 손실)

python train/generative_sft.py --data /path/to/dataset --epochs 2
"""
import argparse
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from khs_dataset import KHSDataset  # noqa: E402


def chat(lab, texts):
    src = '\n'.join(texts[i] for i in lab['source_text_id'] if i in texts)
    return [{'role': 'user', 'content': f"다음 자료에 있는 사실만 사용하세요.\n\n[자료]\n{src[:800]}\n\n[요청]\n{lab['prompt']}"}]


def sample(tok, lab, texts, dev):
    """요청 부분은 손실에서 빼고 응답 부분만 학습"""
    p = tok.apply_chat_template(chat(lab, texts), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a, b = tok(p)['input_ids'], tok(lab['response'] + tok.eos_token)['input_ids']
    ids = torch.tensor([(a + b)[:1024]], device=dev)
    y = ids.clone()
    y[:, :len(a)] = -100
    return ids, y


@torch.no_grad()
def test_loss(model, data):
    model.eval()
    return sum(model(input_ids=x, labels=y).loss.item() for x, y in data) / len(data)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--data', required=True)
    a.add_argument('--model', default='Qwen/Qwen3-0.6B')
    a.add_argument('--epochs', type=int, default=2)
    a.add_argument('--accum', type=int, default=8)
    a.add_argument('--lr', type=float, default=2e-5)
    a.add_argument('--out', default='generative_sft')
    a = a.parse_args()
    random.seed(0)
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ds = KHSDataset(a.data)
    texts = {t['data_id']: t['content'] for ref in (False, True) for t in ds.labels('text', reference=ref)}
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(dev)
    pick = lambda sp: [x for x in ds.labels('generative', sp) if x['sub_type'] == 'text_based']
    te_lab = pick('test')
    tr, te = [sample(tok, x, texts, dev) for x in pick('train')], [sample(tok, x, texts, dev) for x in te_lab]
    print(f'train {len(tr)}, test {len(te)}\nbefore test loss {test_loss(model, te):.3f}', flush=True)
    model.gradient_checkpointing_enable()  # GPU 메모리 절약
    opt = torch.optim.AdamW(model.parameters(), a.lr)
    for ep in range(a.epochs):
        model.train()
        random.shuffle(tr)
        tot = 0
        for i, (x, y) in enumerate(tr, 1):
            loss = model(input_ids=x, labels=y).loss
            (loss / a.accum).backward()
            tot += loss.item()
            if i % a.accum == 0 or i == len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
        print(f'epoch {ep + 1} loss {tot / len(tr):.3f}', flush=True)
    print(f'after  test loss {test_loss(model, te):.3f}')
    lab = te_lab[0]
    p = tok.apply_chat_template(chat(lab, texts), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(p, return_tensors='pt').to(dev)
    g = model.generate(**x, max_new_tokens=200, do_sample=False)
    print('[요청]', lab['prompt'], '\n[생성]', tok.decode(g[0, x['input_ids'].shape[1]:], skip_special_tokens=True), '\n[정답]', lab['response'])
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
