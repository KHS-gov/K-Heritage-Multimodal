"""국가유산 멀티모달 AI 학습데이터 v1.0 로더 (Korean Heritage Multimodal AI Training Dataset loader)

세 가지 구조를 모두 읽는다.
  1) 제공 데이터 구조(국가유산포털·발주기관 제출본)
     {root}/1.Training|2.Validation|3.Test/라벨링데이터/{대상지}/{유형}/*.json
     {root}/1.Training|2.Validation|3.Test/원천데이터/{대상지}/{유형}/*
     {root}/1.Training|2.Validation|3.Test/라벨링데이터/{대상지}/{참조 유형}/연계참조/{유형}/*.json + 쌍 사진·영상
     {root}/4.메타데이터/manifest_labels.jsonl ...
  2) Hugging Face 구조
     {root}/labels/{유형}/{train|validation|test}.jsonl, {root}/labels/reference/{유형}.jsonl
     {root}/raw/image/{파일 번호 앞부분}/* (예: raw/image/CDG_IMG_00/CDG_IMG_000007.jpg)
     {root}/raw/{video|text}/*, {root}/raw/reference/{image|video}/*
  3) GitHub 샘플 구조
     {root}/{유형}/*.json (이미지는 같은 폴더에 원천 사진)

사용 예
    from khs_dataset import KHSDataset, decode_mask
    ds = KHSDataset('/data/국가유산_멀티모달_AI학습데이터_v1.0')
    for lab in ds.labels('image', split='train'):
        img = ds.open_image(lab)               # PIL.Image (저장된 픽셀 방향 = 라벨 좌표계)
        for obj in lab['objects']:
            m = decode_mask(obj['mask'])       # (높이, 너비) uint8 0/1

의존성 : numpy, Pillow (영상 프레임은 opencv-python 4.12 이하. 4.13.0 은 비월 주사 영상 DSG_VID_000001 의 프레임이 깨짐)
라이선스 : 공공누리 제1유형(출처표시)·AI유형(인공지능 학습용) — 국가유산청
"""
import glob
import json
import os

import numpy as np

TYPES = ('image', 'video', 'text', 'qa', 'generative', 'multimodal')
SPLITS = ('train', 'validation', 'test')
SPLIT_DIR = {'train': '1.Training', 'validation': '2.Validation', 'test': '3.Test'}
PALACE_DIR = {'경복궁': 'GBG_경복궁', '창덕궁': 'CDG_창덕궁', '창경궁': 'CGG_창경궁', '덕수궁': 'DSG_덕수궁', '종묘': 'JM_종묘'}


def image_dir(file_name):
    """Hugging Face 구조에서 사진이 든 폴더 이름 : CDG_IMG_000007.jpg -> CDG_IMG_00"""
    return os.path.splitext(file_name)[0][:-4]


RAW_KEY = {'image': 'file_name', 'video': 'file_name', 'text': 'source_doc'}


# ---------------------------------------------------------------- 마스크
def _rle_counts(s):
    """COCO 압축 RLE 문자열 -> 연속 길이 목록 (pycocotools rleFrString 과 동일 규칙)"""
    cnts, p, m = [], 0, 0
    while p < len(s):
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += cnts[m - 2]
        cnts.append(x)
        m += 1
    return cnts


def decode_mask(mask):
    """라벨 mask 객체 또는 "{높이}x{너비}:{RLE}" 문자열 -> (높이, 너비) uint8 배열"""
    data = mask['data'] if isinstance(mask, dict) else mask
    size, counts = data.split(':', 1)
    h, w = (int(v) for v in size.split('x'))
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in _rle_counts(counts):
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((w, h)).T  # COCO RLE 는 열 우선


def hms_to_sec(t):
    if isinstance(t, (int, float)):
        return float(t)
    parts = [float(x) for x in str(t).split(':')]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


# ---------------------------------------------------------------- 데이터셋
class KHSDataset:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        if os.path.isdir(os.path.join(self.root, '4.메타데이터')):
            self.layout = 'package'
        elif os.path.isdir(os.path.join(self.root, 'labels')):
            self.layout = 'hub'
        elif any(os.path.isdir(os.path.join(self.root, t)) for t in TYPES):
            self.layout = 'samples'
        else:
            raise FileNotFoundError(f'데이터 구조를 찾지 못함 : {self.root}')
        self._index = None

    def __repr__(self):
        return f'KHSDataset(root={self.root!r}, layout={self.layout!r})'

    # 라벨 ---------------------------------------------------------------
    def label_files(self, data_type, split=None, reference=False):
        """제공 데이터 구조의 라벨 파일 경로 목록(reference=True 면 구축 수량 외 연계 참조 라벨)"""
        assert self.layout == 'package'
        out = []
        for sp in ([split] if split else SPLITS):
            base = os.path.join(self.root, SPLIT_DIR[sp], '라벨링데이터', '*')
            # 연계 참조 라벨은 참조한 쪽 유형 폴더 아래 연계참조/{유형}/ 에 있음(qa·generative·multimodal)
            pat = os.path.join(base, '*', '연계참조', data_type, '*.json') if reference else os.path.join(base, data_type, '*.json')
            out += sorted(glob.glob(pat))
        return out

    def labels(self, data_type, split=None, reference=False):
        """라벨 dict 를 하나씩 돌려줌"""
        if data_type not in TYPES:
            raise ValueError(data_type)
        if self.layout == 'package':
            for p in self.label_files(data_type, split, reference):
                with open(p, encoding='utf-8') as f:
                    yield json.load(f)
        elif self.layout == 'samples':
            for p in [] if reference else sorted(glob.glob(os.path.join(self.root, data_type, '*.json'))):
                with open(p, encoding='utf-8') as f:
                    lab = json.load(f)
                if split is None or lab.get('data_split') == split:
                    yield lab
        else:
            files = [os.path.join(self.root, 'labels', 'reference', f'{data_type}.jsonl')] if reference else \
                [os.path.join(self.root, 'labels', data_type, f'{sp}.jsonl') for sp in ([split] if split else SPLITS)]
            for p in files:
                if not os.path.exists(p):
                    continue
                with open(p, encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            lab = json.loads(line)
                            if split is None or lab.get('data_split') == split or reference:
                                yield lab

    def manifest(self):
        """라벨 목록(식별자·유형·대상지·유산 ID·세트·구분·경로·용량·SHA-256)"""
        if self.layout == 'package':
            p = os.path.join(self.root, '4.메타데이터', 'manifest_labels.jsonl')
        else:
            p = os.path.join(self.root, 'metadata', 'manifest_labels.jsonl')
        with open(p, encoding='utf-8') as f:
            return [json.loads(l) for l in f if l.strip()]

    def get(self, data_id):
        """식별자로 라벨 1건(구축·연계 참조 모두)"""
        if self._index is None:
            self._index = {}
            if self.layout == 'package':
                for m in self.manifest():
                    self._index[m['data_id']] = os.path.join(self.root, m['path'])
            else:
                for t in TYPES:
                    for ref in (False, True):
                        for lab in self.labels(t, reference=ref):
                            self._index[lab['data_id']] = lab
        v = self._index.get(data_id)
        if isinstance(v, str):
            with open(v, encoding='utf-8') as f:
                return json.load(f)
        return v

    # 원천 ---------------------------------------------------------------
    def raw_path(self, label):
        """라벨이 가리키는 원천 파일 경로(이미지·영상·텍스트 원문). 없으면 None"""
        t = label['data_type']
        name = label.get(RAW_KEY.get(t, ''), '')
        if not name:
            return None
        if self.layout == 'package':
            p = os.path.join(self.root, SPLIT_DIR[label['data_split']], '원천데이터', PALACE_DIR[label['palace']], t, name)
            if not os.path.exists(p):   # 연계 참조 라벨 : 쌍 사진·영상이 연계참조 JSON 옆에 있음
                hit = glob.glob(os.path.join(self.root, SPLIT_DIR[label['data_split']], '라벨링데이터',
                                             PALACE_DIR[label['palace']], '*', '연계참조', t, name))
                p = hit[0] if hit else p
        elif self.layout == 'samples':
            p = os.path.join(self.root, t, name)
        else:
            p = os.path.join(self.root, 'raw', t, image_dir(name) if t == 'image' else '', name)
            if not os.path.exists(p):
                p = os.path.join(self.root, 'raw', 'reference', t, name)
        return p if os.path.exists(p) else None

    def open_image(self, label):
        """원천 이미지(PIL). 방향 태그가 있던 사진은 바로 세워 저장하고 EXIF Orientation 태그를 제거했으므로 라벨 좌표는 저장된 픽셀과 일치함(회전 불필요)"""
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        p = self.raw_path(label)
        if p is None:
            raise FileNotFoundError(label['data_id'])
        return Image.open(p)

    def video_frame(self, label, t_sec=None):
        """영상 장면 프레임(RGB numpy). t_sec 없으면 장면 중간 시점(대표 프레임 기준)"""
        import cv2
        sc = label['scenes'][0]
        if t_sec is None:
            t_sec = (hms_to_sec(sc['start_time']) + hms_to_sec(sc['end_time'])) / 2
        cap = cv2.VideoCapture(self.raw_path(label))
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            raise IOError(label['data_id'])
        return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
