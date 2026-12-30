# K-Heritage-Multimodal

국가유산 멀티모달 AI 학습데이터 v1.0의 로딩 코드와 예제입니다.

[Hugging Face](https://huggingface.co/datasets/KHS-gov/K-Heritage-Multimodal) | [Kaggle](https://www.kaggle.com/datasets/khsgov/k-heritage-multimodal) | [GitHub](https://github.com/KHS-gov/K-Heritage-Multimodal) | [English](#english)

서울 4대궁(경복궁, 창덕궁, 창경궁, 덕수궁)과 종묘의 이미지, 영상, 텍스트, 질의응답, 생성형, 멀티모달 51,218건을 다룹니다.

## 수록 내용

| 경로 | 내용 |
|---|---|
| `khs_dataset.py` | 라벨 읽기, 사진 열기, 마스크 변환, 근거 문단 찾기 |
| `notebooks/` | 유형별 예제 노트북 6개, 실행 결과 포함 |
| `train/` | 학습과 평가 스크립트 5개 |
| `samples/` | 유형별 샘플 라벨 3건, 이미지는 사진 포함 |
| `schema/` | 유형별 라벨 JSON Schema |
| `field_definitions/` | 유형별 필드 정의서 |

## 데이터 내려받기

| 사이트 | 내용 | 용량 |
|---|---|---:|
| [Hugging Face](https://huggingface.co/datasets/KHS-gov/K-Heritage-Multimodal) | 전체 데이터, 필요한 폴더만 내려받기 가능 | 826GB |
| [Kaggle](https://www.kaggle.com/datasets/khsgov/k-heritage-multimodal) | 전체 데이터를 6개로 나누어 제공 | 828GB |
| [GitHub](https://github.com/KHS-gov/K-Heritage-Multimodal) (현재 페이지) | 로딩 코드, 예제 노트북, 학습 스크립트, 샘플 | 7MB |

Hugging Face에서 받기

```python
from huggingface_hub import snapshot_download

# 전체를 받으려면 allow_patterns 줄을 삭제
snapshot_download("KHS-gov/K-Heritage-Multimodal", repo_type="dataset", local_dir="./data",
                  allow_patterns=["labels/*", "metadata/*"])
```

Kaggle에서 받기

```python
import kagglehub

path = kagglehub.dataset_download("khsgov/k-heritage-multimodal")
```

## 시작하기

```bash
git clone https://github.com/KHS-gov/K-Heritage-Multimodal.git
cd K-Heritage-Multimodal
pip install -r requirements.txt
```

수록된 샘플로 바로 실행

```python
from khs_dataset import KHSDataset, decode_mask

ds = KHSDataset("samples")
label = next(ds.labels("image"))
image = ds.open_image(label)
mask = decode_mask(label["objects"][0]["mask"])
```

전체 데이터를 내려받은 뒤 질의응답의 근거 문단 찾기

```python
ds = KHSDataset("/path/to/dataset")
for label in ds.labels("qa", split="test"):
    passage = ds.get(label["evidence"][0]["doc_id"])
```

내려받지 않고 조회하기

```python
import requests

r = requests.get("https://datasets-server.huggingface.co/rows", params=dict(
    dataset="KHS-gov/K-Heritage-Multimodal", config="qa", split="test", offset=0, length=10))
for x in r.json()["rows"]:
    print(x["row"]["question"], x["row"]["answer"])
```

## 예제 노트북

| 노트북 | 내용 |
|---|---|
| [01_image](notebooks/01_image.ipynb) | 객체와 마스크 살펴보기, 비슷한 사진 찾기 |
| [02_video](notebooks/02_video.ipynb) | 장면 구간과 대표 프레임 |
| [03_text](notebooks/03_text.ipynb) | 개체, 관계, 문서 검색 |
| [04_qa](notebooks/04_qa.ipynb) | 근거 기반 질의응답 |
| [05_generative](notebooks/05_generative.ipynb) | 콘텐츠 문안 학습 자료 만들기 |
| [06_multimodal](notebooks/06_multimodal.ipynb) | 사진과 글 연결 |

경로 설정: `export KHS_DATA=/path/to/dataset`

## 학습 스크립트

| 스크립트 | 하는 일 | 평가 |
|---|---|---|
| [image_segmentation.py](train/image_segmentation.py) | 건축 요소와 문양 10종 분할 | IoU, mIoU |
| [image_text_search.py](train/image_text_search.py) | 글로 장면과 사진 찾기 | Recall@1, 5, 10 |
| [text_ner.py](train/text_ner.py) | 유산명, 인물, 건축부재 등 개체명 인식 14종 | 정밀도, 재현율, F1 |
| [qa_retriever.py](train/qa_retriever.py) | 질문으로 근거 문단 찾기 | Recall@1, 5, 10 |
| [generative_sft.py](train/generative_sft.py) | 근거 문단으로 해설문과 홍보문 쓰기 | 시험 손실, 생성 예시 |

```bash
python train/qa_retriever.py --data /path/to/dataset --epochs 1
```

GPU 메모리 약 10GB에서 실행 가능

## 라이선스

- 코드: MIT, [LICENSE](LICENSE)
- 데이터(샘플, 스키마, 필드 정의서): 공공누리 제1유형, AI유형, [DATA_LICENSE.md](DATA_LICENSE.md)
- 출처 표시: 본 저작물은 '국가유산청'에서 '2026년' 작성하여 공공누리 제1유형으로 개방한 '국가유산 멀티모달 AI 학습데이터'를 이용하였으며, 해당 저작물은 '국가유산포털'에서 무료로 내려받을 수 있습니다.

## English

Loading code and examples for the Korean Heritage Multimodal AI Training Dataset v1.0.

The dataset has 51,218 records in six types (image, video, text, QA, generative, and multimodal) on the four royal palaces of Seoul (Gyeongbokgung, Changdeokgung, Changgyeonggung, Deoksugung) and Jongmyo Shrine.

### Contents

| Path | Content |
|---|---|
| `khs_dataset.py` | Read labels, open images, decode masks, look up evidence passages |
| `notebooks/` | Six example notebooks, one per type, with outputs |
| `train/` | Five training and evaluation scripts |
| `samples/` | Three sample labels per type, with the image files for the image type |
| `schema/` | JSON Schema of the labels for each type |
| `field_definitions/` | Field definitions for each type |

### Download the data

| Site | Content | Size |
|---|---|---:|
| [Hugging Face](https://huggingface.co/datasets/KHS-gov/K-Heritage-Multimodal) | Full dataset, with the option to download only the folders you need | 826GB |
| [Kaggle](https://www.kaggle.com/datasets/khsgov/k-heritage-multimodal) | Full dataset in six parts | 828GB |
| [GitHub](https://github.com/KHS-gov/K-Heritage-Multimodal) (this page) | Loading code, example notebooks, training scripts, samples | 7MB |

From Hugging Face

```python
from huggingface_hub import snapshot_download

# Remove the allow_patterns line to download everything
snapshot_download("KHS-gov/K-Heritage-Multimodal", repo_type="dataset", local_dir="./data",
                  allow_patterns=["labels/*", "metadata/*"])
```

From Kaggle

```python
import kagglehub

path = kagglehub.dataset_download("khsgov/k-heritage-multimodal")
```

### Getting started

```bash
git clone https://github.com/KHS-gov/K-Heritage-Multimodal.git
cd K-Heritage-Multimodal
pip install -r requirements.txt
```

Run with the included samples

```python
from khs_dataset import KHSDataset, decode_mask

ds = KHSDataset("samples")
label = next(ds.labels("image"))
image = ds.open_image(label)
mask = decode_mask(label["objects"][0]["mask"])
```

Look up the evidence passage of a QA item after downloading the full dataset

```python
ds = KHSDataset("/path/to/dataset")
for label in ds.labels("qa", split="test"):
    passage = ds.get(label["evidence"][0]["doc_id"])
```

Query without downloading

```python
import requests

r = requests.get("https://datasets-server.huggingface.co/rows", params=dict(
    dataset="KHS-gov/K-Heritage-Multimodal", config="qa", split="test", offset=0, length=10))
for x in r.json()["rows"]:
    print(x["row"]["question"], x["row"]["answer"])
```

### Example notebooks

| Notebook | Content |
|---|---|
| [01_image](notebooks/01_image.ipynb) | Explore objects and masks, find similar images |
| [02_video](notebooks/02_video.ipynb) | Scene segments and key frames |
| [03_text](notebooks/03_text.ipynb) | Entities, relations, document search |
| [04_qa](notebooks/04_qa.ipynb) | Evidence-based question answering |
| [05_generative](notebooks/05_generative.ipynb) | Build training data for content texts |
| [06_multimodal](notebooks/06_multimodal.ipynb) | Link images and texts |

Set the data path: `export KHS_DATA=/path/to/dataset`

### Training scripts

| Script | Task | Metric |
|---|---|---|
| [image_segmentation.py](train/image_segmentation.py) | Segment 10 classes of architectural elements and patterns | IoU, mIoU |
| [image_text_search.py](train/image_text_search.py) | Find scenes and images by text | Recall@1, 5, 10 |
| [text_ner.py](train/text_ner.py) | Recognize 14 entity types such as heritage names, people, and building parts | Precision, recall, F1 |
| [qa_retriever.py](train/qa_retriever.py) | Find evidence passages by question | Recall@1, 5, 10 |
| [generative_sft.py](train/generative_sft.py) | Write guide and promotional texts from evidence passages | Test loss, generated examples |

```bash
python train/qa_retriever.py --data /path/to/dataset --epochs 1
```

Runs on a GPU with about 10 GB of memory.

### License

- Code: MIT, [LICENSE](LICENSE)
- Data (samples, schemas, field definitions): KOGL Type 1 and AI Type, [DATA_LICENSE.md](DATA_LICENSE.md)
- Attribution: This work uses the 'Korean Heritage Multimodal AI Training Dataset', created in 2026 and released by the Korea Heritage Service under KOGL Type 1, and can be downloaded free of charge from the Korea Heritage Portal.

---

※ 데이터는 후속조치 기간 내에 변경될 수 있습니다.
