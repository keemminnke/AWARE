# Adaptive Retrieval System

CLIP Attention 기반 동적 검색 전략 결정 시스템

##  개요

이 시스템은 CLIP의 attention 메커니즘을 활용하여 쿼리의 복잡도를 자동으로 분석하고, 최적의 검색 전략(Global vs Focused)을 결정합니다.

### 주요 특징

- **두 가지 검색 모드**:
  - **Standard Mode**: 일반 Global Search만 수행
  - **Adaptive Mode**: Attention entropy/concentration 기반 전략 자동 선택
- **쿼리 재구성**: 중요 토큰 추출 및 쿼리 최적화 (Adaptive Mode)
- **데이터셋 구분**: MSCOCO/Flickr 데이터셋별 검색 지원
- **FAISS 기반**: 150,071개 이미지에서 빠른 검색
- **실시간 성능 평가**: 각 쿼리마다 Recall, NDCG, Hit Rate, MRR 자동 계산 및 출력

### 시스템 구조

```
쿼리 입력 → CLIP Attention 분석 → 전략 결정 → 쿼리 재구성 (선택) → FAISS 검색 → 결과 반환
```

## 빠른 시작

### 1. 일반 Global Search (Standard Mode, 10개)

```bash
python3 main.py --dataset mscoco --max_queries 10
```

### 2. 전체 데이터셋 테스트 (진행 바 모드)

```bash
# MSCOCO 전체 (118,287개) - 약 5-10시간
python3 main.py --dataset mscoco --max_queries -1

# Flickr 전체 (31,784개) - 약 1-3시간
python3 main.py --dataset flickr --max_queries -1

# 진행 바 출력 예시:
# Processing queries: |████████░░| 10000/31784 [0:25:30<0:54:20] 
#                     R@1: 12.3 R@10: 45.2 R@30: 67.8 MRR: 0.234
```

**Note**: `--max_queries -1`을 사용하면 자동으로 진행 바 모드로 전환되어 상세 출력 없이 진행 상황만 표시됩니다.

### 3. Adaptive Retrieval (임계값 기반 전략 자동 선택)

```bash
# Adaptive mode 활성화 (10개)
python3 main.py --use_adaptive --dataset mscoco --max_queries 10

# Adaptive mode + 전체
python3 main.py --use_adaptive --dataset flickr --max_queries -1
```

### 4. GPU 배치 모드 (속도 향상)

```bash
# 배치 크기 64로 빠르게 처리
python3 main.py --dataset mscoco --max_queries -1 --batch_size 64

# Adaptive + 배치 모드 (최고 성능)
python3 main.py --use_adaptive --dataset flickr --max_queries -1 --batch_size 128
```

**💡 배치 처리 장점:**
- **GPU 효율성**: 여러 쿼리의 임베딩을 동시에 생성
- **속도 향상**: 단일 처리 대비 2-3배 빠름
- **배치 크기**: 메모리가 충분하면 64-128 권장 (default: 1000)
- **단일 모드**: `--batch_size 1`로 비활성화 가능

### 5. GPU 메모리 제어

```bash
# GPU 메모리 50%만 사용
python3 main.py --dataset mscoco --max_queries -1 --gpu_memory_fraction 0.5

# FP16 (Mixed Precision) - 메모리 50% 절감
python3 main.py --dataset flickr --max_queries -1 --use_fp16

# 메모리 절약 + 배치 (최적화)
python3 main.py --use_adaptive --dataset mscoco --max_queries -1 \
  --use_fp16 --gpu_memory_fraction 0.7 --batch_size 128
```

**🎯 GPU 메모리 최적화:**
- `--gpu_memory_fraction 0.5`: GPU 메모리 50%로 제한
- `--use_fp16`: FP16 모드 - 메모리 50% 절감, 약간의 정확도 손실
- **멀티 GPU 환경**: 여러 프로세스 동시 실행 가능
- **OOM 오류 시**: `--gpu_memory_fraction 0.5 --use_fp16` 권장

### 6. 특정 쿼리 인덱스 테스트

```bash
python3 main.py --query_indices 0,100,1000,5000
```

### 5. 상세 출력 & Top-10 결과

```bash
python3 main.py --use_adaptive --top_k 10 --verbose
```

## 📖 사용 방법

### 기본 사용

```bash
python3 main.py 
```

### 주요 옵션

#### 검색 모드 선택
```bash
--use_adaptive           # Adaptive Retrieval 사용 (없으면 Standard Mode)
```

#### 테스트 설정
```bash
--dataset mscoco|flickr  # 데이터셋 선택 (미지정시 전체)
--query_indices 0,10,100 # 특정 쿼리 인덱스 지정
--max_queries N          # 최대 테스트 개수 (default: 100, -1이면 전체)
--top_k N                # 검색할 이미지 개수 (default: 5)
--verbose                # 상세 출력
```

#### Adaptive Retrieval 파라미터 (--use_adaptive 사용 시에만 적용)
```bash
--entropy_threshold 2.0           # Entropy 임계값 (낮을수록 Focused 어려움)
--concentration_threshold 0.5     # Concentration 임계값 (높을수록 Focused 어려움)
--top_k_tokens 5                  # 쿼리 재구성 시 토큰 수
--min_token_weight 0.05           # 최소 토큰 가중치
```

#### 데이터 경로
```bash
--data_path data          # 데이터 디렉토리 (default: data)
```

### 예제

#### 예제 1: Standard Mode - 일반 Global Search (10개)
```bash
python3 main.py --dataset mscoco --max_queries 10
```

#### 예제 2: MSCOCO 전체 데이터셋 테스트
```bash
python3 main.py --dataset mscoco --max_queries -1
```

#### 예제 3: Flickr 전체 데이터셋 Adaptive 모드
```bash
python3 main.py --use_adaptive --dataset flickr --max_queries -1
```

#### 예제 4: Adaptive Mode - 임계값 기반 전략 선택 (10개)
```bash
python3 main.py --use_adaptive --dataset mscoco --max_queries 10
```

#### 예제 5: 특정 쿼리 집중 분석 (Adaptive)
```bash
python3 main.py --use_adaptive --query_indices 0,100,1000 --top_k 10 --verbose
```

#### 예제 6: Adaptive + 더 관대한 기준 (더 많은 쿼리가 Focused로)
```bash
python3 main.py --use_adaptive --dataset mscoco --entropy_threshold 3.0 --concentration_threshold 0.3
```

## 데이터 구조

### 입력 데이터 (`data/anno.json`)

```json
{
  "img_id": 0,
  "img_path": "data/mscoco/val2017/000000397133.jpg",
  "captions": [
    "A man is in a kitchen making pizzas.",
    "Man in apron standing on front of oven...",
    ...
  ],
  "dataset": "mscoco"
}
```

### 쿼리 자동 생성

- 각 이미지의 **첫 번째 caption**이 자동으로 쿼리로 사용됨
- 총 155,071개 이미지 → 155,071개 쿼리

### 데이터셋 정보

- **MSCOCO**: 123,287개 (79.5%)
- **Flickr**: 31,784개 (20.5%)

## 동작 원리

### 1. CLIP Attention 분석

쿼리의 토큰별 중요도를 CLIP attention으로 계산:

```
"red car" → attention weights → [red: 0.5, car: 0.5]
```

### 2. 복잡도 지표 계산

- **Attention Entropy**: 낮을수록 집중된 쿼리
- **Top3 Concentration**: 높을수록 집중된 쿼리
- **Max Attention**: 가장 중요한 토큰의 가중치
- **Content Token Ratio**: 콘텐츠 토큰 비율

### 3. 전략 결정

```python
if entropy < 2.0 and concentration > 0.5:
    strategy = "focused"  # 집중 검색 + 쿼리 재구성
else:
    strategy = "global"   # 전역 검색
```

### 4. 검색 수행

- **Global**: 전체 155,071개 이미지에서 검색
- **Focused**: 재구성된 쿼리로 검색 (현재는 global과 동일하게 동작)

## 프로젝트 구조

```
MDRAG/
├── main.py                    # 메인 실행 파일 ⭐
├── README.md                  # 이 파일
├── HOW_TO_USE.md             # 상세 사용 가이드
│
├── data/
│   ├── anno.json             # 이미지-caption 데이터
│   ├── clip_global_image_embeddings.npy  # CLIP 임베딩
│   ├── clip_global_image_paths.json      # 이미지 경로
│   └── clip_faiss_index.bin              # FAISS 인덱스
│
└── src/
    ├── adaptive_retrieval_strategy.py  # Attention 분석 & 전략 결정
    ├── adaptive_retrieval.py # Adaptive 검색 시스템
    ├── retrieval.py          # 기본 검색 시스템
    └── dataset.py            # 데이터셋 로더
```

## Python API 사용

직접 코드에서 사용하려면:

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# 시스템 초기화
system = AdaptiveRetrievalSystem(data_path="data")
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 검색 (데이터셋의 첫 번째 쿼리)
queries = system.queries
question = queries[0]['question']

paths, scores, info = system.adaptive_search(
    'CLIP', 
    question, 
    0, 
    k=5
)

print(f"전략: {info['strategy']}")
print(f"결과: {len(paths)}개")
```

## 성능

- **이미지 개수**: 150,071개 (MSCOCO: 118,287개, Flickr: 31,784개)
- **임베딩 차원**: 768 (CLIP ViT-L/14)
- **검색 속도**: ~100ms per query (GPU)
- **메모리**: ~4GB (임베딩 로딩 시)

### 성능 평가 메트릭

시스템은 각 쿼리마다 자동으로 성능을 측정하고 출력합니다:

- **Recall@k**: Top-k 결과에서 Ground Truth를 찾은 비율 (%)
- **NDCG@k**: Normalized Discounted Cumulative Gain (순위 고려)
- **Hit@k**: Top-k에 GT가 있으면 100%, 없으면 0%
- **MRR**: Mean Reciprocal Rank (GT의 평균 역순위)

### 실시간 성능 출력 예시

```
📊 성능: Recall@10=100.0% | NDCG@10=100.0% | Hit@10=100% | GT_Rank=1

📈 누적 평균 (20개): Recall@10=40.0% | NDCG@10=25.1% | Hit@10=40.0% | MRR=0.2058

📊 최종 성능 평가 결과 (총 20개 쿼리)
================================================================================

Metric          @1       @5       @10      @20      @30     
-----------------------------------------------------------------
Recall            60.00   65.00   70.00   85.00   90.00 
NDCG              60.00   63.15   64.73   68.38   69.49 
Hit               60.00   65.00   70.00   85.00   90.00 
Hit Count          0.60    0.65    0.70    0.85    0.90 

MRR:            0.6427
Found in top-30: 18/20 (90.0%)

순위 분포 (Ground Truth 발견 위치):
  Rank  1:  12개 ( 60.0%) ██████████████████████████████
  Rank  2:   1개 (  5.0%) ██
  Not found:   2개 ( 10.0%)
```

## 주요 개념

### Attention Entropy

쿼리의 토큰 중요도 분포:
- **낮음 (< 1.0)**: 매우 집중됨 → "red car"
- **중간 (1.0-2.0)**: 적당히 분산 → "a red car on the street"
- **높음 (> 2.0)**: 매우 분산됨 → "a person in a room with many objects"

### Top3 Concentration

상위 3개 토큰의 집중도:
- **높음 (> 0.6)**: 소수 토큰에 집중 → Focused 검색
- **낮음 (< 0.4)**: 여러 토큰에 분산 → Global 검색

## 🛠️ 요구사항

### 필수 패키지

```bash
torch
transformers
clip
faiss-gpu  # 또는 faiss-cpu
spacy
numpy
tqdm
```

### 데이터 파일

다음 파일들이 `data/` 디렉토리에 있어야 함:
- `anno.json` (필수)
- `clip_global_image_embeddings.npy` (필수)
- `clip_global_image_paths.json` (필수)
- `clip_faiss_index.bin` (필수)

## 출력 형식

### 기본 출력

```
────────────────────────────────────────────────────────────────────────────────
Query #0
────────────────────────────────────────────────────────────────────────────────
Question: A man is in a kitchen making pizzas.
Image: data/mscoco/val2017/000000397133.jpg
Dataset: mscoco

전략: FOCUSED
메트릭:
  - Entropy: 0.9765
  - Concentration: 0.3333
재구성된 쿼리: 'man kitchen making pizzas'

Top 5 검색 결과:
  1. [MSCOCO ] 000000034056.jpg               (score=0.2940)
  2. [MSCOCO ] 000000095854.jpg               (score=0.2898)
  3. [MSCOCO ] 000000493199.jpg               (score=0.2865)
  4. [MSCOCO ] 000000272440.jpg               (score=0.2836)
  5. [MSCOCO ] 000000206420.jpg               (score=0.2828)
```

### 최종 통계

```
============================================================
Adaptive Retrieval Statistics:
  Total queries: 5
  Global: 2 (40.0%)
  Focused: 3 (60.0%)
============================================================
```

## 참고 문서

- **상세 사용 가이드**: `HOW_TO_USE.md`
- **수학적 원리**: `ADAPTIVE_RETRIEVAL_MATH.md` (있을 경우)

## 팁

1. **처음 사용**: `python3 main.py`로 간단히 테스트
2. **전략 비율 조정**: `--entropy_threshold`와 `--concentration_threshold` 조정
3. **특정 쿼리 분석**: `--query_indices`로 관심있는 쿼리만 테스트
4. **상세 분석**: `--verbose` 옵션 사용

## 문제 해결

### Q: "FAISS index not found" 에러
**A**: `data/clip_faiss_index.bin` 파일이 있는지 확인

### Q: 모든 쿼리가 Global로 분류됨
**A**: `--entropy_threshold`를 높이거나 `--concentration_threshold`를 낮추세요

### Q: 메모리 부족
**A**: 임베딩 파일이 큼. 최소 4GB RAM 필요

---


