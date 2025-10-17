# Adaptive RAG 시스템 사용 가이드

## 📋 목차
1. [시스템 개요](#시스템-개요)
2. [코드 동작 원리](#코드-동작-원리)
3. [사용 방법](#사용-방법)
4. [예제 코드](#예제-코드)

---

## 🎯 시스템 개요

### 전체 구조
```
┌─────────────────────────────────────────────────────────────┐
│                    Adaptive RAG System                       │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  1. 쿼리 입력: "red car"                                      │
│       ↓                                                       │
│  2. CLIP Attention 분석 (adaptive_rag.py)                    │
│     - 토큰 중요도 계산                                         │
│     - Entropy, Concentration 측정                            │
│       ↓                                                       │
│  3. 전략 결정                                                 │
│     - Entropy 낮고 Concentration 높음 → FOCUSED              │
│     - 그 외 → GLOBAL                                         │
│       ↓                                                       │
│  4. 쿼리 재구성 (FOCUSED일 경우)                              │
│     - "red car" 중요 토큰 추출                                │
│     - 재구성된 쿼리 생성                                       │
│       ↓                                                       │
│  5. 이미지 검색 (retrieval.py)                                │
│     - CLIP으로 텍스트 임베딩                                   │
│     - FAISS로 유사 이미지 검색                                 │
│       ↓                                                       │
│  6. 결과 반환                                                 │
│     - 상위 k개 이미지 경로                                     │
│     - 유사도 점수                                              │
│     - 전략 정보                                                │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### 파일별 역할

#### 1. `adaptive_rag.py` - 전략 결정 엔진
```python
CLIPAttentionAnalyzer
├─ CLIP attention 분석
├─ 토큰별 중요도 계산
└─ 쿼리 복잡도 분석

AdaptiveRAGStrategy
├─ 전략 결정 (global vs focused)
├─ 중요 토큰 추출
└─ 쿼리 재구성
```

#### 2. `retrieval.py` - 기본 검색 시스템
```python
RetrievalSystem
├─ CLIP 모델 로딩
├─ 이미지 임베딩 관리
├─ FAISS 인덱스 구축/로드
├─ search_global() - 전역 검색
└─ search_focused() - 집중 검색
```

#### 3. `adaptive_retrieval.py` - 통합 시스템
```python
AdaptiveRetrievalSystem (RetrievalSystem 상속)
├─ adaptive_search() - 자동 전략 결정 + 검색
├─ batch_adaptive_search() - 배치 처리
└─ print_stats() - 통계 출력
```

---

## 🔧 코드 동작 원리

### Step 1: 쿼리 분석 (CLIP Attention)

```python
# adaptive_rag.py
def analyze_query_complexity(text):
    # 1. CLIP으로 attention 계산
    attention = clip_model.get_attention(text)
    
    # 2. 토큰별 중요도 계산
    weights = calculate_token_weights(attention)
    
    # 3. 복잡도 지표 계산
    metrics = {
        'attention_entropy': -sum(w * log(w)),  # 낮을수록 집중됨
        'top3_concentration': sum(top3_weights),  # 높을수록 집중됨
        'max_attention': max(weights),
        'content_token_ratio': len(content_tokens) / len(all_tokens)
    }
    return metrics
```

**예시:**
- `"red car"` → entropy=0.69, concentration=1.0 → **매우 집중됨**
- `"a person in a kitchen with many objects"` → entropy=1.31, concentration=0.27 → **분산됨**

### Step 2: 전략 결정

```python
# adaptive_rag.py
def decide_retrieval_strategy(text):
    metrics = analyze_query_complexity(text)
    
    # 집중된 쿼리 조건:
    # 1. Entropy < 2.0 (낮은 엔트로피)
    # 2. Concentration > 0.5 (높은 집중도)
    if (metrics['attention_entropy'] < 2.0 and 
        metrics['top3_concentration'] > 0.5):
        return "focused"  # 집중 검색
    else:
        return "global"   # 전역 검색
```

### Step 3: 쿼리 재구성 (FOCUSED일 경우)

```python
# adaptive_rag.py
def reconstruct_query(text):
    # 1. 중요 토큰 추출 (attention 기반)
    key_tokens = extract_key_tokens(text, top_k=5)
    # key_tokens = [("red", 0.5, "ADJ"), ("car", 0.5, "NOUN")]
    
    # 2. 재구성 (원문 순서 유지)
    reconstructed = " ".join([token for token, _, _ in key_tokens])
    # reconstructed = "red car"
    
    return reconstructed
```

### Step 4: 이미지 검색

```python
# retrieval.py
def search_global(retriever_name, text_query, k=5):
    # 1. 텍스트를 CLIP 임베딩으로 변환
    query_embedding = clip_model.encode_text(text_query)
    # shape: (1, 768)
    
    # 2. FAISS로 유사 이미지 검색
    scores, indices = faiss_index.search(query_embedding, k)
    
    # 3. 이미지 경로 반환
    retrieved_paths = [image_paths[idx] for idx in indices[0]]
    
    return retrieved_paths, scores[0]
```

### Step 5: 결과 통합

```python
# adaptive_retrieval.py
def adaptive_search(retriever_name, question, query_idx, k=5):
    # 1. 쿼리 분석 및 전략 결정
    analysis = adaptive_strategy.process_query(question)
    
    # 2. 전략에 따라 검색
    if analysis['strategy'] == "global":
        paths, scores = search_global(retriever_name, question, k)
    else:  # focused
        paths, scores = search_focused(retriever_name, 
                                       analysis['reconstructed_query'], 
                                       query_idx, k)
    
    # 3. 결과 반환
    return paths, scores, analysis
```

---

## 💻 사용 방법

### 방법 1: 기본 사용 (단일 쿼리)

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# 1. 시스템 초기화
system = AdaptiveRetrievalSystem(
    data_path="data",
    entropy_threshold=2.0,      # 엔트로피 임계값
    concentration_threshold=0.5, # 집중도 임계값
    top_k_tokens=5,             # 재구성 시 사용할 토큰 수
    min_token_weight=0.05       # 최소 토큰 가중치
)

# 2. 데이터 로드
queries = system.load_data()
print(f"로드된 쿼리: {len(queries)}개")

# 3. Retriever 초기화
system.initialize_retrievers()

# 4. 임베딩 및 인덱스 로드
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 5. 검색 수행
question = "red car"
paths, scores, info = system.adaptive_search(
    retriever_name='CLIP',
    question=question,
    query_idx=0,
    k=5,
    verbose=True  # 상세 출력
)

# 6. 결과 확인
print(f"\n전략: {info['strategy']}")
print(f"검색 결과:")
for i, (path, score) in enumerate(zip(paths, scores)):
    print(f"  {i+1}. {path} (score: {score:.4f})")
```

### 방법 2: 배치 처리

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# 시스템 초기화 (위와 동일)
system = AdaptiveRetrievalSystem(data_path="data")
queries = system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 모든 쿼리에 대해 검색 수행
results = system.batch_adaptive_search(
    retriever_name='CLIP',
    k=10,
    verbose=False,
    save_results=True,
    output_path="results.json"
)

# 통계 출력
system.print_stats()
```

### 방법 3: 일반 검색만 사용 (Adaptive 기능 없이)

```python
from src.retrieval import RetrievalSystem

# 기본 시스템만 사용
system = RetrievalSystem(data_path="data")
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 일반 전역 검색
paths, scores = system.search_global(
    retriever_name='CLIP',
    text_query="red car",
    k=5
)

print("검색 결과:")
for path, score in zip(paths, scores):
    print(f"  {path} (score: {score:.4f})")
```

---

## 📝 예제 코드

### 예제 1: 간단한 테스트

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# 시스템 초기화
system = AdaptiveRetrievalSystem(data_path="data")
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 여러 쿼리 테스트
test_queries = [
    "red car",           # FOCUSED 예상
    "black cat",         # FOCUSED 예상
    "a person in a kitchen with many objects"  # GLOBAL 예상
]

for query in test_queries:
    print(f"\n{'='*60}")
    print(f"쿼리: {query}")
    print(f"{'='*60}")
    
    paths, scores, info = system.adaptive_search(
        'CLIP', query, 0, k=3, verbose=False
    )
    
    print(f"전략: {info['strategy'].upper()}")
    print(f"메트릭:")
    print(f"  - Entropy: {info['metrics']['attention_entropy']:.4f}")
    print(f"  - Concentration: {info['metrics']['top3_concentration']:.4f}")
    
    if info['strategy'] == 'focused':
        print(f"재구성된 쿼리: '{info['reconstructed_query']}'")
    
    print(f"\nTop 3 결과:")
    for i, (path, score) in enumerate(zip(paths, scores)):
        filename = path.split('/')[-1]
        print(f"  {i+1}. {filename} (score: {score:.4f})")

system.print_stats()
```

### 예제 2: 커스텀 임계값으로 실험

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# 더 엄격한 기준 (더 적은 쿼리가 FOCUSED로 분류됨)
strict_system = AdaptiveRetrievalSystem(
    data_path="data",
    entropy_threshold=1.0,      # 더 낮은 임계값
    concentration_threshold=0.7  # 더 높은 임계값
)

# 더 관대한 기준 (더 많은 쿼리가 FOCUSED로 분류됨)
loose_system = AdaptiveRetrievalSystem(
    data_path="data",
    entropy_threshold=3.0,      # 더 높은 임계값
    concentration_threshold=0.3  # 더 낮은 임계값
)

# 각각 테스트
query = "small red car"

print("엄격한 기준:")
_, _, info1 = strict_system.adaptive_search('CLIP', query, 0, k=3)
print(f"  전략: {info1['strategy']}")

print("\n관대한 기준:")
_, _, info2 = loose_system.adaptive_search('CLIP', query, 0, k=3)
print(f"  전략: {info2['strategy']}")
```

### 예제 3: 결과 분석

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem
import json

system = AdaptiveRetrievalSystem(data_path="data")
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.load_faiss_index('CLIP', 'data')

# 샘플 쿼리들로 배치 검색
queries = system.queries[:100]  # 처음 100개만

results = []
for i, query_data in enumerate(queries):
    question = query_data['question']
    
    paths, scores, info = system.adaptive_search(
        'CLIP', question, i, k=5
    )
    
    results.append({
        'query': question,
        'strategy': info['strategy'],
        'metrics': info['metrics'],
        'top_score': float(scores[0])
    })

# 전략별 성능 분석
global_results = [r for r in results if r['strategy'] == 'global']
focused_results = [r for r in results if r['strategy'] == 'focused']

print(f"\n분석 결과:")
print(f"  Total: {len(results)}개")
print(f"  Global: {len(global_results)}개 ({len(global_results)/len(results)*100:.1f}%)")
print(f"  Focused: {len(focused_results)}개 ({len(focused_results)/len(results)*100:.1f}%)")

# 평균 점수 비교
if global_results:
    avg_global = sum(r['top_score'] for r in global_results) / len(global_results)
    print(f"\n  Global 평균 점수: {avg_global:.4f}")

if focused_results:
    avg_focused = sum(r['top_score'] for r in focused_results) / len(focused_results)
    print(f"  Focused 평균 점수: {avg_focused:.4f}")

# 결과 저장
with open('analysis_results.json', 'w') as f:
    json.dump(results, f, indent=2)
```

---

## 🎯 핵심 파라미터 설명

### 1. `entropy_threshold` (default: 2.0)
- **의미**: 쿼리의 복잡도 기준
- **낮을수록**: 더 적은 쿼리가 FOCUSED로 분류
- **권장값**: 1.5 ~ 2.5

### 2. `concentration_threshold` (default: 0.5)
- **의미**: 상위 토큰 집중도 기준
- **높을수록**: 더 적은 쿼리가 FOCUSED로 분류
- **권장값**: 0.4 ~ 0.6

### 3. `top_k_tokens` (default: 5)
- **의미**: 쿼리 재구성 시 사용할 토큰 개수
- **권장값**: 3 ~ 7

### 4. `min_token_weight` (default: 0.05)
- **의미**: 토큰 선택 최소 가중치
- **권장값**: 0.03 ~ 0.1

---

## 📊 출력 형식

### adaptive_search() 반환값

```python
paths, scores, info = system.adaptive_search(...)

# paths: List[str] - 검색된 이미지 경로들
# ['data/flickr/image1.jpg', 'data/mscoco/image2.jpg', ...]

# scores: np.ndarray - 유사도 점수들
# array([0.2940, 0.2898, 0.2865, ...])

# info: Dict - 전략 및 분석 정보
# {
#     'strategy': 'focused',  # or 'global'
#     'original_query': 'red car',
#     'reconstructed_query': 'red car',
#     'key_tokens': [('red', 0.5, 'ADJ'), ('car', 0.5, 'NOUN')],
#     'metrics': {
#         'attention_entropy': 0.6931,
#         'top3_concentration': 1.0000,
#         'max_attention': 0.5000,
#         'content_token_ratio': 1.0000
#     }
# }
```

---

## 🔍 문제 해결

### Q1: "FAISS index not found" 에러
```bash
# FAISS 인덱스 생성
python -c "
from src.retrieval import RetrievalSystem
system = RetrievalSystem('data')
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths('CLIP')
system.build_faiss_index('CLIP')
system.save_faiss_index('CLIP', 'data')
"
```

### Q2: 모든 쿼리가 GLOBAL로 분류됨
→ `entropy_threshold`를 높이거나 `concentration_threshold`를 낮추세요

### Q3: 모든 쿼리가 FOCUSED로 분류됨
→ `entropy_threshold`를 낮추거나 `concentration_threshold`를 높이세요

---

## 📚 참고 사항

1. **GPU 사용 권장**: CLIP 모델과 FAISS 검색은 GPU에서 훨씬 빠릅니다
2. **메모리 요구사항**: 약 4GB+ (임베딩 로딩 시)
3. **첫 실행**: CLIP 모델 다운로드로 시간이 걸릴 수 있습니다
4. **배치 처리**: 대량의 쿼리 처리 시 `batch_adaptive_search()` 사용 권장

---

**더 자세한 내용은 코드 주석을 참고하세요!** 🚀

