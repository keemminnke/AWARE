# 🧮 RIND 기반 Weighted Adaptive Retrieval 수학 공식

## 📊 전체 프로세스

```
입력 쿼리 q → CLIP Attention 분석 → RIND 점수 계산 → 전략 결정 → 가중치 적용 임베딩
```

**핵심 아이디어**: RIND (Retrieval-Informed Next-token Detection) 기반으로 중요 토큰을 판별하고 원문 쿼리를 유지하면서 가중치를 부여

---

## CLIP Attention 가중치 계산

### Step 1: Multi-Head Self-Attention 추출

쿼리 텍스트 \( q \)를 CLIP Text Encoder에 입력:

\[
\mathbf{A}^{(\ell)} \in \mathbb{R}^{H \times T \times T}
\]

여기서:
- \( \ell \): 레이어 인덱스 (\( \ell = 1, 2, \ldots, L \))
- \( H \): Attention head 개수
- \( T \): 토큰 개수 (subword tokens)
- \( \mathbf{A}^{(\ell)}_{h,i,j} \): 레이어 \(\ell\), 헤드 \(h\)에서 토큰 \(i\)가 토큰 \(j\)에게 주는 attention

### Step 2: 상위 레이어 평균

상위 \( L' \) 레이어만 사용 (기본값: \( L' = 4 \)):

\[
\bar{\mathbf{A}} = \frac{1}{L' \cdot H} \sum_{\ell=L-L'+1}^{L} \sum_{h=1}^{H} \mathbf{A}^{(\ell)}_{h}
\]

\[
\bar{\mathbf{A}} \in \mathbb{R}^{T \times T}
\]

### Step 3: 토큰별 Attention Mass

각 토큰이 받는 총 attention:

\[
m_i = \sum_{j=1}^{T} \bar{A}_{j,i}, \quad i = 1, 2, \ldots, T
\]

특수토큰 제거:

\[
m_i = 
\begin{cases}
0 & \text{if } i \in \{\text{[CLS], [SEP], [PAD]}\} \\
m_i & \text{otherwise}
\end{cases}
\]

### Step 4: Subword → Word 토큰 정렬

CLIP subword 토큰을 spaCy word 토큰에 매핑 (오프셋 기반):

\[
w_k = \sum_{i \in S_k} m_i \cdot \frac{\text{overlap}(i, k)}{\text{length}(i)}
\]

여기서:
- \( k \): spaCy 토큰 인덱스
- \( S_k \): 토큰 \(k\)와 겹치는 subword 인덱스 집합
- \(\text{overlap}(i, k)\): 문자 오프셋 겹침 길이

### Step 5: 정규화

\[
w_k' = \frac{w_k}{\sum_{j} w_j}, \quad \sum_{k} w_k' = 1
\]

---

## 메트릭 계산

### 콘텐츠 토큰 필터링

품사 태그를 이용해 콘텐츠 토큰만 추출:

\[
C = \{k \mid \text{POS}(k) \in \{\text{NOUN, VERB, ADJ, PROPN, NUM}\}\}
\]

\[
\mathbf{w}_C = \{w_k' \mid k \in C\}, \quad |\mathbf{w}_C| = n_c
\]

### Metric 1: Attention Entropy

Shannon entropy로 attention 분포의 불확실성 측정:

\[
H(\mathbf{w}_C) = -\sum_{k \in C} w_k' \log(w_k' + \epsilon)
\]

- \( \epsilon = 10^{-10} \) (수치 안정성)
- **낮은 \(H\)**: 소수 토큰에 집중 → **focused query**
- **높은 \(H\)**: 여러 토큰에 분산 → **broad query**

### Metric 2: Top-K Concentration

상위 \(K\)개 토큰의 attention 합 (기본값: \(K=3\)):

\[
C_K = \sum_{i=1}^{K} w_{(i)}
\]

여기서 \( w_{(1)} \geq w_{(2)} \geq \cdots \geq w_{(n_c)} \) (내림차순 정렬)

- **높은 \(C_K\)**: 상위 토큰에 집중 → **focused query**
- **낮은 \(C_K\)**: 고르게 분산 → **broad query**

### Metric 3: Max Attention

\[
w_{\max} = \max_{k \in C} w_k'
\]

### 📐 Metric 4: Content Token Ratio

\[
r_c = \frac{n_c}{n_{\text{total}}}
\]

---

## RIND 기반 중요 토큰 감지

### RIND (Retrieval-Informed Next-token Detection)

각 토큰의 종합 중요도를 3가지 요소로 평가:

\[
S_{\text{RIND}}(t_i) = H_i \times a_{\max}(i) \times s_i
\]

여기서:
- \( H_i \): **Uncertainty** (불확실성) - attention weight 기반 entropy
- \( a_{\max}(i) \): **Significance** (중요도) - CLIP attention weight
- \( s_i \): **Semantic contribution** (의미 기여도) - stopword 필터

### 1. Uncertainty (Hi)

토큰의 attention weight를 이용한 entropy 근사:

\[
H_i = -(w_i \log w_i + (1-w_i) \log(1-w_i))
\]

여기서:
- \( w_i \): 토큰 \(i\)의 정규화된 attention weight
- \( w_i \in [0.0001, 0.9999] \) (수치 안정성)

**직관**:
- 높은 uncertainty = 토큰이 불확실함 = 더 주목할 필요
- 중간 attention (0.5 근처) = 최대 entropy
- 극단값 (0 또는 1) = 낮은 entropy

### 2. Significance (amax(i))

CLIP attention weight를 그대로 사용:

\[
a_{\max}(i) = w_i'
\]

- CLIP이 해당 토큰에 부여한 중요도

### 3. Semantic Contribution (si)

spaCy 기반 stopwords 필터링:

\[
s_i = 
\begin{cases}
1 & \text{if } t_i \in \{\text{NOUN, VERB, ADJ, PROPN, NUM}\} \text{ and } t_i \notin S_{\text{stop}} \\
0 & \text{otherwise}
\end{cases}
\]

여기서:
- \( S_{\text{stop}} \): spaCy English stopwords 집합
- 콘텐츠 단어이면서 stopword가 아닌 경우만 1

### RIND 토큰 선별

\[
T_{\text{key}} = \{k \mid S_{\text{RIND}}(t_k) \geq \theta_{\text{min}}\}
\]

- \( \theta_{\text{min}} = 0.05 \) (기본값, 최소 RIND 점수)
- RIND 점수가 임계값 이상인 모든 토큰 선택

### 전략 결정

\[
\text{Strategy}(q) = 
\begin{cases}
\text{Weighted} & \text{if } \max_i S_{\text{RIND}}(t_i) \geq \theta_{\text{RIND}} \\
\text{Global} & \text{otherwise}
\end{cases}
\]

- \( \theta_{\text{RIND}} = 0.015 \) (기본값, RIND 전략 임계값)
- 최대 RIND 점수가 임계값 이상이면 Weighted 전략 사용

| 조건 | 의미 | 전략 |
|------|------|------|
| \( \max S_{\text{RIND}} \geq 0.015 \) | 중요 토큰이 명확함 | 🎯 Weighted |
| \( \max S_{\text{RIND}} < 0.015 \) | 토큰이 고르게 분산 | 🌐 Global |

---

## 가중치 기반 쿼리 임베딩

### Weighted Query Embedding

원문 쿼리를 유지하면서 중요 토큰에 가중치 부여:

\[
\mathbf{q} = \sum_{i=1}^{T} \alpha_i \cdot \mathbf{e}_i
\]

여기서:
- \( \mathbf{e}_i \): 토큰 \(i\)의 임베딩 벡터
- \( \alpha_i \): 토큰 \(i\)의 가중치 (정규화됨)
- \( T \): 전체 토큰 개수

### spaCy → CLIP BPE 토큰 매핑

RIND로 선택된 spaCy 토큰을 CLIP BPE 토큰 인덱스로 매핑:

**Step 1**: Character offset 기반 매핑
```python
for spacy_token in key_tokens:
    spacy_start = token.idx
    spacy_end = token.idx + len(token.text)
    
    for clip_idx, clip_token in enumerate(clip_tokens):
        if overlap(clip_token, spacy_token):
            important_indices.append(clip_idx + 1)  # +1 for [SOS]
```

**Step 2**: 가중치 설정

\[
\alpha_i = 
\begin{cases}
\beta & \text{if } i \in \text{important\_indices} \text{ (중요 토큰)} \\
1 & \text{otherwise}
\end{cases}
\]

**Step 3**: 정규화

\[
\alpha_i' = \frac{\alpha_i}{\sum_{j=1}^{T} \alpha_j}
\]

- \( \beta \): boost factor (기본값: 2.0)
- BPE 서브워드 단위로 정확한 매핑

### Weighted Pooling

CLIP Text Encoder를 통과한 후:

\[
\mathbf{q}_{\text{weighted}} = \left(\sum_{i=1}^{T} \alpha_i' \cdot \mathbf{h}_i\right) \mathbf{W}_{\text{proj}}
\]

여기서:
- \( \mathbf{h}_i \): Transformer 출력의 토큰 \(i\) hidden state
- \( \mathbf{W}_{\text{proj}} \): CLIP text projection matrix

**예시**:
```
Original:  "What color is the flower in the garden?"
Tokens:    [SOS, What, color, is, the, flower, in, the, garden, ?, EOS]
Weights:   [1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 1.0]
           (color, flower, garden을 2배 강조)
Normalized:[0.08, 0.08, 0.15, 0.08, 0.08, 0.15, 0.08, 0.08, 0.15, 0.08, 0.08]

Result: 원문 쿼리 유지 + 중요 토큰 강조된 임베딩
```

---

## 최종 검색 전략

### 전략별 분기

\[
\text{Search}(q, D) = 
\begin{cases}
\text{Search}_{\text{weighted}}(\mathbf{q}_{\text{weighted}}, D) & \text{if } \max S_{\text{RIND}} \geq \theta_{\text{RIND}} \\
\text{Search}_{\text{global}}(\mathbf{q}_{\text{normal}}, D) & \text{otherwise}
\end{cases}
\]

여기서:
- \( q \): 원문 쿼리 (항상 유지!)
- \( \mathbf{q}_{\text{weighted}} \): 가중치 적용된 쿼리 임베딩 (weighted pooling)
- \( \mathbf{q}_{\text{normal}} \): 일반 쿼리 임베딩 (CLIP EOS 토큰 사용)
- \( D \): 이미지 데이터베이스

### Dataset 필터링 지원

```python
if dataset_name:
    results = search_by_dataset(query, dataset_name, k)
else:
    results = search_global(query, k)
```

- `dataset_name` 지정 시 해당 데이터셋 내에서만 검색
- RIND 전략과 독립적으로 작동

### 검색 과정

**Global 전략**:
1. CLIP의 원래 `encode_text()` 사용 (EOS 토큰 기반)
2. FAISS 검색: \( \text{scores} = \mathbf{q}_{\text{normal}} \cdot \mathbf{E}_{\text{images}}^T \)
3. Top-K 선택

**Weighted 전략**:
1. spaCy → CLIP BPE 토큰 매핑
2. 가중치 적용 임베딩 생성:
   \[
   \mathbf{q}_{\text{weighted}} = \left(\sum_{i=1}^{T} \alpha_i' \cdot \mathbf{h}_i\right) \mathbf{W}_{\text{proj}}
   \]
3. FAISS 검색: \( \text{scores} = \mathbf{q}_{\text{weighted}} \cdot \mathbf{E}_{\text{images}}^T \)
4. Top-K 선택

---

## 수식 요약

### 핵심 수식

```math
# RIND 점수 계산
Hᵢ = -(wᵢ log wᵢ + (1-wᵢ) log(1-wᵢ))  # Uncertainty
aₘₐₓ(i) = wᵢ'                          # Significance
sᵢ = 1 if (content and not stopword) else 0  # Semantic

S_RIND(tᵢ) = Hᵢ × aₘₐₓ(i) × sᵢ         # 종합 점수

# 전략 결정
Strategy = Weighted if max(S_RIND) ≥ θ_RIND else Global

# 중요 토큰 선별
T_key = {i | S_RIND(tᵢ) ≥ θ_min}

# 가중치 적용
αᵢ = β if i ∈ T_key else 1
αᵢ' = αᵢ / ∑ⱼ αⱼ                        # 정규화

# Weighted Embedding
q_weighted = (∑ᵢ αᵢ' · hᵢ) W_proj
```

### 파라미터 튜닝

| 파라미터 | 기호 | 기본값 | 효과 |
|---------|------|--------|------|
| RIND threshold | \(\theta_{\text{RIND}}\) | 0.015 | 전략 결정 임계값 (높을수록 Global 선호) |
| Min token weight | \(\theta_{\text{min}}\) | 0.05 | 토큰 필터 임계값 (높을수록 적은 토큰) |
| Boost factor | \(\beta\) | 2.0 | 중요 토큰 강조 배율 |
| Top layers | \(L'\) | 4 | Attention 추출 깊이 |

**주의**: 실험 결과 Weighted 전략이 Global보다 성능이 낮거나 비슷함. RIND threshold를 높여서 Global 전략을 더 자주 사용하는 것을 권장 (예: 0.05 이상).

---

## 🎯 예제 계산

### 쿼리: "What color is the flower?"

**Step 1**: CLIP Attention 분석
```
Tokens:  [SOS, What, color, is, the, flower, ?, EOS]
Weights: [-, 0.08, 0.17, 0.08, 0.08, 0.17, 0.08, -] (normalized)
Content: [What, color, flower] (POS: PRON, NOUN, NOUN)
Stopwords: {What, is, the} (spaCy stopwords)
```

**Step 2**: RIND 점수 계산
```
token    | w_i  | H_i   | amax(i) | s_i | S_RIND
---------|------|-------|---------|-----|--------
What     | 0.08 | 0.36  | 0.08    | 0   | 0.000  (stopword)
color    | 0.17 | 0.59  | 0.17    | 1   | 0.100  ✓
is       | 0.08 | 0.36  | 0.08    | 0   | 0.000  (stopword)
the      | 0.08 | 0.36  | 0.08    | 0   | 0.000  (stopword)
flower   | 0.17 | 0.59  | 0.17    | 1   | 0.100  ✓

max(S_RIND) = 0.100 > 0.015
→ Weighted strategy 선택
```

**Step 3**: 중요 토큰 선별 (θ_min = 0.05)
```
T_key = {color, flower}  (S_RIND ≥ 0.05)
```

**Step 4**: spaCy → CLIP BPE 매핑
```
spaCy tokens: [color, flower]
CLIP BPE:     [SOS, what, col, or, is, the, flow, er, ?, EOS]
Mapping:      [-, -, 2, 3, -, -, 6, 7, -, -]
important_indices = [2, 3, 6, 7]
```

**Step 5**: 가중치 설정 (boost_factor = 2.0)
```
α = [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0]
    (col, or, flow, er를 2배 강조)

정규화:
α' = [0.083, 0.083, 0.167, 0.167, 0.083, 0.083, 0.167, 0.167, 0.083, 0.083]
```

**Step 6**: Weighted Pooling
```
q_weighted = (∑ᵢ αᵢ' · hᵢ) W_proj

→ 원문 "What color is the flower?" 유지
→ 'color'와 'flower'가 강조된 임베딩
```

**Step 7**: 검색
```
scores = q_weighted · E_images^T
→ 색상과 꽃에 집중된 검색 결과
```

---

## 🔍 수학적 직관

### 가중치 기반 vs 토큰 재구성

**이전 방식 (토큰 재구성)**:
```
"What color is the flower?" → "color flower"
문맥 손실 ("What", "is the" 제거됨)
```

**새로운 방식 (가중치 적용)**:
```
"What color is the flower?" → "What color is the flower"
✓ 원문 유지 + 'color', 'flower' 강조 (가중치 2.0x)
✓ 문맥 보존
```

### 핵심 원리

1. **토큰 임베딩의 선형 결합**:
   - 쿼리 임베딩 = 각 토큰 임베딩의 가중 평균
   - 기본: 모든 토큰에 균등 가중치 (1/T)
   - 가중치 적용: 중요 토큰에 높은 가중치 부여

2. **Attention 기반 중요도**:
   - CLIP의 attention이 높은 토큰 = 의미적으로 중요
   - 이 토큰들의 가중치를 높여서 강조

3. **의미적 유사성 유지**:
   - 원문을 유지하므로 의미가 보존됨
   - 중요 토큰 강조로 관련성은 향상

4. **연속적 제어**:
   - boost_factor로 강조 정도 조절 가능
   - 1.0 = 균등 가중치, 2.0 = 2배 강조, 3.0 = 3배 강조

---

## 방식 비교

| 특성 | 토큰 재구성 | RIND 기반 가중치 |
|------|------------|-----------------|
| **원문 보존** | 토큰 제거 | 완전 유지 ✓ |
| **문맥 유지** | 손실 가능 | 완전 보존 ✓ |
| **토큰 선별** | Attention만 | RIND 종합 평가 ✓ |
| **Stopword 처리** | 수동 규칙 | spaCy 기반 자동 ✓ |
| **BPE 매핑** | 부정확 | Character offset 기반 정확 ✓ |
| **강조 방식** | 이진적 (포함/제외) | 연속적 (가중치) ✓ |
| **제어 가능성** | 낮음 | 높음 (boost_factor) ✓ |
| **수학적 근거** | 텍스트 조작 | RIND + weighted pooling ✓ |
| **Dataset 필터** | 미지원 | 지원 ✓ |

---

## 실험 결과 (100개 쿼리)

### MSCOCO
| 방법 | Recall@5 | Latency | 전략 |
|------|----------|---------|------|
| **Baseline (Global)** | **25.0%** | 99ms | 100% Global |
| RIND Adaptive | 19.0% | 102ms | 83% Global, 17% Weighted |

### Flickr
| 방법 | Recall@5 | Latency | 전략 |
|------|----------|---------|------|
| **Baseline (Global)** | **70.0%** | 77ms | 100% Global |
| RIND Adaptive | 68.0% | 102ms | 92% Global, 8% Weighted |

**결론**: 
- ❌ Weighted 전략이 성능 향상에 기여하지 못함
- ❌ 복잡도만 증가하고 속도는 느려짐
- ✅ **권장: 순수 Global 검색 사용** (`--use_adaptive` 없이 실행)

---

**구현**: 
- `src/adaptive_retrieval.py` - RIND 기반 adaptive search
- `src/retrieval.py` - weighted query embedding
- `src/adaptive_retrieval_strategy.py` - RIND 점수 계산 및 전략 결정
- `main.py` - CLI 인터페이스

**사용법**:
```bash
# 권장: 순수 Global 검색 (최고 성능)
python main.py --dataset flickr30k --max_queries 100 --data_path data

# RIND Adaptive (실험용)
python main.py --dataset flickr30k --max_queries 100 --use_adaptive --data_path data
```
