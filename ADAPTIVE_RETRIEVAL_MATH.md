# 🧮 Adaptive Retrieval 전략 결정 수학 공식

## 📊 전체 프로세스

```
입력 쿼리 q → CLIP Attention 분석 → 메트릭 계산 → 전략 결정
```

---

## 1️⃣ CLIP Attention 가중치 계산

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

## 2️⃣ 메트릭 계산

### 콘텐츠 토큰 필터링

품사 태그를 이용해 콘텐츠 토큰만 추출:

\[
C = \{k \mid \text{POS}(k) \in \{\text{NOUN, VERB, ADJ, PROPN, NUM}\}\}
\]

\[
\mathbf{w}_C = \{w_k' \mid k \in C\}, \quad |\mathbf{w}_C| = n_c
\]

### 📏 Metric 1: Attention Entropy

Shannon entropy로 attention 분포의 불확실성 측정:

\[
H(\mathbf{w}_C) = -\sum_{k \in C} w_k' \log(w_k' + \epsilon)
\]

- \( \epsilon = 10^{-10} \) (수치 안정성)
- **낮은 \(H\)**: 소수 토큰에 집중 → **focused query**
- **높은 \(H\)**: 여러 토큰에 분산 → **broad query**

### 📊 Metric 2: Top-K Concentration

상위 \(K\)개 토큰의 attention 합 (기본값: \(K=3\)):

\[
C_K = \sum_{i=1}^{K} w_{(i)}
\]

여기서 \( w_{(1)} \geq w_{(2)} \geq \cdots \geq w_{(n_c)} \) (내림차순 정렬)

- **높은 \(C_K\)**: 상위 토큰에 집중 → **focused query**
- **낮은 \(C_K\)**: 고르게 분산 → **broad query**

### 📈 Metric 3: Max Attention

\[
w_{\max} = \max_{k \in C} w_k'
\]

### 📐 Metric 4: Content Token Ratio

\[
r_c = \frac{n_c}{n_{\text{total}}}
\]

---

## 3️⃣ 전략 결정 함수

### Decision Rule

\[
\text{Strategy}(q) = 
\begin{cases}
\text{Species-Specific} & \text{if } H(\mathbf{w}_C) < \theta_H \text{ AND } C_3 > \theta_C \\
\text{Global} & \text{otherwise}
\end{cases}
\]

**임계값 (기본값)**:
- \( \theta_H = 1.5 \) (entropy threshold)
- \( \theta_C = 0.3 \) (concentration threshold)

### 조건 분석

| 조건 | 의미 | 전략 |
|------|------|------|
| \( H < 1.5 \) AND \( C_3 > 0.3 \) | 낮은 엔트로피 + 높은 집중도<br/>→ 소수 토큰에 집중된 쿼리 | 🎯 영역별 |
| 그 외 | 높은 엔트로피 또는 낮은 집중도<br/>→ 분산되거나 복잡한 쿼리 | 🌐 전역적 |

---

## 4️⃣ 쿼리 재구성 (Species-Specific 선택 시)

### Top-K 토큰 선택

\[
T_{\text{key}} = \{k \mid w_k' \geq \theta_w \text{ and } k \in C\}
\]

\[
T_{\text{key}}^{\text{top}} = \text{top-}K(T_{\text{key}}, \text{by } w_k')
\]

- \( \theta_w = 0.05 \) (최소 토큰 가중치)
- \( K = 5 \) (최대 토큰 개수)

### 재구성된 쿼리

원문 순서 유지:

\[
q' = \text{concat}(\{t_k \mid k \in T_{\text{key}}^{\text{top}} \text{ sorted by position}\})
\]

**예시**:
```
Original:  "What color is the flower in the garden?"
Weights:   color=0.17, flower=0.17, garden=0.12, ...
Top-5:     [color, flower, garden, is, What]
Sorted:    [What, color, is, flower, garden]
Result:    "What color is flower garden"
```

---

## 5️⃣ 최종 검색 전략

\[
\text{Search}(q, D) = 
\begin{cases}
\text{Search}_{\text{global}}(q, D_{\text{all}}) & \text{if Strategy}(q) = \text{Global} \\
\text{Search}_{\text{species}}(q', D_s) & \text{if Strategy}(q) = \text{Species-Specific}
\end{cases}
\]

여기서:
- \( q' \): 재구성된 쿼리
- \( D_{\text{all}} \): 전체 이미지 데이터베이스
- \( D_s \): 쿼리와 관련된 species/category의 이미지 subset

---

## 📊 수식 요약

### 핵심 수식

```math
H(w) = -∑ wᵢ log(wᵢ)                    # Entropy
C₃ = ∑ᵢ₌₁³ w₍ᵢ₎                         # Top-3 concentration

Strategy = {
  Species-Specific  if H < 1.5 AND C₃ > 0.3
  Global            otherwise
}
```

### 파라미터 튜닝

| 파라미터 | 기호 | 기본값 | 효과 |
|---------|------|--------|------|
| Entropy threshold | \(\theta_H\) | 1.5 | 낮추면 영역별 검색 증가 |
| Concentration threshold | \(\theta_C\) | 0.3 | 낮추면 영역별 검색 증가 |
| Top-K tokens | \(K\) | 5 | 재구성 쿼리 길이 |
| Min token weight | \(\theta_w\) | 0.05 | 중요 토큰 필터 |
| Top layers | \(L'\) | 4 | Attention 추출 깊이 |

---

## 🎯 예제 계산

### 쿼리: "What color is the flower?"

**Step 1**: CLIP Attention
```
Tokens:  [What, color, is, the, flower, ?]
Weights: [0.08, 0.17, 0.08, 0.08, 0.17, 0.08] (normalized)
Content: [color, flower]
```

**Step 2**: 메트릭
```
H = -(0.17·log(0.17) + 0.17·log(0.17)) = 0.597
C₃ = 0.17 + 0.17 = 0.333
```

**Step 3**: 전략
```
H = 0.597 < 1.5 ✓
C₃ = 0.333 > 0.3 ✓
→ Species-Specific 선택
```

**Step 4**: 재구성
```
Top-5: [color, flower]
q' = "color flower"
```

---

## 🔍 수학적 직관

1. **Entropy가 낮다** = 특정 키워드에 집중
   - 예: "red rose" → 2개 토큰에 집중
   
2. **Concentration이 높다** = 상위 3개가 대부분의 attention
   - 예: top-3가 전체의 80% 차지
   
3. **둘 다 만족** = Focused Query → 영역별 검색이 효율적
   - 특정 category/species 내에서만 검색하면 충분
   
4. **하나라도 불만족** = Broad Query → 전역 검색 필요
   - 여러 concept/object가 관련 → 전체에서 검색

---

**구현**: `src/adaptive_retrieval_strategy.py`

