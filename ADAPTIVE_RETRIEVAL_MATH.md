# 🧮 RIND 기반 Adaptive Retrieval 수학 공식

## 전체 프로세스

```
입력 쿼리 q → CLIP Attention 분석 → RIND 점수 계산 → θ 기반 전략 결정 → Weighted Embedding
```

**핵심**: θ 단일 파라미터로 전략 결정 + 토큰 선택

---

## 1. CLIP Attention 가중치 계산

### 마지막 레이어 Attention

\[
\bar{\mathbf{A}} = \frac{1}{H} \sum_{h=1}^{H} \mathbf{A}^{(L)}_{h}
\]

- \(L\): 마지막 레이어만 사용 (성능 동일, 계산량 감소)

### 토큰별 Attention Mass

\[
w_i = \sum_{j=1}^{T} \bar{A}_{j,i}
\]

### 정규화

\[
w_i' = \frac{w_i}{\sum_{j} w_j}, \quad \sum_{i} w_i' = 1
\]

---

## 2. RIND 점수 계산 (논문식)

\[
\boxed{S_{\text{RIND}}(t_i) = H_i \times a_{\max}(i) \times s_i}
\]

### 각 요소

**Uncertainty (Hi)**:
\[
H_i = -(w_i \log w_i + (1-w_i) \log(1-w_i))
\]

**Significance (amax)**:
\[
a_{\max}(i) = w_i'
\]

**Semantic Contribution (si)**:
\[
s_i = 
\begin{cases}
1 & \text{if NOUN/VERB/ADJ/PROPN/NUM and not stopword} \\
0 & \text{otherwise}
\end{cases}
\]

---

## 3. θ 기반 전략 결정

### Any-Token Trigger

\[
\boxed{\text{Strategy} = 
\begin{cases}
\text{Weighted} & \text{if } \max_i S_{\text{RIND}}(t_i) \geq \theta \\
\text{Global} & \text{otherwise}
\end{cases}}
\]

### 토큰 선택 (동일한 θ)

\[
\boxed{T_{\text{key}} = \{i \mid S_{\text{RIND}}(t_i) \geq \theta\}}
\]

---

## 4. Weighted Embedding

### Base Embedding (EOS)

\[
\mathbf{q}_{\text{base}} = \mathbf{h}_{\text{EOS}} \mathbf{W}_{\text{proj}}
\]

### Weighted Pooling

가중치 설정 (비선택 토큰은 0):
\[
\alpha_i = 
\begin{cases}
\beta & \text{if } i \in T_{\text{key}} \\
0 & \text{otherwise}
\end{cases}
\]

정규화:
\[
\alpha_i' = \frac{\alpha_i}{\sum_{j} \alpha_j}
\]

Weighted embedding:
\[
\mathbf{q}_{\text{weighted}} = \left(\sum_{i=1}^{T} \alpha_i' \cdot \mathbf{h}_i\right) \mathbf{W}_{\text{proj}}
\]

### Residual Blending

\[
\boxed{\mathbf{q}_{\text{final}} = (1 - \gamma) \cdot \mathbf{q}_{\text{base}} + \gamma \cdot \mathbf{q}_{\text{weighted}}}
\]

---

## 5. 수식 요약

```python
# RIND 점수 (논문식 고정)
Hi = -(wi * log(wi) + (1-wi) * log(1-wi))
amax = wi
si = 1 if (content and not stopword) else 0
S_RIND = Hi * amax * si

# θ 기반 결정 (단일 파라미터)
strategy = "weighted" if max(S_RIND) >= θ else "global"
T_key = {i | S_RIND(i) >= θ}

# 가중치 적용
α[i] = β if i ∈ T_key else 0
α'[i] = α[i] / sum(α)

# Weighted embedding + blending
q_weighted = (∑ α'[i] · h[i]) @ W_proj
q_final = (1-γ) · q_base + γ · q_weighted
```

---

## 6. 파라미터

| 파라미터 | 기호 | 기본값 | 설명 |
|---------|------|--------|------|
| **θ (RIND threshold)** | θ | **0.0387** | 전략 결정 + 토큰 선택 (핵심) |
| Boost factor | β | 1.5 | 중요 토큰 강조 배율 (max 3.0) |
| Blend alpha | γ | 0.2 | Base-weighted 블렌딩 비율 |
| Attention layers | - | 1 | 마지막 레이어만 사용 |
| Max key tokens | - | 5 | 최대 키워드 개수 (안전장치) |

**핵심**: θ 하나만 튜닝!

---

## 7. 예제

**쿼리**: "What color is the flower?"

**RIND 점수**:
```
token   | w_i  | H_i  | amax | s_i | S_RIND
--------|------|------|------|-----|--------
color   | 0.17 | 0.59 | 0.17 | 1   | 0.100 ✓
flower  | 0.17 | 0.59 | 0.17 | 1   | 0.100 ✓
(others)| 0.08 | 0.36 | 0.08 | 0   | 0.000

max(S_RIND) = 0.100 > θ(0.0387) → Weighted strategy
T_key = {color, flower}
```

**가중치 적용**:
```
α = [0, 0, 1.5, 1.5, 0, 0, 1.5, 1.5, 0, 0]  # 선택 토큰만
α' = [0, 0, 0.25, 0.25, 0, 0, 0.25, 0.25, 0, 0]  # 정규화

q_final = 0.8·q_base + 0.2·q_weighted
```

---

## 8. 실험 결과

### MSCOCO Karpathy Test (100 queries)

| 방법 | Recall@1 | MRR | Weighted 비율 | Latency |
|------|----------|-----|--------------|---------|
| Baseline | 49.0% | 0.5975 | 0% | 10.0 ms |
| **θ-RIND** | **50.0%** | **0.6011** | 32% | 31.4 ms |

**개선**: Recall@1 +1.0%p, MRR +0.6%

---

## 9. θ 조정 가이드

| θ | Weighted 비율 | 특성 |
|---|--------------|------|
| 0.02 | ~50% | 적극적 |
| 0.025 | ~40% | 약간 적극적 |
| **0.0387** | **32%** | **최적 (권장)** |
| 0.045 | ~25% | 보수적 |
| 0.05 | ~20% | 매우 보수적 |

**권장 범위**: 25-35% weighted

---

## 10. 사용법

### 기본 사용

```bash
# Adaptive (θ=0.0387, 최적화됨)
python main.py --dataset mscoco --use_adaptive

# Baseline (비교용)
python main.py --dataset mscoco
```

### θ 조정

```bash
# 보수적 (weighted 20%)
python main.py --dataset mscoco --use_adaptive --rind_threshold 0.05

# 적극적 (weighted 50%)
python main.py --dataset mscoco --use_adaptive --rind_threshold 0.02
```

---

## 구현 파일

- `src/adaptive_retrieval_strategy.py`: RIND 점수 계산
- `src/adaptive_retrieval.py`: 전략 실행
- `src/retrieval.py`: Weighted embedding
- `main.py`: CLI 인터페이스

---

**버전**: θ-RIND v1.0 (논문식)  
**작성일**: 2025-01-23
