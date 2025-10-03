# VISUAL-RAG 재현 프로젝트 (추론 전용)

VISUAL-RAG 평가를 파인튜닝 없이 재현하기 위한 최소한의 스크립트 모음입니다.

##  주요 기능
- **밀집 검색기**: CLIP / FAISS (IndexFlatIP + L2 정규화 코사인 유사도)
- **종별 검색**: 종별 하위 코퍼스로 검색 제한
- **검색 메트릭**: Recall@k, NDCG@k, Hit@k, HitCount@k
- **RAG 평가 설정**: Zero-shot / GT-clue / Non-clue / Top-k / 1-in-k (gCUE 포함)
- **훈련 없음**: 순수 추론만 (MLLM 어댑터 연결만 하면 됩니다)

##  개선된 기능들
- **강화된 오류 처리**: 상세한 오류 메시지와 로깅 시스템
- **환경 설정 지원**: JSON 설정 파일 및 환경 변수 지원
- **공통 유틸리티**: 중복 코드 제거 및 재사용성 향상
- **자동 디바이스 감지**: CUDA 가용성 자동 감지

##  설치
```bash
# Python 3.10+ 권장
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # 또는 CPU 버전
pip install faiss-cpu pillow numpy tqdm pyyaml transformers>=4.43.0
```

> **참고**: 다음 MLLM 라이브러리도 필요합니다:
> - Qwen2-VL (via `transformers>=4.43`): `Qwen/Qwen2-VL-2B-Instruct`
> - LLaVA-OneVision: 해당 저장소 참조 (`llava` 패키지 사용)
> - `scripts/mllm_adapters.py`에서 어댑터 구현 (예제 제공)

##  설정

### 설정 파일 사용 (권장)
프로젝트 루트에 `config.json` 파일을 생성하여 설정을 관리할 수 있습니다:

```json
{
  "models": {
    "name": "openai/clip-vit-large-patch14-336",
    "device": "auto",
    "batch_size": 64
  },
  "evaluation": {
    "topk": 30,
    "k_list": "1,5,10,30",
    "runs": 5,
    "lambda_": 0.5
  },
  "logging": {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  }
}
```

### 환경 변수 사용
다음 환경 변수를 통해 설정을 지정할 수 있습니다:
- `VISUAL_RAG_MODEL`: CLIP 모델 이름
- `VISUAL_RAG_DEVICE`: 디바이스 (auto, cuda, cpu)
- `VISUAL_RAG_BATCH_SIZE`: 배치 크기
- `VISUAL_RAG_TOPK`: Top-K 개수
- `VISUAL_RAG_K_LIST`: K 값 목록 (쉼표 구분)
- `VISUAL_RAG_RUNS`: GT-clue 반복 횟수
- `VISUAL_RAG_LAMBDA`: gCUE lambda 값
- `VISUAL_RAG_LOG_LEVEL`: 로그 레벨

##  데이터 형식 (JSONL)
Single JSONL (e.g., `v2_anno.jsonl`) where each line is a query:
```json
{
  "question": "Does Scarus ghobban show a blue dorsal fin?",
  "answers": ["yes", "blue dorsal fin present"],
  "species": "Scarus_ghobban",
  "images": [
    {"path": "train/02875_Scarus_ghobban/xxxx.jpg", "label": 1},
    {"path": "train/02875_Scarus_ghobban/yyyy.jpg", "label": 0}
  ]
}
```
- `label`: 1 = **clue** (feature visibly present), 0 = **non-clue** (same species but feature absent).
- Each query references **the species-specific sub-corpus** via `images`.
- You can store absolute or relative paths (set `--img-root` if needed).

##  사용법

### 기본 워크플로우
1. **이미지 인덱스 구축** (CLIP 임베딩 + FAISS):
```bash
python scripts/build_index.py \
    --jsonl path/to/v2_anno.jsonl \
    --img-root /path/to/images/root \
    --index path/to/artifacts/index.faiss \
    --emb path/to/artifacts/img_embeds.npy \
    --meta path/to/artifacts/img_meta.json \
    --device auto \
    --log-level INFO
```

2. **검색 및 메트릭 평가** (종별 제한 적용):
```bash
python scripts/retrieval_eval.py \
    --jsonl path/to/v2_anno.jsonl \
    --index path/to/artifacts/index.faiss \
    --emb path/to/artifacts/img_embeds.npy \
    --meta path/to/artifacts/img_meta.json \
    --topk 30 \
    --out path/to/artifacts/retrieval_topk30.jsonl \
    --device auto \
    --log-level INFO
```

3. **RAG 생성 및 정확도 + gCUE 평가**:
```bash
python scripts/rag_eval.py \
    --jsonl path/to/v2_anno.jsonl \
    --retr path/to/artifacts/retrieval_topk30.jsonl \
    --meta path/to/artifacts/img_meta.json \
    --mllm qwen2vl-2b-instruct \
    --device auto \
    --k-list 1,5,10,30 \
    --runs 5 \
    --log-level INFO
```

### 설정 파일 사용
```bash
# 설정 파일을 통한 실행
export VISUAL_RAG_DEVICE=cuda:0
export VISUAL_RAG_LOG_LEVEL=DEBUG
python scripts/build_index.py --jsonl data.jsonl --index index.faiss --emb embeds.npy --meta meta.json
```

### 고급 기능
- **사용자 정의 모델**: `scripts/mllm_adapters.py`에서 구현
- **정확도 평가**: `judge.py`에서 LLM-as-Judge로 교체 가능
- **커스텀 설정**: `scripts/config.py`에서 설정 관리

## 🔧 주요 모듈 설명

### `utils.py` - 공통 유틸리티
- 파일 I/O, 로깅, 디바이스 감지 등 공통 기능
- 오류 처리 강화로 안정성 향상

### `config.py` - 환경 설정
- JSON 설정 파일 및 환경 변수 지원
- 타입 안전성을 위한 dataclass 사용

### `mllm_adapters.py` - MLLM 어댑터
- 다양한 비전-언어 모델 지원
- 플러그인 아키텍처로 쉽게 확장 가능

### `judge.py` - 평가 함수
- 문자열 정규화 기반 정확도 측정
- LLM-as-Judge로 확장 가능

##  주요 참고사항
- **FAISS 인덱스**: IndexFlatIP + L2 정규화 임베딩 → 코사인 유사도 사용
- **검색 제한**: 쿼리별 종별 하위 코퍼스 검색 (논문 설정과 일치)
- **gCUE 공식**: `gCUE = (A_k - B(λ)) / (A_GT - B(λ))`, `B(λ)=λ A_Z + (1-λ) A_NC`, 기본 `λ=0.5`
- **추론 전용**: 파인튜닝 없이 순수 추론만 수행 (논문의 분석과 동일)

##  기여 및 지원
- **이슈**: 버그 리포트나 기능 요청은 GitHub 이슈로 제출해주세요
- **기여**: 코드 개선, 문서화 개선, 추가 모델 지원 등 언제든 환영합니다
- **인용**: VISUAL-RAG 논문을 인용할 때는 원 논문을 참조해주세요

## 테스트
기본 유틸리티 함수와 설정 모듈에 대한 테스트가 포함되어 있습니다:

```bash
# 유틸리티 함수 테스트
python scripts/test_utils.py

# 설정 모듈 테스트
python scripts/test_config.py

# 모든 테스트 실행
python -m unittest discover scripts/ -v
```

## 📄 라이선스
이 프로젝트는 연구 목적으로 제공되며, 원 논문의 라이선스 조건을 따릅니다.
