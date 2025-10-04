# Visual-RAG 논문 구현

"Visual-RAG: Benchmarking Text-to-Image Retrieval Augmented Generation for Visual Knowledge Intensive Queries" 논문 구현을 제공합니다.

## 🎯 구현된 기능

### 1. 데이터 로딩 및 전처리
- **VisualRAGDataset**: JSONL 형식의 벤치마크 데이터 로딩
- **종별 코퍼스 관리**: 각 종(species)별 이미지 서브 코퍼스 구성
- **이미지 메타데이터**: 단서 이미지(clue)와 방해 이미지(non-clue) 라벨링

### 2. 임베딩 및 검색 시스템
- **CLIP 기반 임베딩**: 텍스트-이미지 임베딩 생성
- **FAISS 인덱싱**: 효율적인 유사도 검색을 위한 인덱스 구축
- **종별 검색 제한**: 논문의 설정에 맞는 종별 하위 코퍼스 검색

### 3. MLLM 통합 시스템
- **다양한 MLLM 지원**: Qwen2-VL, LLaVA, InternVL 등
- **프롬프트 템플릿**: 논문의 프롬프트 설정 재현
- **멀티모달 추론**: 텍스트와 이미지를 함께 처리

### 4. 평가 시스템
- **검색 메트릭**: Recall@K, Precision@K, NDCG@K, Hit@K
- **LLM-as-Judge**: 자동 답변 평가 시스템
- **gCUE 메트릭**: 논문의 핵심 메트릭 구현

### 5. 실험 설정
- **베이스라인 실험**: Zero-shot, GT Clue, Non-clue
- **Top-K RAG**: 검색된 상위 k개 이미지 활용
- **1-in-K 실험**: 단서와 방해 이미지 혼합 실험
- **gCUE 계산**: 단서 활용 효율성 및 강건성 측정

## 🚀 빠른 시작

### 1. 환경 설정
```bash
# 저장소 클론
git clone <repository-url>
cd MDRAG

# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate  # Windows

# 패키지 설치
pip install -r requirements.txt
```

### 2. 데모 실행
```bash
# 데모 스크립트 실행
python scripts/visual_rag_demo.py
```

### 3. 전체 실험 실행
```bash
# 데이터 준비 (JSONL 파일 필요)
python main.py --jsonl data/v2_anno.jsonl --img-root /path/to/images --full --num-queries 100
```

## 📁 프로젝트 구조

```
MDRAG/
├── src/                          # 핵심 구현 모듈
│   ├── __init__.py              # 패키지 초기화
│   ├── data_loader.py           # 데이터 로딩 및 전처리
│   ├── embedding_system.py      # CLIP 임베딩 및 FAISS 검색
│   ├── mllm_system.py           # MLLM 통합 시스템
│   ├── evaluation_system.py     # 평가 메트릭 및 LLM-as-Judge
│   ├── experiment_runner.py     # 실험 실행 및 관리
│   └── utils.py                 # 공통 유틸리티
├── scripts/                      # 실행 스크립트
│   ├── visual_rag_demo.py       # 데모 스크립트
│   └── ...                      # 기존 스크립트들
├── main.py                      # 메인 실행 스크립트
├── config.json                  # 설정 파일
├── requirements.txt             # 패키지 의존성
└── README_IMPLEMENTATION.md     # 이 파일
```

## 🔧 사용법

### 1. 데이터 준비
```python
from src import create_sample_data, load_visual_rag_data

# 샘플 데이터 생성 (테스트용)
create_sample_data("data/sample.jsonl", num_samples=100)

# 데이터 로더 생성
data_loader = load_visual_rag_data("data/sample.jsonl", img_root="/path/to/images")
```

### 2. 인덱스 구축
```python
from src import CLIPEmbeddingSystem, build_visual_rag_index

# 임베딩 시스템 생성
embedding_system = CLIPEmbeddingSystem("openai/clip-vit-large-patch14-336")

# 인덱스 구축
build_visual_rag_index(
    image_paths=all_image_paths,
    species_info=species_info,
    embedding_system=embedding_system,
    index_path="index.faiss",
    metadata_path="metadata.json"
)
```

### 3. 검색 시스템 사용
```python
from src import load_visual_rag_retriever

# 검색기 로드
retriever = load_visual_rag_retriever(
    model_name="openai/clip-vit-large-patch14-336",
    index_path="index.faiss",
    metadata_path="metadata.json"
)

# 검색 수행
results = retriever.retrieve("Does this bird have red feathers?", k=10)
```

### 4. MLLM 시스템 사용
```python
from src import MLLMFactory, VisualRAGSystem

# MLLM 생성
mllm = MLLMFactory.create_mllm("Qwen/Qwen2-VL-2B-Instruct")

# Visual-RAG 시스템 구성
rag_system = VisualRAGSystem(retriever, mllm, k=5)

# 질문 답변
result = rag_system.answer_question("What color is this bird?", species="Cardinal")
```

### 5. 평가 시스템 사용
```python
from src import VisualRAGEvaluator

# 평가 시스템 생성
evaluator = VisualRAGEvaluator()

# 검색 성능 평가
retrieval_metrics = evaluator.evaluate_retrieval(query_results, ground_truth)

# 생성 성능 평가
generation_metrics = evaluator.evaluate_generation(questions, answers, ground_truth)
```

## 🧪 실험 실행

### 1. 베이스라인 실험
```bash
python main.py --jsonl data.jsonl --baseline --num-queries 100
```

### 2. Top-K RAG 실험
```bash
python main.py --jsonl data.jsonl --top-k --k-values "1,3,5,10,20"
```

### 3. 1-in-K 실험
```bash
python main.py --jsonl data.jsonl --one-in-k --k-values "1,3,5,10,20"
```

### 4. 전체 실험
```bash
python main.py --jsonl data.jsonl --full --num-queries 100 --k-values "1,3,5,7,10,15,20"
```

## 📊 결과 분석

### 1. 검색 메트릭
- **Recall@K**: 관련 이미지가 상위 k개에 포함된 비율
- **Precision@K**: 상위 k개 중 관련 이미지의 비율
- **NDCG@K**: 정규화된 할인 누적 이득
- **Hit@K**: 상위 k개에 관련 이미지가 있는지 여부

### 2. 생성 메트릭
- **LLM-as-Judge**: 자동 답변 평가 (0-1 점수)
- **정확도**: 전체 쿼리에 대한 평균 정확도

### 3. gCUE 메트릭
- **gCUE(k; λ)**: 단서 활용 효율성
- **Robustness**: 방해물에 대한 강건성

## 🔍 논문 재현

이 구현은 논문의 다음 실험들을 완전히 재현합니다:

1. **Baseline Experiments**
   - Zero-shot: 이미지 없이 텍스트만으로 답변
   - GT Clue: 정답 단서 이미지 1개 제공
   - Non-clue: 방해 이미지 1개 제공

2. **Top-K Retrieval-Augmented Generation**
   - 검색된 상위 k개 이미지로 답변 생성
   - k 값 변화에 따른 성능 측정

3. **One-in-K Augmented Generation**
   - 1개 단서 + k-1개 방해 이미지 혼합
   - MLLM의 단서 활용 능력 평가

4. **gCUE (generalized Clue Utilization Efficiency)**
   - 단서 활용 효율성 정량화
   - 방해물에 대한 강건성 측정

## 🛠️ 고급 사용법

### 1. 커스텀 MLLM 추가
```python
from src.mllm_system import MLLMAdapter

class CustomMLLMAdapter(MLLMAdapter):
    def load_model(self):
        # 커스텀 모델 로드 로직
        pass
    
    def generate_response(self, question, images, max_length=512):
        # 커스텀 응답 생성 로직
        pass
```

### 2. 커스텀 평가 메트릭
```python
from src.evaluation_system import VisualRAGEvaluator

class CustomEvaluator(VisualRAGEvaluator):
    def custom_metric(self, results):
        # 커스텀 메트릭 계산
        pass
```

### 3. 배치 처리
```python
# 대량 데이터 처리
for batch in data_loader.get_query_dataloader():
    results = rag_system.answer_question_batch(batch)
    # 결과 저장
```

## 📈 성능 최적화

### 1. GPU 활용
```python
# GPU 사용 설정
device = "cuda:0" if torch.cuda.is_available() else "cpu"
embedding_system = CLIPEmbeddingSystem(device=device)
```

### 2. 배치 처리
```python
# 큰 배치 크기로 임베딩 생성
embedding_system = CLIPEmbeddingSystem(batch_size=128)
```

### 3. 인덱스 캐싱
```python
# 인덱스 미리 구축 및 저장
build_visual_rag_index(...)
# 나중에 로드
retriever = load_visual_rag_retriever(...)
```

## 🐛 문제 해결

### 1. 메모리 부족
- 배치 크기 줄이기: `batch_size=16`
- 모델 정밀도 낮추기: `torch_dtype=torch.float16`

### 2. 모델 로드 실패
- Hugging Face 토큰 설정
- 인터넷 연결 확인
- 모델 이름 검증

### 3. 인덱스 구축 실패
- 이미지 경로 확인
- 메모리 사용량 모니터링
- FAISS 버전 호환성 확인

## 📚 참고 자료

- [원 논문](https://arxiv.org/abs/2406.12318)
- [Visual-RAG 벤치마크](https://github.com/visual-rag/visual-rag)
- [CLIP 모델](https://huggingface.co/openai/clip-vit-large-patch14-336)
- [FAISS 문서](https://faiss.ai/)

## 📄 라이선스

이 프로젝트는 연구 목적으로 제공되며, 원 논문의 라이선스 조건을 따릅니다.
