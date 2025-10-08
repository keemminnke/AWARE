
구현중...


```
├── 📁 data/ 
│   ├── 📁 train/ 
│   │   ├── 📁 00005_Animalia_..._riversi/
│   │   ├── ├── 🖼️ 004e563d-1aff-438d-b306-25497f7be650.jpg
│   │   ├── ├── ...
├── 📁 src/
│   ├── 🐍 embedding.py             : CLIP기반 사전 임베딩/FAISS index 계산 & 저장 ("BGE", "VLM2Vec" 기반 임베딩/index 계산 필요)
│   ├── 🐍 evaluation_metrics.py    : 평가 함수 구현 완료 (recall, ndcg, hit, hit_count @1,5,10,20,30)
│   ├── 🐍 examples.py              : CLIP 평가 1차 완료 / `run_rag_experiments()` 함수는 테스트 필요 ("BGE", "VLM2Vec" 기반 임베딩/index 계산 필요)
│   ├── 🐍 mllm.py                  : 답변 생성(Qwen2.5-VL-7B-Instruct 모델)/평가 함수 (평가 함수는 구현중)
│   └── 🐍 retrieval_system.py      : 추론 코드 1차 완료 (RAG-CLIP, Gen-Qwen2.5-VL-7B-Instruct 모델 사용)
├── 🚫 .gitignore
├── 🐍 main.py
├── 📖 readme.md
└── 📄 requirements.txt
```
 
1. `python src/embedding.py` CLIP 기반 사전 임베딩 & FAISS index 계산 및 저장
2. `python src/retrieval_system.py` 추론 코드 (CLIP기반 RAG + 답변 생성까지)
3. `python src/examples.py` CLIP 기반 RAG 평가 코드 

<!-- pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121 -->
<!-- pip install --upgrade torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128 -->
<!-- pip install --upgrade transformers -->