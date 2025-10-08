
구현중...

1. `src/embedding.py` 파일로 사전 임베딩/FAISS index 계산 & 저장
2. `src/examples.py` CLIP 평가 1차 완료
    - `run_rag_experiments()` 함수 테스트 필요
3. `src/retrieval_system.py` 추론코드 1차 완료 (CLIP, Qwen2.5-VL-7B-Instruct 사용)

<!-- pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121 -->
<!-- pip install --upgrade torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128 -->
<!-- pip install --upgrade transformers -->