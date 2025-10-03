# VISUAL-RAG Reproduction (Inference-Only)

Minimal skeleton to reproduce the VISUAL-RAG evaluation *without* any fine-tuning.

## What this repo gives you
- **Dense retriever** with CLIP / FAISS (IndexFlatIP + L2-normalized cosine similarity).
- **Species-specific retrieval** (restrict search to the species sub-corpus).
- **Retriever metrics**: Recall@k, NDCG@k, Hit@k, HitCount@k.
- **RAG eval settings**: Zero-shot / GT-clue / Non-clue / Top-k / 1-in-k (with gCUE).
- No training, **inference only** (you plug in your MLLM adapter).

## Install
```bash
# Python 3.10+ recommended
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # or cpu wheels
pip install faiss-cpu pillow numpy tqdm pyyaml transformers>=4.43.0
```

> Note: You will also need the specific MLLM libraries:
> - Qwen2-VL (via `transformers>=4.43`): `Qwen/Qwen2-VL-2B-Instruct`
> - LLaVA-OneVision: see their repo (uses `llava` package).  
> Provide your adapter under `scripts/mllm_adapters.py` (see stub).

## Data Format (JSONL)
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

## Typical Workflow
1) **Build image index** (CLIP embeddings + FAISS):
```bash
python scripts/build_index.py   --jsonl path/to/v2_anno.jsonl   --img-root /path/to/images/root   --index path/to/artifacts/index.faiss   --emb path/to/artifacts/img_embeds.npy   --meta path/to/artifacts/img_meta.json
```
2) **Run retrieval + metrics** (species-restricted):
```bash
python scripts/retrieval_eval.py   --jsonl path/to/v2_anno.jsonl   --index path/to/artifacts/index.faiss   --emb path/to/artifacts/img_embeds.npy   --meta path/to/artifacts/img_meta.json   --topk 30   --out path/to/artifacts/retrieval_topk30.jsonl
```
3) **RAG generation & accuracy + gCUE**:
```bash
python scripts/rag_eval.py   --jsonl path/to/v2_anno.jsonl   --retr path/to/artifacts/retrieval_topk30.jsonl   --meta path/to/artifacts/img_meta.json   --mllm qwen2vl-2b-instruct   --device cuda:0   --k-list 1,5,10,30   --runs 5
```
- Implement your model in `scripts/mllm_adapters.py`. We include a stub for Qwen2-VL and a mock adapter.
- Accuracy uses **normalized string exact-match** against any of `answers`. You can swap in **LLM-as-Judge** in `scripts/judge.py`.

## Notes
- FAISS index uses **IndexFlatIP** + **L2-normalized** embeddings → cosine similarity.
- Retrieval is **species-restricted** (per query), matching the paper’s setup of per-species sub-corpus.
- **gCUE** per Eq: `gCUE = (A_k - B(λ)) / (A_GT - B(λ))`, `B(λ)=λ A_Z + (1-λ) A_NC`, default `λ=0.5`.
- No fine-tuning anywhere—this mirrors the paper’s inference-only analysis.
