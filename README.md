# AWARE: Adaptive Retrieval System with Attention-Concentration Entropy

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)]() [![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)]() [![License](https://img.shields.io/badge/License-MIT-green)]()

**AWARE** (Adaptive Weighted Attention-based REtrieval) is a novel retrieval system that dynamically selects between global and weighted search strategies using CLIP attention mechanisms. It implements the **ACE** (Attention-Concentration Entropy) router to analyze query complexity and optimize retrieval performance.

## 🌟 Key Features

- **ACE Router**: Automatic strategy selection based on attention analysis
  - **Global Strategy**: Standard CLIP embedding for all tokens
  - **Weighted Strategy**: Emphasized embedding for important tokens
- **QFS-A (Query Formulation from Self-Attention)**: Token-level query reformulation
- **BLIP Re-ranking**: Optional re-ranking with BLIP ITM+ITC scores
- **FAISS-based Search**: Fast retrieval over 155K+ images
- **Real-time Evaluation**: Automatic Recall@k, NDCG@k, MRR calculation

## 📖 Method Overview

### ACE (Attention-Concentration Entropy) Router

ACE computes per-token routing scores combining three signals:

```
S_ACE(t_i) = c_i · u_i · s_i
```

Where:
- **c_i**: Concentration (forward attention mass)
- **u_i**: Uncertainty (binary entropy of concentration)
- **s_i**: Semantic contribution (concreteness score)

**Decision Rule:**
```python
K = {i | S_ACE(t_i) ≥ θ}
Use Weighted if 1 ≤ |K| ≤ K_max, else Global
```

### QFS-A (Query Formulation from Self-Attention)

For key tokens in set K, QFS-A constructs a weighted query:

```
q_final = normalize((1-γ)q_base + γq_weighted)
```

Where:
- **q_base**: Standard EOS-pooled embedding
- **q_weighted**: Weighted pooling over key tokens with boost factor β
- **γ**: Blending weight (0=base only, 1=weighted only)

### Re-Ranking (Optional)

BLIP cross-encoder scores:
```
S(x) = λ·p_ITM(x) + (1-λ)·s_ITC(x)
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/AWARE.git
cd AWARE

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### Basic Usage

```bash
# Standard mode (CLIP baseline)
python main.py --dataset mscoco --max_queries 100

# Adaptive mode (AWARE with ACE)
python main.py --dataset mscoco --use_adaptive --max_queries 100

# With BLIP re-ranking
python main.py --dataset mscoco --use_adaptive --search_mode clip_blip --max_queries 100

# Full test on all queries
python main.py --dataset mscoco --use_adaptive --max_queries -1
```

### GPU Batch Mode (Faster)

```bash
# Batch processing with 128 queries per batch
python main.py --dataset mscoco --use_adaptive --batch_size 128 --max_queries -1

# With FP16 for memory efficiency
python main.py --dataset flickr --use_adaptive --use_fp16 --batch_size 64 --max_queries -1
```

## 📊 Datasets

The system supports two datasets:

- **MSCOCO 2014 (Karpathy split)**: 123,287 images (test split: 5,000 queries)
- **Flickr 1K Test**: 1,000 images (1,000 queries)

**Total**: 155,071 unique images with pre-computed CLIP embeddings

### Data Structure

```
data/
├── anno.json                          # Image-caption annotations
├── clip_global_image_embeddings.npy   # CLIP ViT-L/14 embeddings (768-dim)
├── clip_global_image_paths.json       # Image paths
└── clip_faiss_index.bin               # FAISS index
```

## ⚙️ Configuration

### ACE Parameters

| Parameter | Description | Default | Paper Value |
|-----------|-------------|---------|-------------|
| `--ace_threshold` | θ: Routing threshold | 0.0387 | Auto-tuned per dataset |
| `--boost_factor` | β: Token emphasis multiplier (max 3.0) | 1.5 | 2.0 |
| `--blend_alpha` | γ: EOS-weighted blending ratio | 0.2 | 0.3 |

### Search Modes

| Mode | Description |
|------|-------------|
| `clip` | CLIP baseline (default) |
| `blip` | BLIP ITC baseline |
| `clip_blip` | CLIP retrieval + BLIP re-ranking |

### Hyperparameter Tuning

Dataset-specific optimal parameters are automatically applied:

```python
DATASET_OPTIMAL_PARAMS = {
    "mscoco2014_karpathy": {
        "ace_threshold": 0.03,
        "boost_factor": 1.0,
        "blend_alpha": 0.2,
    },
    "flickr_1k_test": {
        "ace_threshold": 0.04,
        "boost_factor": 1.0,
        "blend_alpha": 0.3,
    },
}
```

## 📈 Performance

### Evaluation Metrics

- **Recall@k**: Percentage of queries where ground truth is in top-k
- **NDCG@k**: Normalized Discounted Cumulative Gain
- **MRR**: Mean Reciprocal Rank

### Example Output

```
================================================================================
Final Evaluation Results (Total 5000 queries)
================================================================================

Metric          @1       @5       @10      @20      @30
-----------------------------------------------------------------
Recall          52.30    73.20    81.50    88.40    91.20
NDCG            52.30    64.85    68.42    71.30    72.85

MRR: 0.6124

Strategy Distribution:
  • Global:   2847 queries (56.9%)
  • Weighted: 2153 queries (43.1%)
```

## 🔬 System Architecture

```
Query Input
    ↓
CLIP Text Encoder
    ↓
Attention Analysis (ACE)
    ↓
Strategy Decision
    ├─→ Global: Standard CLIP embedding
    └─→ Weighted: QFS-A query reformulation
        ↓
FAISS Search (cosine similarity)
    ↓
[Optional] BLIP Re-ranking
    ↓
Top-k Results
```

## 📁 Project Structure

```
AWARE/
├── main.py                           # Main entry point
├── README.md                         # This file
├── requirements.txt                  # Python dependencies
├── dataset.bash                      # Dataset download script
│
├── data/
│   ├── anno.json                    # Annotations
│   ├── clip_global_image_embeddings.npy
│   ├── clip_global_image_paths.json
│   ├── clip_faiss_index.bin
│   └── Concreteness_ratings_*.txt  # Word concreteness dataset
│
└── src/
    ├── adaptive_retrieval.py        # Adaptive retrieval system
    ├── adaptive_retrieval_strategy.py # ACE router implementation
    ├── retrieval.py                 # Base retrieval system
    ├── blip.py                      # BLIP re-ranking
    ├── metrics.py                   # Evaluation metrics
    ├── dataset.py                   # Dataset loaders
    └── specificity_scores_auto_b.py # Concreteness scoring
```

## 🧪 Advanced Usage

### Python API

```python
from src.adaptive_retrieval import AdaptiveRetrievalSystem

# Initialize system
system = AdaptiveRetrievalSystem(
    data_path="data",
    ace_threshold=0.03,
    use_fp16=True
)

# Load data and models
system.load_data()
system.initialize_retrievers()
system.load_embeddings_and_paths("CLIP")
system.load_faiss_index("CLIP", "data")

# Perform adaptive search
paths, scores, info = system.adaptive_search(
    retriever_name="CLIP",
    question="a red car on the street",
    query_idx=0,
    k=10,
    use_weighted_query=True,  # Enable ACE
    boost_factor=2.0,
    blend_alpha=0.3
)

print(f"Strategy: {info['strategy']}")  # 'global' or 'weighted'
print(f"Top result: {paths[0]}")
print(f"ACE score: {info['max_ace_score']:.6f}")
```

### Custom Thresholds

```bash
# More aggressive weighted strategy (lower threshold)
python main.py --use_adaptive --ace_threshold 0.02 --boost_factor 2.5

# More conservative (higher threshold)
python main.py --use_adaptive --ace_threshold 0.05 --boost_factor 1.5
```

## 🎯 Tips & Best Practices

1. **First Time**: Start with `python main.py --dataset mscoco --max_queries 10`
2. **GPU Memory**: Use `--use_fp16 --gpu_memory_fraction 0.7` if you encounter OOM errors
3. **Speed**: Enable batch mode with `--batch_size 128` for 2-3x speedup
4. **Debugging**: Use `--verbose` to see detailed attention analysis
5. **Specific Queries**: Test individual queries with `--query_indices 0,100,1000`

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{your_paper,
  title={AWARE: Adaptive Weighted Attention-based REtrieval},
  author={Your Name},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2024}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **CLIP**: OpenAI's Contrastive Language-Image Pre-training
- **BLIP**: Salesforce's Bootstrapping Language-Image Pre-training
- **Brysbaert Concreteness Dataset**: Word concreteness ratings for semantic contribution
- **FAISS**: Facebook AI Similarity Search for efficient retrieval

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions and feedback, please open an issue on GitHub.

---

**Note**: This is research code. For production use, additional optimization and testing are recommended.
