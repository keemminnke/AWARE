"""
Visual-RAG Retrieval System Evaluation Script
세 가지 Dense Retriever 모델을 평가하고 결과를 생성합니다.
"""

import os
import sys
import json
import time
import argparse
from typing import List, Dict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append("src")

from retrieval_system import RetrievalSystem
from evaluation_metrics import RetrievalEvaluator, create_evaluation_report


def main():
    parser = argparse.ArgumentParser(
        description="Visual-RAG Retrieval System Evaluation"
    )
    parser.add_argument(
        "--data_path", type=str, default="data", help="Path to data directory"
    )
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=["CLIP"],
        choices=["CLIP", "BGE", "VLM2Vec"],
        help="Retrievers to evaluate",
    )
    parser.add_argument(
        "--k_values",
        nargs="+",
        type=int,
        default=[1, 5, 10, 20, 30],
        help="K values for evaluation",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for embedding extraction"
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device to use (auto, cpu, cuda)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results", help="Output directory for results"
    )

    args = parser.parse_args()

    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    # Check CUDA availability
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize retrieval system
    print("Initializing Visual-RAG Retrieval System...")
    retrieval_system = RetrievalSystem(data_path=args.data_path, device=device)

    # Load data
    print("Loading dataset...")
    queries = retrieval_system.load_data()
    print(f"Loaded {len(queries)} queries")

    # Initialize retrievers
    print("Initializing retriever models...")
    retrieval_system.initialize_retrievers()

    # Process each retriever
    all_results = {}

    for retriever_name in args.retrievers:
        print(f"\n{'='*50}")
        print(f"Processing {retriever_name}")
        print(f"{'='*50}")

        try:
            # Extract image embeddings
            print(f"Extracting image embeddings with {retriever_name}...")
            start_time = time.time()
            retrieval_system.extract_image_embeddings(
                retriever_name, batch_size=args.batch_size
            )
            embedding_time = time.time() - start_time
            print(f"Embedding extraction completed in {embedding_time:.2f} seconds")

            # Build FAISS index
            print(f"Building FAISS index for {retriever_name}...")
            start_time = time.time()
            retrieval_system.build_faiss_index(retriever_name)
            indexing_time = time.time() - start_time
            print(f"Indexing completed in {indexing_time:.2f} seconds")

            # Evaluate retrieval performance
            print(f"Evaluating {retriever_name}...")
            start_time = time.time()
            evaluator = RetrievalEvaluator()
            results = evaluator.evaluate_within_species(
                retrieval_system, retriever_name, args.k_values
            )
            evaluation_time = time.time() - start_time
            print(f"Evaluation completed in {evaluation_time:.2f} seconds")

            # Store results
            all_results[retriever_name] = {
                "metrics": results,
                "timing": {
                    "embedding_time": embedding_time,
                    "indexing_time": indexing_time,
                    "evaluation_time": evaluation_time,
                },
            }

            # Print results
            evaluator.print_evaluation_results(results, retriever_name)

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            all_results[retriever_name] = {"error": str(e)}

    # Save results
    print(f"\nSaving results to {args.output_dir}...")

    # Save detailed results
    with open(os.path.join(args.output_dir, "detailed_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Create summary table
    create_summary_table(all_results, args.output_dir)

    # Create visualizations
    create_visualizations(all_results, args.output_dir, args.k_values)

    print(f"\nEvaluation completed! Results saved to {args.output_dir}")


def create_summary_table(all_results: Dict, output_dir: str):
    """Create a summary table of results"""

    summary_data = []

    for retriever_name, results in all_results.items():
        if "error" in results:
            continue

        metrics = results["metrics"]
        timing = results["timing"]

        row = {
            "Retriever": retriever_name,
            "Recall@1": f"{metrics.get('recall@1', 0):.4f}",
            "Recall@5": f"{metrics.get('recall@5', 0):.4f}",
            "Recall@10": f"{metrics.get('recall@10', 0):.4f}",
            "NDCG@1": f"{metrics.get('ndcg@1', 0):.4f}",
            "NDCG@5": f"{metrics.get('ndcg@5', 0):.4f}",
            "NDCG@10": f"{metrics.get('ndcg@10', 0):.4f}",
            "Hit@1": f"{metrics.get('hit@1', 0):.4f}",
            "Hit@5": f"{metrics.get('hit@5', 0):.4f}",
            "Hit@10": f"{metrics.get('hit@10', 0):.4f}",
            "Embedding Time (s)": f"{timing['embedding_time']:.2f}",
            "Indexing Time (s)": f"{timing['indexing_time']:.2f}",
            "Evaluation Time (s)": f"{timing['evaluation_time']:.2f}",
        }
        summary_data.append(row)

    # Save as JSON
    with open(os.path.join(output_dir, "summary_table.json"), "w") as f:
        json.dump(summary_data, f, indent=2)

    # Save as CSV
    import pandas as pd

    df = pd.DataFrame(summary_data)
    df.to_csv(os.path.join(output_dir, "summary_table.csv"), index=False)

    print("Summary table created!")


def create_visualizations(all_results: Dict, output_dir: str, k_values: List[int]):
    """Create visualization plots"""

    plt.style.use("seaborn-v0_8")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Visual-RAG Retrieval System Evaluation Results", fontsize=16)

    # Prepare data
    retrievers = []
    recall_data = {k: [] for k in k_values}
    ndcg_data = {k: [] for k in k_values}
    hit_data = {k: [] for k in k_values}

    for retriever_name, results in all_results.items():
        if "error" in results:
            continue

        retrievers.append(retriever_name)
        metrics = results["metrics"]

        for k in k_values:
            recall_data[k].append(metrics.get(f"recall@{k}", 0))
            ndcg_data[k].append(metrics.get(f"ndcg@{k}", 0))
            hit_data[k].append(metrics.get(f"hit@{k}", 0))

    # Plot 1: Recall@k
    ax1 = axes[0, 0]
    for k in k_values:
        ax1.plot(retrievers, recall_data[k], marker="o", label=f"Recall@{k}")
    ax1.set_title("Recall@k Comparison")
    ax1.set_ylabel("Recall")
    ax1.set_xlabel("Retriever")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: NDCG@k
    ax2 = axes[0, 1]
    for k in k_values:
        ax2.plot(retrievers, ndcg_data[k], marker="s", label=f"NDCG@{k}")
    ax2.set_title("NDCG@k Comparison")
    ax2.set_ylabel("NDCG")
    ax2.set_xlabel("Retriever")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Hit@k
    ax3 = axes[1, 0]
    for k in k_values:
        ax3.plot(retrievers, hit_data[k], marker="^", label=f"Hit@{k}")
    ax3.set_title("Hit@k Comparison")
    ax3.set_ylabel("Hit Rate")
    ax3.set_xlabel("Retriever")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Performance by K (for best retriever)
    ax4 = axes[1, 1]
    if retrievers:
        best_retriever = retrievers[0]  # Use first available
        if best_retriever in all_results and "error" not in all_results[best_retriever]:
            metrics = all_results[best_retriever]["metrics"]
            recall_scores = [metrics.get(f"recall@{k}", 0) for k in k_values]
            ndcg_scores = [metrics.get(f"ndcg@{k}", 0) for k in k_values]
            hit_scores = [metrics.get(f"hit@{k}", 0) for k in k_values]

            ax4.plot(k_values, recall_scores, marker="o", label="Recall@k")
            ax4.plot(k_values, ndcg_scores, marker="s", label="NDCG@k")
            ax4.plot(k_values, hit_scores, marker="^", label="Hit@k")
            ax4.set_title(f"Performance by K ({best_retriever})")
            ax4.set_xlabel("K")
            ax4.set_ylabel("Score")
            ax4.legend()
            ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "evaluation_plots.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()

    print("Visualizations created!")


if __name__ == "__main__":
    import torch

    main()
