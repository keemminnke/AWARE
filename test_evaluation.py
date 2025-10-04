"""
Quick test evaluation for Visual-RAG Retrieval System
작은 샘플로 빠르게 테스트합니다.
"""

import os
import json
import time

from src.retrieval_system import RetrievalSystem
from src.evaluation_metrics import RetrievalEvaluator


def quick_evaluation():
    """Quick evaluation with a small sample"""

    print("Quick Visual-RAG Retrieval System Evaluation")
    print("=" * 50)

    # Initialize system
    print("1. Initializing retrieval system...")
    retrieval_system = RetrievalSystem(data_path="data", device="cpu")

    # Load data
    print("2. Loading dataset...")
    queries = retrieval_system.load_data()
    print(f"   Loaded {len(queries)} queries")

    # Use only first 5 queries for quick test
    retrieval_system.queries = queries[:5]
    print(f"   Using first {len(retrieval_system.queries)} queries for quick test")

    # Initialize CLIP only
    print("3. Initializing CLIP retriever...")
    retrieval_system.initialize_retrievers()

    # Extract embeddings for first 5 queries
    print("4. Extracting image embeddings...")
    start_time = time.time()
    retrieval_system.extract_image_embeddings("CLIP", batch_size=16)
    embedding_time = time.time() - start_time
    print(f"   Embedding extraction completed in {embedding_time:.2f} seconds")

    # Build FAISS index
    print("5. Building FAISS index...")
    start_time = time.time()
    retrieval_system.build_faiss_index("CLIP")
    indexing_time = time.time() - start_time
    print(f"   Indexing completed in {indexing_time:.2f} seconds")

    # Evaluate
    print("6. Evaluating retrieval performance...")
    start_time = time.time()
    evaluator = RetrievalEvaluator()
    results = evaluator.evaluate_within_species(retrieval_system, "CLIP", [1, 5, 10])
    evaluation_time = time.time() - start_time
    print(f"   Evaluation completed in {evaluation_time:.2f} seconds")

    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)

    evaluator.print_evaluation_results(results, "CLIP")

    # Save results
    os.makedirs("quick_results", exist_ok=True)
    with open("quick_results/clip_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to quick_results/clip_results.json")

    # Print timing summary
    print(f"\nTiming Summary:")
    print(f"  Embedding extraction: {embedding_time:.2f}s")
    print(f"  Indexing: {indexing_time:.2f}s")
    print(f"  Evaluation: {evaluation_time:.2f}s")
    print(f"  Total: {embedding_time + indexing_time + evaluation_time:.2f}s")

    return results


if __name__ == "__main__":
    results = quick_evaluation()
    print("\n🎉 Quick evaluation completed!")
