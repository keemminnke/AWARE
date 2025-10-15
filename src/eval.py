#!/usr/bin/env python3
# TODO : table3 구현 삭제

import os
import sys
import json
import time
import random
import torch
import faiss
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Dict
from collections import defaultdict

sys.path.append("src")
from mllm import MLLM, LLMAsJudge
from retrieval import RetrievalSystem
from metrics import RetrievalEvaluator, create_evaluation_report


def get_args():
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
        choices=["CLIP"],  # , "BGE", "VLM2Vec"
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
        "--device", type=str, default="auto", help="Device to use (auto, cpu, cuda)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results", help="Output directory for results"
    )
    parser.add_argument(
        "--use_gpu_faiss", action="store_true", help="Use GPU for FAISS if available"
    )
    args = parser.parse_args()

    return args


def main():
    args = get_args()
    all_retrieval_results = {}
    all_rag_summary_results = {}

    # Set device
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize retrieval system
    print("Initializing Visual-RAG Retrieval System...")
    rs = RetrievalSystem(data_path=args.data_path, device=device)

    queries = rs.load_data()

    # # evaluation sample queries 5
    # queries = queries[:5]
    rs.initialize_retrievers()

    # Evaluation results 저장
    all_results = {}

    for retriever_name in args.retrievers:
        print(f"{'='*50}")
        print(f"Processing {retriever_name}")
        print(f"{'='*50}")

        try:
            rs.load_embeddings_and_paths(retriever_name)
            rs.load_faiss_index(retriever_name, "data")

            print(f"--- [Table 2] Global Retrieval Evaluation ---")

            evaluator = RetrievalEvaluator()
            metrics = evaluator.evaluate_global(rs, retriever_name, args.k_values)
            results = {"num_queries": len(rs.queries), **metrics}
            save_fm = f"retrieval_results_{retriever_name}.json"
            with open(
                os.path.join(args.output_dir, save_fm),
                "w",
                encoding="utf-8",
            ) as wf:
                json.dump(
                    results,
                    wf,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"[Table 2] Saved to {save_fm}")

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            continue


if __name__ == "__main__":
    main()
