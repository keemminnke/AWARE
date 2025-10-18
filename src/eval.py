"""Dynamic T2IR evaluation code"""

#!/usr/bin/env python3

import os
import sys
import json
import time
import random
import torch
import faiss
import argparse
import numpy as np
from tabulate import tabulate
import matplotlib.pyplot as plt

from tqdm import tqdm
from typing import List, Dict
from collections import defaultdict
from src.retrieval import RetrievalSystem
from src.metrics import RetrievalEvaluator


def get_args():
    parser = argparse.ArgumentParser(description="Dynamic T2IR System Evaluation")
    parser.add_argument(
        "--data_path", type=str, default="data", help="Path to data directory"
    )
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=["CLIP"],
        help="Retrievers to evaluate",
    )
    parser.add_argument(
        "--n_sample",
        default=None,
        help="sample count for evaluation",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        help="mscoco or flikr or all",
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
    all_results = {}
    all_retrieval_results = {}
    all_rag_summary_results = {}

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    print("Initializing Retrieval System...")
    rs = RetrievalSystem(
        data_path=args.data_path, device=device, use_gpu_faiss=args.use_gpu_faiss
    )

    all_queries = rs.load_data()

    data_queries = [item for item in all_queries if item["dataset"] == args.dataset]

    if args.n_sample == None:
        rs.queries = data_queries
    else:
        rs.queries = data_queries[: int(args.n_sample)]

    rs.initialize_retrievers()

    for retriever_name in args.retrievers:
        print(f"{'='*50}")
        print(f"Processing {retriever_name}")
        print(f"{'='*50}")

        try:
            rs.load_embeddings_and_paths(retriever_name)
            rs.load_faiss_index(retriever_name, "data")

            print(f"--- [Eval Table] Retrieval Evaluation ---")
            evaluator = RetrievalEvaluator(use_gpu_faiss=args.use_gpu_faiss)
            metrics = evaluator.evaluate_global(
                rs, retriever_name, args.dataset, args.k_values
            )
            results = {
                "num_images": len(rs.queries),
                "num_queries": len(rs.queries) * 5,
                **metrics,
            }

            save_fm = f"retrieval_results_{retriever_name}_{args.dataset}.json"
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
            print(f"[Eval Table] Saved to {save_fm}")

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            continue


if __name__ == "__main__":
    main()
