"""Build Embedding code"""

import os
import sys
import json
import time
import torch
import argparse
import numpy as np
from tqdm import tqdm
from typing import List, Dict

from src.retrieval import RetrievalSystem


def get_embedding(args):

    # Settings
    embeddings_file = os.path.join(
        args.output_dir, f"{args.retrievers.lower()}_global_image_embeddings.npy"
    )
    paths_file = os.path.join(
        args.output_dir, f"{args.retrievers.lower()}_global_image_paths.json"
    )

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )

    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    print(f"Using device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize retrieval system
    print("Initializing Visual-RAG Retrieval System for embedding precomputation...")
    retrieval_system = RetrievalSystem(data_path=args.data_path,
                                        device=device,
                                        use_gpu_faiss=args.use_gpu_faiss
                                        )

    # Load dataset
    print("Loading full dataset for embedding extraction...")
    all_queries = retrieval_system.load_data()

    retrieval_system.queries = all_queries
    print(f"Loaded {len(retrieval_system.queries)} queries for precomputation.")

    # Initialize retrievers
    retrieval_system.initialize_retrievers()

    print(
        f"""{'='*50}\n Processing {args.retrievers} for embedding precomputation\n {'='*50}"""
    )

    retrieval_system.extract_image_embeddings(args.retrievers)
    print(f"Extraction completed for {args.retrievers}.")

    print(f"Saving global embeddings and paths for {args.retrievers}...")
    np.save(
        embeddings_file,
        retrieval_system.image_embeddings[args.retrievers]["global"],
    )

    with open(paths_file, "w") as f:
        json.dump(retrieval_system.image_paths[args.retrievers]["global"], f)
    print(f"Embeddings and paths saved to {embeddings_file} and {paths_file}.")

    print(f"Building FAISS index for {args.retrievers}...")
    retrieval_system.build_faiss_index(args.retrievers)
    retrieval_system.save_faiss_index(args.retrievers, args.output_dir)
    print(f"FAISS index precomputation completed for {args.retrievers}.")

    print(
        f"""{'='*50}
            All embedding precomputation and saving completed.
            {'='*50}"""
    )


def get_args():
    parser = argparse.ArgumentParser(
        description="Precompute and Save Embeddings for Visual-RAG Retrievers"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data",
        help="Path to data directory (where anno.json and train/ images are)",
    )
    parser.add_argument("--retrievers", nargs="+", default="CLIP")
    parser.add_argument(
        "--device", type=str, default="auto", help="Device to use (auto, cpu, cuda)"
    )
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument(
        "--use_gpu_faiss", action="store_true", help="Use GPU for FAISS indexing"
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    get_embedding(args)
