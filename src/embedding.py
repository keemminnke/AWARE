import os
import sys
import json
import time
import torch
import argparse
import numpy as np
from tqdm import tqdm
from typing import List, Dict


from src.retrieval_system import RetrievalSystem


def get_args():
    parser = argparse.ArgumentParser(
        description="Precompute and Save Embeddings for Visual-RAG Retrievers"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data",
        help="Path to data directory (where v2_anno.jsonl and train/ images are)",
    )
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=["CLIP"],
        choices=["CLIP", "BGE", "VLM2Vec"],
        help="Retrievers for which to precompute embeddings",
    )
    parser.add_argument(
        "--device", type=str, default="auto", help="Device to use (auto, cpu, cuda)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Directory to save precomputed embedding files. Default is 'data' folder.",
    )
    parser.add_argument(
        "--evaluate_all_queries",
        action="store_true",
        help="Process all queries instead of just a subset.",
    )

    args = parser.parse_args()
    return args


def main():
    args = get_args()

    # Set device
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
    retrieval_system = RetrievalSystem(data_path=args.data_path, device=device)

    # Load dataset (모든 쿼리를 로드해야 모든 종별 임베딩을 만들 수 있음)
    print("Loading full dataset for embedding extraction...")
    all_queries = retrieval_system.load_data()

    retrieval_system.queries = all_queries
    print(f"Loaded {len(retrieval_system.queries)} queries for precomputation.")

    # Initialize retrievers
    retrieval_system.initialize_retrievers()

    for retriever_name in args.retrievers:
        print(f"\n{'='*50}")
        print(f"Processing {retriever_name} for embedding precomputation")
        print(f"{'='*50}")

        # 이미지 임베딩 추출
        retrieval_system.extract_image_embeddings(retriever_name)
        print(f"Extraction completed for {retriever_name}.")

        # 추출된 임베딩과 경로를 파일로 저장
        # 1. Global 임베딩과 경로 저장
        global_embeddings_file = os.path.join(
            args.output_dir, f"{retriever_name.lower()}_global_image_embeddings.npy"
        )
        global_paths_file = os.path.join(
            args.output_dir, f"{retriever_name.lower()}_global_image_paths.json"
        )

        print(f"Saving global embeddings and paths for {retriever_name}...")
        if (
            retriever_name in retrieval_system.image_embeddings
            and "global" in retrieval_system.image_embeddings[retriever_name]
        ):
            np.save(
                global_embeddings_file,
                retrieval_system.image_embeddings[retriever_name]["global"],
            )
            with open(global_paths_file, "w") as f:
                json.dump(retrieval_system.image_paths[retriever_name]["global"], f)
            print(
                f"Global embeddings and paths saved to {global_embeddings_file} and {global_paths_file}."
            )
        else:
            print(
                f"Warning: No global embeddings found for {retriever_name}. Skipping global save."
            )

        # 2. 각 query_idx (종)별 임베딩과 경로 저장
        print(f"Saving species-specific embeddings and paths for {retriever_name}...")
        num_species_saved = 0
        if retriever_name in retrieval_system.image_embeddings:
            for q_idx, embeddings_data in tqdm(
                retrieval_system.image_embeddings[retriever_name].items(),
                desc=f"Saving {retriever_name} species-specific files",
            ):
                if q_idx == "global":
                    continue

                species_embeddings_file = os.path.join(
                    args.output_dir,
                    f"{retriever_name.lower()}_species_{q_idx}_embeddings.npy",
                )
                species_paths_file = os.path.join(
                    args.output_dir,
                    f"{retriever_name.lower()}_species_{q_idx}_paths.json",
                )

                np.save(species_embeddings_file, embeddings_data)
                if q_idx in retrieval_system.image_paths[retriever_name]:
                    with open(species_paths_file, "w") as f:
                        json.dump(
                            retrieval_system.image_paths[retriever_name][q_idx], f
                        )
                else:
                    print(
                        f"Warning: No species paths found for query_idx {q_idx}. Skipping path save for this query."
                    )
                num_species_saved += 1

        print(
            f"Species-specific embeddings and paths saved for {num_species_saved} queries."
        )

        # 3. FAISS 인덱스 구축 및 저장 (시간이 오래 걸릴 수 있으므로 미리 해둠)
        print(f"Building FAISS index for {retriever_name}...")
        retrieval_system.build_faiss_index(retriever_name)  # 인덱스 구축
        retrieval_system.save_faiss_index(
            retriever_name, args.output_dir
        )  # 구축된 인덱스 저장
        print(f"FAISS index precomputation completed for {retriever_name}.")

    print("\nAll precomputation completed.")
    print(f"\n{'='*50}")
    print("All embedding precomputation and saving completed.")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
