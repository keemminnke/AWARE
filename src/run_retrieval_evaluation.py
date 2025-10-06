"""
Visual-RAG Retrieval System Evaluation Script
세 가지 Dense Retriever 모델을 평가하고 결과를 생성  
"""

import os
import sys
import json
import time
import torch
import faiss
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Dict

# Add src to path
sys.path.append("src")

from retrieval_system import RetrievalSystem
from evaluation_metrics import RetrievalEvaluator, create_evaluation_report


def main():
    parser = argparse.ArgumentParser(description="Visual-RAG Retrieval System Evaluation")
    parser.add_argument("--data_path", type=str, default="data", help="Path to data directory")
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
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, cuda)")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory for results")

    args = parser.parse_args()

    # Set device
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize retrieval system
    print("Initializing Visual-RAG Retrieval System...")
    retrieval_system = RetrievalSystem(data_path=args.data_path, device=device)

    # Load dataset
    print("Loading dataset...")
    queries = retrieval_system.load_data()
    print(f"Loaded {len(queries)} queries")

    # Initialize retrievers (model 로딩은 필요 시 수행)
    print("Initializing retriever models...")
    retrieval_system.initialize_retrievers()

    # Evaluation results 저장
    all_results = {}

    for retriever_name in args.retrievers:
        print(f"\n{'='*50}")
        print(f"Processing {retriever_name}")
        print(f"{'='*50}")

        try:
            # 1. 임베딩과 이미지 경로 불러오기
            print(f"Loading precomputed embeddings for {retriever_name}...")
            
            # 중요: retrieval_system.image_embeddings와 image_paths 초기화
            retrieval_system.image_embeddings[retriever_name] = {}
            retrieval_system.image_paths[retriever_name] = {}

            # --- 글로벌 임베딩 로드 ---
            global_embeddings_file = os.path.join(args.data_path, f"{retriever_name.lower()}_global_image_embeddings.npy")
            global_paths_file = os.path.join(args.data_path, f"{retriever_name.lower()}_global_image_paths.json")

            if not os.path.exists(global_embeddings_file) or not os.path.exists(global_paths_file):
                # 만약 글로벌 파일이 없으면, 종별 파일도 없다고 가정하고 (혹은 extract_image_embeddings를 다시 실행)
                raise FileNotFoundError(f"Global embedding or paths file not found for {retriever_name}. "
                                        "Please run precomputation script first or ensure files exist.")

            retrieval_system.image_embeddings[retriever_name]["global"] = np.load(global_embeddings_file)
            with open(global_paths_file, "r") as f:
                retrieval_system.image_paths[retriever_name]["global"] = json.load(f)

            print(f"Loaded {len(retrieval_system.image_paths[retriever_name]['global'])} global embeddings.")

            # --- 종별 임베딩 로드 ---
            # retrieval_system.queries (현재 평가 대상 쿼리 목록)를 기반으로 각 query_idx에 대한 파일 로드
            for q_idx in tqdm(range(len(retrieval_system.queries)), desc=f"Loading species-specific embeddings for {retriever_name}"):

                if not q_idx==49: ### 추후 수정 필요
                    species_embeddings_file = os.path.join(args.data_path, f"{retriever_name.lower()}_species_{q_idx}_embeddings.npy")
                    species_paths_file = os.path.join(args.data_path, f"{retriever_name.lower()}_species_{q_idx}_paths.json")

                    retrieval_system.image_embeddings[retriever_name][q_idx] = np.load(species_embeddings_file)
                    with open(species_paths_file, "r") as f:
                        retrieval_system.image_paths[retriever_name][q_idx] = json.load(f)
            
            print(f"Loaded species-specific embeddings for {len(retrieval_system.queries)} queries.")

            # 2. FAISS index 구축 (글로벌 인덱스) 
            print(f"Building FAISS index for {retriever_name} (Global Index)...")
            start_time = time.time()
            embeddings_for_global_faiss = retrieval_system.image_embeddings[retriever_name]["global"].astype(np.float32)
            dimension = embeddings_for_global_faiss.shape[1]
 
            res = faiss.StandardGpuResources()
            index = faiss.IndexFlatIP(dimension)
            gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
            faiss.normalize_L2(embeddings_for_global_faiss)
            gpu_index.add(embeddings_for_global_faiss)
            retrieval_system.faiss_indices[retriever_name] = gpu_index

            indexing_time = time.time() - start_time
            print(f"Global FAISS index built in {indexing_time:.2f} seconds with {gpu_index.ntotal} vectors.")

            # ... (이후 Retrieval 평가 및 RAG 실험 로직은 계속) ...
            print(f"\n--- Evaluating {retriever_name} Retrieval Performance (within species) ---")
            
            # RetrievalEvaluator 인스턴스 생성 (src/evaluation_metrics.py에 정의되어 있다고 가정)
            retrieval_evaluator = RetrievalEvaluator()

            for q_idx, query_data in enumerate(tqdm(retrieval_system.queries, desc=f"Evaluating {retriever_name} species-specific retrieval")):
                text_query = query_data["question"]
                
                ground_truth_clue_paths = [
                    os.path.join(args.data_path, "train", img_path)
                    for img_path, label in query_data["images"].items() if label == 1
                ]

                non_clue_paths = [
                    os.path.join(args.data_path, "train", img_path)
                    for img_path, label in query_data["images"].items() if label == 0
                ]

                for k_val in args.k_values: 
                    retrieved_paths, score = retrieval_system.search_within_species(
                        retriever_name, text_query, q_idx, k=k_val
                    ) 
                    ## TODO : 평가코드 작성 (table2)
                    # retrieval_evaluator.add_result(q_idx, k_val, retrieved_paths, ground_truth_clue_paths)
                
                    from mllm_integration import load_mllm, generate_rag_answer # 별도의 MLLM 통합 모듈 필요
                    mllm_model, mllm_processor = load_mllm(args.mllm_model_name, device, args.mllm_api_key)
                    
                    # 3.4.1. Zero-shot (이미지 없이 MLLM에 텍스트 쿼리만 입력)
                    answer_zero_shot = generate_rag_answer(mllm_model, mllm_processor, text_query, images=[], setting="Zero-shot")
                    rag_results["Zero-shot"].append(evaluate_answer_llm_as_judge(answer_zero_shot, ground_truth_answer))

                    print(answer_zero_shot)
                    

        except:
            pass

if __name__ == "__main__":
    main()
