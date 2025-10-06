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
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Dict

sys.path.append("src")

from mllm import generate_answer_mllm
from retrieval_system import RetrievalSystem
from evaluation_metrics import RetrievalEvaluator, create_evaluation_report


def safe_numpy_load(path):
    try:
        return np.load(path)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load numpy file {path}: {e}")

def run_rag_experiments(retrieval_system: RetrievalSystem,
                        queries: List[Dict],
                        retriever_name: str,
                        output_dir: str,
                        generation_models: List[str] = None,
                        topk_list: List[int] = [1, 3, 5, 7, 10, 15, 20],
                        repeat: int = 5):
    """Run RAG-style generation experiments with several simple scenarios.

    NOTE: This implementation uses a generation stub. Replace generate_answer_stub with real
    model inference when you run on a machine with required libraries and GPUs.
    """
    os.makedirs(output_dir, exist_ok=True)
    if generation_models is None:
        generation_models = ["stub-model"]

    experiments = {}

    for model_name in generation_models:
        experiments[model_name] = {
            "zero_shot": [],
            "gt_clue": {},
            "non_clue": {},
            "topk_retrieval": {},
            "one_in_k": {}
        }

        for k in topk_list:
            experiments[model_name]["topk_retrieval"][k] = []
            experiments[model_name]["one_in_k"][k] = []

        # GT clue / non-clue buckets keyed by k (we will sample inside loop)
        for k in topk_list:
            experiments[model_name]["gt_clue"][k] = []
            experiments[model_name]["non_clue"][k] = []

        # Iterate queries
        for q_idx, q in enumerate(tqdm(queries, desc=f"RAG experiments ({model_name})")):
            text_query = q["question"]

            # prepare ground-truth clues and non-clues as absolute paths
            gt_paths = [os.path.join(retrieval_system.data_path, "train", p) for p, l in q["images"].items() if l == 1]
            non_gt_paths = [os.path.join(retrieval_system.data_path, "train", p) for p, l in q["images"].items() if l == 0]

            # --- ZERO-SHOT ---
            gen = generate_answer_mllm(model_name, text_query, [])
            experiments[model_name]["zero_shot"].append({"q_idx": q_idx, "answer": gen})

            # --- GT CLUE & NON-CLUE (single image) ---
            if gt_paths:
                for _ in range(repeat):
                    chosen = random.choice(gt_paths)
                    gen = generate_answer_mllm(model_name, text_query, [chosen])
                    experiments[model_name]["gt_clue"][1].append({"q_idx": q_idx, "image": chosen, "answer": gen})

            if non_gt_paths:
                for _ in range(repeat):
                    chosen = random.choice(non_gt_paths)
                    gen = generate_answer_mllm(model_name, text_query, [chosen])
                    experiments[model_name]["non_clue"][1].append({"q_idx": q_idx, "image": chosen, "answer": gen})

            # --- TOP-K Retrieval Augmented Generation ---
            # Use retrieval_system to get top-k images from global FAISS index
            for k in topk_list:
                retrieved_paths, scores = retrieval_system.search_global(retriever_name, text_query, k=k)
                gen = generate_answer_mllm(model_name, text_query, retrieved_paths)
                experiments[model_name]["topk_retrieval"][k].append({"q_idx": q_idx, "images": retrieved_paths, "scores": scores, "answer": gen})

            # --- ONE-IN-K (1 GT clue + k-1 non-clues) ---
            for k in topk_list:
                if not gt_paths:
                    continue
                # choose one gt and k-1 random non-clues (if available)
                chosen_gt = random.choice(gt_paths)
                chosen_non = random.sample(non_gt_paths, k-1) if len(non_gt_paths) >= (k-1) and (k-1) > 0 else non_gt_paths[: (k-1)]
                images_for_model = [chosen_gt] + chosen_non
                gen = generate_answer_mllm(model_name, text_query, images_for_model)
                experiments[model_name]["one_in_k"][k].append({"q_idx": q_idx, "images": images_for_model, "answer": gen})

        # Save per-model experiments incrementally
        with open(os.path.join(output_dir, f"rag_experiments_{model_name}.json"), "w", encoding="utf-8") as wf:
            json.dump(experiments[model_name], wf, ensure_ascii=False, indent=2)

    return experiments


def plot_recall_curve(metric_dict: Dict[str, List[float]], output_path: str, title: str = "Recall@K"):
    plt.figure()
    for label, values in metric_dict.items():
        plt.plot(values, marker='o', label=label)

    plt.xlabel('K index (corresponds to sorted k values)')
    plt.ylabel('Recall')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visual-RAG Retrieval System Evaluation")
    parser.add_argument("--data_path", type=str, default="data", help="Path to data directory")
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=["CLIP", "BGE", "VLM2Vec"],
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
    parser.add_argument("--use_gpu_faiss", action='store_true', help="Use GPU for FAISS if available")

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
                raise FileNotFoundError(f"Global embedding or paths file not found for {retriever_name}. Please run precomputation script first or ensure files exist.")

            retrieval_system.image_embeddings[retriever_name]["global"] = safe_numpy_load(global_embeddings_file)
            with open(global_paths_file, "r", encoding="utf-8") as f:
                retrieval_system.image_paths[retriever_name]["global"] = json.load(f)

            print(f"Loaded {len(retrieval_system.image_paths[retriever_name]['global'])} global embeddings.")

            # --- 종별 임베딩 로드 ---
            for q_idx in tqdm(range(len(retrieval_system.queries)), desc=f"Loading species-specific embeddings for {retriever_name}"):
                # optional: skip logic removed; load what exists
                species_embeddings_file = os.path.join(args.data_path, f"{retriever_name.lower()}_species_{q_idx}_embeddings.npy")
                species_paths_file = os.path.join(args.data_path, f"{retriever_name.lower()}_species_{q_idx}_paths.json")

                if os.path.exists(species_embeddings_file) and os.path.exists(species_paths_file):
                    retrieval_system.image_embeddings[retriever_name][q_idx] = safe_numpy_load(species_embeddings_file)
                    with open(species_paths_file, "r", encoding="utf-8") as f:
                        retrieval_system.image_paths[retriever_name][q_idx] = json.load(f)
                else:
                    # If species-specific files are missing, fall back to global (or skip)
                    retrieval_system.image_embeddings[retriever_name][q_idx] = retrieval_system.image_embeddings[retriever_name]["global"]
                    retrieval_system.image_paths[retriever_name][q_idx] = retrieval_system.image_paths[retriever_name]["global"]

            print(f"Loaded species-specific embeddings for {len(retrieval_system.queries)} queries.")

            # 2. FAISS index 구축 (글로벌 인덱스)
            print(f"Building FAISS index for {retriever_name} (Global Index)...")
            start_time = time.time()
            embeddings_for_global_faiss = retrieval_system.image_embeddings[retriever_name]["global"].astype(np.float32)
            dimension = embeddings_for_global_faiss.shape[1]

            # normalize embeddings before building index
            faiss.normalize_L2(embeddings_for_global_faiss)

            index = faiss.IndexFlatIP(dimension)
            if args.use_gpu_faiss and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
                gpu_index.add(embeddings_for_global_faiss)
                built_index = gpu_index
            else:
                index.add(embeddings_for_global_faiss)
                built_index = index

            retrieval_system.faiss_indices[retriever_name] = built_index

            indexing_time = time.time() - start_time
            print(f"Global FAISS index built in {indexing_time:.2f} seconds with {built_index.ntotal} vectors.")

            # 평가 시작
            print(f"\n--- Evaluating {retriever_name} Retrieval Performance (within species) ---")
            retrieval_evaluator = RetrievalEvaluator()

            # initialize accumulators
            recall_at_k_acc = {k: [] for k in args.k_values}

            for q_idx, query_data in enumerate(tqdm(retrieval_system.queries, desc=f"Evaluating {retriever_name} species-specific retrieval")):
                text_query = query_data["question"]

                ground_truth_paths = [os.path.join(args.data_path, "train", p) for p, label in query_data["images"].items() if label == 1]

                for k_val in args.k_values:
                    retrieved_paths, scores = retrieval_system.search_within_species(retriever_name, text_query, q_idx, k=k_val)

                    # determine if any ground-truth path is in retrieved_paths
                    hit = any(gt in retrieved_paths for gt in ground_truth_paths)
                    recall_at_k_acc[k_val].append(1.0 if hit else 0.0)

                    # let evaluator collect raw info (assumes API exists)
                    try:
                        retrieval_evaluator.add_result(q_idx=q_idx, retriever=retriever_name, k=k_val, retrieved=retrieved_paths, ground_truth=ground_truth_paths, scores=scores)
                    except Exception:
                        # if add_result not defined with that signature, skip silently
                        pass

            # compute averaged metrics
            avg_recall_at_k = {k: float(np.mean(v)) if len(v) > 0 else 0.0 for k, v in recall_at_k_acc.items()}
            all_results[retriever_name] = {
                "avg_recall_at_k": avg_recall_at_k,
                "num_queries": len(retrieval_system.queries)
            }

            # Save intermediate results
            with open(os.path.join(args.output_dir, f"retrieval_results_{retriever_name}.json"), "w", encoding="utf-8") as wf:
                json.dump(all_results[retriever_name], wf, ensure_ascii=False, indent=2)

            # Plot recall curve
            ks_sorted = sorted(args.k_values)
            recall_values = [avg_recall_at_k[k] for k in ks_sorted]
            plot_recall_curve({retriever_name: recall_values}, os.path.join(args.output_dir, f"recall_curve_{retriever_name}.png"), title=f"Recall@K - {retriever_name}")

            # RAG experiments (stubbed)
            print(f"\n--- Running RAG (generation) experiments for {retriever_name} (stubs) ---")
            rag_out = run_rag_experiments(retrieval_system, retrieval_system.queries, retriever_name, args.output_dir, generation_models=["stub-model"])            

            # optionally create a human-readable report
            try:
                create_evaluation_report(all_results[retriever_name], os.path.join(args.output_dir, f"report_{retriever_name}.md"))
            except Exception:
                # If helper not available, create a minimal report
                with open(os.path.join(args.output_dir, f"report_{retriever_name}.md"), "w", encoding="utf-8") as rf:
                    rf.write(f"# Retrieval report for {retriever_name}\n\n")
                    rf.write(json.dumps(all_results[retriever_name], ensure_ascii=False, indent=2))

            print(f"Finished processing {retriever_name}. Results saved to {args.output_dir}.")

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            continue

    # Save all results summary
    with open(os.path.join(args.output_dir, "all_retrieval_results_summary.json"), "w", encoding="utf-8") as wf:
        json.dump(all_results, wf, ensure_ascii=False, indent=2)

    print("All evaluations completed.")


if __name__ == '__main__':
    main()
