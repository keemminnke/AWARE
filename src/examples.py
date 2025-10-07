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
from collections import defaultdict

sys.path.append("src")

from mllm import MLLM, LLMAsJudge
from retrieval_system import RetrievalSystem
from evaluation_metrics import RetrievalEvaluator, create_evaluation_report


def safe_numpy_load(path):
    try:
        return np.load(path)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load numpy file {path}: {e}")

def run_rag_experiments(
    retrieval_system: RetrievalSystem,
    queries: list,
    retriever_name: str,
    output_dir: str,
    generation_models: list[str],
    k_values_rag: list[int] = [1,5,10] # 논문 Table 3의 k 값들 : [1, 3, 5, 7, 10, 15, 20]
) -> dict:
    """
    Visual-RAG 논문의 RAG (Retrieval-Augmented Generation) 실험을 실행합니다.
    """
    all_rag_results = defaultdict(dict)
    judge = LLMAsJudge()

    # MLLM 모델 초기화
    mllm_models = {}
    for model_name in generation_models:
        mllm_models[model_name] = MLLM(model_name, retrieval_system.device)

    # 쿼리 순회를 위한 tqdm
    for q_idx, query_data in enumerate(tqdm(queries, desc="Running RAG Experiments")):
        question = query_data["question"]
        ground_truth_answer = query_data["answer"][0]
        # ground_truth_paths는 'images' 딕셔너리에서 label이 1인 것을 추출
        clue_image_paths = [
            os.path.join(retrieval_system.data_path, "train", p)
            for p, label in query_data["images"].items() if label == 1
        ]
        non_clue_image_paths = [
            os.path.join(retrieval_system.data_path, "train", p)
            for p, label in query_data["images"].items() if label == 0
        ]

        # 최소 하나의 clue 이미지는 존재한다고 가정 (논문 C2 제약조건)
        if not clue_image_paths:
            tqdm.write(f"Warning: Query {q_idx} has no clue images. Skipping RAG for this query.")
            continue

        for mllm_name, mllm in mllm_models.items():
            query_results = all_rag_results[mllm_name].setdefault(q_idx, {})

            # 1. Zero-shot (no image)
            tqdm.write(f"  {mllm_name} - Zero-shot for Q{q_idx}")
            zero_shot_answer = mllm.generate_answer(question, [])
            zero_shot_score = judge.evaluate_answer(question, ground_truth_answer, zero_shot_answer)
            query_results["zero_shot"] = {"answer": zero_shot_answer, "score": zero_shot_score}

            # 2. GT clue (1 image)
            # 논문 Section 5.3에 따라 5번의 run 평균을 낼 수 있지만, 여기선 단순화를 위해 1번 실행
            tqdm.write(f"  {mllm_name} - GT clue (1 image) for Q{q_idx}")
            single_gt_clue_image = random.choice(clue_image_paths) # 논문: 5 runs with different random clue image
            gt_clue_answer = mllm.generate_answer(question, [single_gt_clue_image])
            gt_clue_score = judge.evaluate_answer(question, ground_truth_answer, gt_clue_answer)
            query_results["gt_clue"] = {"answer": gt_clue_answer, "score": gt_clue_score}

            # 3. Non-clue (1 image)
            tqdm.write(f"  {mllm_name} - Non-clue (1 image) for Q{q_idx}")
            if non_clue_image_paths:
                single_non_clue_image = random.choice(non_clue_image_paths)
                non_clue_answer = mllm.generate_answer(question, [single_non_clue_image])
                non_clue_score = judge.evaluate_answer(question, ground_truth_answer, non_clue_answer)
            else:
                non_clue_answer = "N/A (No non-clue images)"
                non_clue_score = 0.0 # non-clue 이미지가 없으면 0점 처리
            query_results["non_clue"] = {"answer": non_clue_answer, "score": non_clue_score}

            # 4. Top-K Retrieval-Augmented Generation
            query_results["top_k_rag"] = {}
            for k_val in k_values_rag:
                tqdm.write(f"  {mllm_name} - Top-K RAG (k={k_val}) for Q{q_idx}")
                # retrieval_system의 search_within_species 함수를 통해 top-k 이미지를 가져오기
                # 이전에 retriever_name으로 검색된 결과 활용
                retrieved_images, _ = retrieval_system.search_within_species(
                    retriever_name, question, q_idx, k=k_val
                )
                top_k_rag_answer = mllm.generate_answer(question, retrieved_images)
                top_k_rag_score = judge.evaluate_answer(question, ground_truth_answer, top_k_rag_answer)
                query_results["top_k_rag"][k_val] = {"answer": top_k_rag_answer, "score": top_k_rag_score}

            # 5. One-in-K Augmented Generation (1 clue + k-1 non-clues)
            query_results["one_in_k_rag"] = {}
            for k_val in k_values_rag:
                if k_val > 1 and len(non_clue_image_paths) < k_val - 1:
                    tqdm.write(f"    Skipping 1-in-K RAG k={k_val}: Not enough non-clue images ({len(non_clue_image_paths)} available).")
                    continue
                tqdm.write(f"  {mllm_name} - One-in-K RAG (k={k_val}) for Q{q_idx}")

                # 1개의 ground-truth clue 이미지 선택
                chosen_clue = random.choice(clue_image_paths)
                
                # k-1개의 non-clue 이미지 선택 (충분한 non_clue가 있는 경우에만)
                num_non_clues_needed = k_val - 1
                if num_non_clues_needed > 0:
                    chosen_non_clues = random.sample(non_clue_image_paths, min(num_non_clues_needed, len(non_clue_image_paths)))
                else:
                    chosen_non_clues = []

                # 논문에 따라 clue 이미지를 맨 앞에 배치 (emulating perfect retrieval scenario)
                one_in_k_images = [chosen_clue] + chosen_non_clues
                # k_val이 1인 경우는 단일 clue 이미지와 동일
                if k_val == 1:
                    one_in_k_images = [chosen_clue]

                one_in_k_rag_answer = mllm.generate_answer(question, one_in_k_images)
                one_in_k_rag_score = judge.evaluate_answer(question, ground_truth_answer, one_in_k_rag_answer)
                query_results["one_in_k_rag"][k_val] = {"answer": one_in_k_rag_answer, "score": one_in_k_rag_score}

    # 최종 결과 집계 및 gCUE 계산
    final_mllm_results = {}
    for mllm_name in mllm_models.keys():
        mllm_agg_results = {
            "zero_shot_acc": [],
            "gt_clue_acc": [],
            "non_clue_acc": [],
            "top_k_rag_acc": defaultdict(list),
            "one_in_k_rag_acc": defaultdict(list),
            "gCUE": defaultdict(list)
        }

        for q_idx in all_rag_results[mllm_name]:
            query_data_results = all_rag_results[mllm_name][q_idx]
            mllm_agg_results["zero_shot_acc"].append(query_data_results["zero_shot"]["score"])
            mllm_agg_results["gt_clue_acc"].append(query_data_results["gt_clue"]["score"])
            if "non_clue" in query_data_results:
                mllm_agg_results["non_clue_acc"].append(query_data_results["non_clue"]["score"])
            
            for k_val in k_values_rag:
                if k_val in query_data_results["top_k_rag"]:
                    mllm_agg_results["top_k_rag_acc"][k_val].append(query_data_results["top_k_rag"][k_val]["score"])
                if k_val in query_data_results["one_in_k_rag"]:
                    mllm_agg_results["one_in_k_rag_acc"][k_val].append(query_data_results["one_in_k_rag"][k_val]["score"])
        
        # 평균 정확도 계산
        avg_zero_shot = np.mean(mllm_agg_results["zero_shot_acc"])
        avg_gt_clue = np.mean(mllm_agg_results["gt_clue_acc"])
        avg_non_clue = np.mean(mllm_agg_results["non_clue_acc"]) if mllm_agg_results["non_clue_acc"] else 0.0

        avg_top_k_rag = {k: np.mean(v) for k, v in mllm_agg_results["top_k_rag_acc"].items()}
        avg_one_in_k_rag = {k: np.mean(v) for k, v in mllm_agg_results["one_in_k_rag_acc"].items()}

        final_mllm_results[mllm_name] = {
            "avg_zero_shot": avg_zero_shot,
            "avg_gt_clue": avg_gt_clue,
            "avg_non_clue": avg_non_clue,
            "avg_top_k_rag": avg_top_k_rag,
            "avg_one_in_k_rag": avg_one_in_k_rag,
        }

        # gCUE 계산
        # B(λ) = λAZ + (1 − λ)ANC. 논문에서는 λ = 0.5를 기본값으로 사용
        lam = 0.5
        B_lambda = lam * avg_zero_shot + (1 - lam) * avg_non_clue
        
        for k_val in k_values_rag:
            if k_val in avg_one_in_k_rag and avg_gt_clue - B_lambda != 0:
                gCUE_val = (avg_one_in_k_rag[k_val] - B_lambda) / (avg_gt_clue - B_lambda)
                final_mllm_results[mllm_name]["gCUE"][k_val] = gCUE_val
            else:
                final_mllm_results[mllm_name]["gCUE"][k_val] = 0.0 # 또는 np.nan

    # 결과 저장
    output_filepath = os.path.join(output_dir, f"rag_results_summary_{retriever_name}.json")
    with open(output_filepath, "w", encoding="utf-8") as f:
        json.dump(final_mllm_results, f, ensure_ascii=False, indent=2)

    tqdm.write(f"RAG results saved to {output_filepath}")

    # gCUE 플롯 생성 (논문 Fig 3)
    gcue_data_for_plot = {}
    for mllm_name, results in final_mllm_results.items():
        gcue_data_for_plot[mllm_name] = {k: v for k, v in results["gCUE"].items()}
    
    plot_gcue_curve(gcue_data_for_plot, os.path.join(output_dir, f"gcue_curve_{retriever_name}.png"), title=f"gCUE Metric - {retriever_name}")

    return final_mllm_results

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
        default=["CLIP"], # ["CLIP", "BGE", "VLM2Vec"]
        choices=["CLIP"],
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


    all_retrieval_results = {}
    all_rag_summary_results = {}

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
            retrieval_system.load_embeddings_and_paths(retriever_name)
            
            # 2. FAISS index 구축 (글로벌 인덱스)
            print(f"Building FAISS index for {retriever_name} (Global Index)...")
            retrieval_system.build_faiss_index(retriever_name)

            # 평가 시작
            print(f"\n--- Evaluating {retriever_name} Retrieval Performance (within species) ---")
            
            # RetrievalEvaluator 인스턴스를 생성합니다.
            evaluator = RetrievalEvaluator() 
            
            # evaluate_within_species 호출하여 모든 Retrieval 지표를 한 번에 계산합니다.
            # 이 메서드는 내부적으로 모든 쿼리를 순회하며 개별 쿼리 지표를 계산하고 평균을 냅니다.
            current_retrieval_metrics = evaluator.evaluate_within_species(
                retrieval_system, retriever_name, args.k_values
            )

            # 모든 평가 지표와 쿼리 수를 all_retrieval_results에 저장합니다.
            all_retrieval_results[retriever_name] = {
                "num_queries": len(retrieval_system.queries),
                **current_retrieval_metrics  
            }

            # Save intermediate results
            with open(os.path.join(args.output_dir, f"retrieval_results_{retriever_name}.json"), "w", encoding="utf-8") as wf:
                json.dump(all_retrieval_results[retriever_name], wf, ensure_ascii=False, indent=2)
  
            # evaluator.print_evaluation_results(current_retrieval_metrics, retriever_name)

            print(f"Retrieval evaluation for {retriever_name} completed.")
            
            # RAG experiments 
            print(f"\n--- Running RAG (generation) experiments for {retriever_name} ---")
            rag_out = run_rag_experiments(retrieval_system, retrieval_system.queries, retriever_name, args.output_dir, generation_models=["Qwen2.5-VL-7B-Instruct"])            

            # # optionally create a human-readable report
            # try:
            #     create_evaluation_report(all_results[retriever_name], os.path.join(args.output_dir, f"report_{retriever_name}.md"))
            # except Exception:
            #     # If helper not available, create a minimal report
            #     with open(os.path.join(args.output_dir, f"report_{retriever_name}.md"), "w", encoding="utf-8") as rf:
            #         rf.write(f"# Retrieval report for {retriever_name}\n\n")
            #         rf.write(json.dumps(all_results[retriever_name], ensure_ascii=False, indent=2))

            # print(f"Finished processing {retriever_name}. Results saved to {args.output_dir}.")

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            continue

    # Save all results summary
    with open(os.path.join(args.output_dir, "all_retrieval_results_summary.json"), "w", encoding="utf-8") as wf:
        json.dump(all_results, wf, ensure_ascii=False, indent=2)

    print("All evaluations completed.")


if __name__ == '__main__':
    main()
