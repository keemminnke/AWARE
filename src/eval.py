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
        "--task",
        type=str,
        default="table3",
        choices=["table2", "table3"],
        help="Which experiment to run",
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
    generation_models: list[str] = ["Qwen2.5-VL-7B-Instruct"],
    k_values_rag: list[int] = [
        1,
        3,
        5,
        7,
        10,
        15,
        20,
    ],
    repeats_gt=5,
    repeats_one_in_k=5,
) -> dict:
    """
    Visual-RAG Table 3 재현:
    - Zero-shot
    - GT-clue (1 image) -> 5회 평균
    - Non-clue (1 image)
    - Top-k RAG
    - One-in-k (1 clue + k-1 non-clue) -> 5회 평균
    """
    all_rag_results = defaultdict(dict)
    judge = LLMAsJudge(
        judge_model_name="openai/gpt-oss-120b", device=retrieval_system.device
    )

    # MLLM 모델 초기화
    mllm_models = {
        name: MLLM(name, retrieval_system.device) for name in generation_models
    }

    for q_idx, query_data in enumerate(tqdm(queries, desc="Running RAG Experiments")):
        question = query_data["question"]
        gt_list = query_data.get("answer", [])
        if isinstance(gt_list, str):
            gt_list = [gt_list]
        if not gt_list:
            tqdm.write(f"[WARN] Q{q_idx} has empty gold answers. Skipping.")
            continue

        clue_image_paths = [
            os.path.join(retrieval_system.data_path, "train", p)
            for p, label in query_data["images"].items()
            if label == 1
        ]
        non_clue_image_paths = [
            os.path.join(retrieval_system.data_path, "train", p)
            for p, label in query_data["images"].items()
            if label == 0
        ]

        if not clue_image_paths:
            tqdm.write(
                f"Warning: Query {q_idx} has no clue images. Skipping RAG for this query."
            )
            continue

        for mllm_name, mllm in mllm_models.items():
            query_results = all_rag_results[mllm_name].setdefault(q_idx, {})

            # 1. Zero-shot
            zero_shot_answer = mllm.generate_answer(question, [], mode="zero_shot")
            zero_shot_score = judge.evaluate_answer(question, gt_list, zero_shot_answer)
            query_results["zero_shot"] = {
                "answer": zero_shot_answer,
                "score": zero_shot_score,
            }

            # 2. GT clue
            gt_scores, gt_answers = [], []
            for _ in range(repeats_gt):
                single_gt = random.choice(clue_image_paths)
                ans = mllm.generate_answer(
                    question, [single_gt], mode="single_image_gt_clue"
                )
                scr = judge.evaluate_answer(question, gt_list, ans)
                gt_scores.append(scr)
                gt_answers.append(ans)
            query_results["gt_clue"] = {
                "answer": gt_answers,
                "score": float(np.mean(gt_scores)),
            }

            # 3. Non-clue
            if non_clue_image_paths:
                single_non_clue_image = random.choice(non_clue_image_paths)
                non_clue_answer = mllm.generate_answer(
                    question, [single_non_clue_image], mode="single_image_non_clue"
                )
                non_clue_score = judge.evaluate_answer(
                    question, gt_list, non_clue_answer
                )
            else:
                non_clue_answer = "N/A (No non-clue images)"
                non_clue_score = 0.0

            query_results["non_clue"] = {
                "answer": non_clue_answer,
                "score": non_clue_score,
            }

            # 4. Top-K RAG
            query_results["top_k_rag"] = {}
            for k_val in k_values_rag:
                retrieved_images, _ = retrieval_system.search_within_species(
                    retriever_name, question, q_idx, k=k_val
                )
                top_k_rag_answer = mllm.generate_answer(question, retrieved_images)
                top_k_rag_score = judge.evaluate_answer(
                    question, gt_list, top_k_rag_answer
                )
                query_results["top_k_rag"][k_val] = {
                    "answer": top_k_rag_answer,
                    "score": top_k_rag_score,
                }

            # 5. One-in-K (5)
            query_results["one_in_k_rag"] = {}
            for k in k_values_rag:
                if k > 1 and len(non_clue_image_paths) < k - 1:
                    tqdm.write(
                        f"    Skip 1-in-k (k={k}): not enough non-clues ({len(non_clue_image_paths)})."
                    )
                    continue

                scores_1ik, answers_1ik = [], []
                for _ in range(repeats_one_in_k):
                    clue = random.choice(clue_image_paths)
                    need = max(0, k - 1)
                    chosen_non = (
                        random.sample(non_clue_image_paths, need) if need > 0 else []
                    )
                    imgs = [clue] + chosen_non
                    ans = mllm.generate_answer(
                        question, imgs, mode="multi_image_oneink"
                    )
                    scr = judge.evaluate_answer(question, gt_list, ans)
                    scores_1ik.append(scr)
                    answers_1ik.append(ans)
                query_results["one_in_k_rag"][k] = {
                    "answer": answers_1ik,
                    "score": float(np.mean(scores_1ik)),
                }

    # 집계(+ % 스케일 저장)
    final = {}
    for mllm_name in mllm_models.keys():
        agg = {
            "zero_shot_acc": [],
            "gt_clue_acc": [],
            "non_clue_acc": [],
            "top_k_rag_acc": defaultdict(list),
            "one_in_k_rag_acc": defaultdict(list),
            "gCUE": defaultdict(float),
        }
        for q_idx, qres in all_rag_results[mllm_name].items():
            agg["zero_shot_acc"].append(qres["zero_shot"]["score"])
            agg["gt_clue_acc"].append(qres["gt_clue"]["score"])
            agg["non_clue_acc"].append(qres["non_clue"]["score"])
            for k, v in qres["top_k_rag"].items():
                agg["top_k_rag_acc"][k].append(v["score"])
            for k, v in qres["one_in_k_rag"].items():
                agg["one_in_k_rag_acc"][k].append(v["score"])

        avg_zero = float(np.mean(agg["zero_shot_acc"])) if agg["zero_shot_acc"] else 0.0
        avg_gt = float(np.mean(agg["gt_clue_acc"])) if agg["gt_clue_acc"] else 0.0
        avg_non = float(np.mean(agg["non_clue_acc"])) if agg["non_clue_acc"] else 0.0
        avg_topk = {k: float(np.mean(v)) for k, v in agg["top_k_rag_acc"].items()}
        avg_1ik = {k: float(np.mean(v)) for k, v in agg["one_in_k_rag_acc"].items()}

        # % 스케일 저장
        final[mllm_name] = {
            "avg_zero_shot(%)": avg_zero * 100.0,
            "avg_gt_clue(%)": avg_gt * 100.0,
            "avg_non_clue(%)": avg_non * 100.0,
            "avg_top_k_rag(%)": {k: v * 100.0 for k, v in avg_topk.items()},
            "avg_one_in_k_rag(%)": {k: v * 100.0 for k, v in avg_1ik.items()},
            "gCUE": {},
        }

        # gCUE 계산 (원 스케일로 계산)
        lam = 0.5
        B = lam * avg_zero + (1 - lam) * avg_non
        for k in k_values_rag:
            if k in avg_1ik and (avg_gt - B) != 0:
                final[mllm_name]["gCUE"][k] = float((avg_1ik[k] - B) / (avg_gt - B))
            else:
                final[mllm_name]["gCUE"][k] = 0.0

    # 저장 + 플롯
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"rag_results_summary_{retriever_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(f"[Table 3] RAG results saved to {out_path}")

    gcue_plot_data = {m: res["gCUE"] for m, res in final.items()}
    plot_path = os.path.join(output_dir, f"gcue_curve_{retriever_name}.png")
    plot_gcue_curve(gcue_plot_data, plot_path, title=f"gCUE Metric - {retriever_name}")
    print(f"[Table 3] gCUE curve saved to {plot_path}")

    return final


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

    # evaluation sample queries 5
    queries = queries[:5]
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

            if args.task == "table2":
                print(f"--- [Table 2] Within-species Retrieval Evaluation ---")

                evaluator = RetrievalEvaluator()
                metrics = evaluator.evaluate_within_species(
                    rs, retriever_name, args.k_values
                )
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

            else:
                print(f"--- [Table 3] Generation + RAG Experiments ---")
                rag_out = run_rag_experiments(
                    rs,
                    rs.queries,
                    retriever_name,
                    args.output_dir,
                    generation_models=["Qwen2.5-VL-7B-Instruct"],
                    k_values_rag=args.k_values,
                )
                out = os.path.join(
                    args.output_dir, f"rag_results_summary_{retriever_name}.json"
                )
                print(f"[Table 3] Summary saved to {out}")

        except Exception as e:
            print(f"Error processing {retriever_name}: {e}")
            continue


if __name__ == "__main__":
    main()
