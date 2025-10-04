#!/usr/bin/env python
"""
Visual-RAG 실험 실행 모듈
논문의 모든 실험 설정을 재현하는 통합 실행기
"""
import os
import logging
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
import random

from .data_loader import load_visual_rag_data
from .embedding_system import (
    CLIPEmbeddingSystem,
    build_visual_rag_index,
    load_visual_rag_retriever,
)
from .mllm_system import MLLMFactory, VisualRAGSystem
from .evaluation_system import VisualRAGEvaluator, LLMJudge
from .utils import save_json, load_json, get_device

logger = logging.getLogger(__name__)


class VisualRAGExperimentRunner:
    """
    Visual-RAG 실험 실행기
    """

    def __init__(
        self,
        config: Dict[str, Any],
        data_loader,
        retriever,
        mllm,
        evaluator: VisualRAGEvaluator,
    ):
        """
        Args:
            config: 실험 설정
            data_loader: 데이터 로더
            retriever: 검색 시스템
            mllm: MLLM 시스템
            evaluator: 평가 시스템
        """
        self.config = config
        self.data_loader = data_loader
        self.retriever = retriever
        self.mllm = mllm
        self.evaluator = evaluator

        # 실험 결과 저장
        self.results = {
            "baseline_experiments": {},
            "top_k_experiments": {},
            "one_in_k_experiments": {},
            "retrieval_metrics": {},
            "gcue_metrics": {},
        }

    def run_baseline_experiments(self, num_queries: int = 100) -> Dict[str, Any]:
        """
        베이스라인 실험 실행

        Args:
            num_queries: 평가할 쿼리 수

        Returns:
            베이스라인 실험 결과
        """
        logger.info("베이스라인 실험 시작")

        baseline_results = []
        ground_truth_answers = []

        # 쿼리 데이터로더
        query_dataloader = self.data_loader.get_query_dataloader()

        for i, query_data in enumerate(tqdm(query_dataloader, desc="베이스라인 실험")):
            if i >= num_queries:
                break

            question = query_data["question"]
            answers = query_data["answers"]
            clue_images = query_data["clue_images"]
            non_clue_images = query_data["non_clue_images"]

            # 단서 이미지 경로 추출
            clue_paths = [
                img["path"] for img in clue_images if os.path.exists(img["path"])
            ]
            non_clue_paths = [
                img["path"] for img in non_clue_images if os.path.exists(img["path"])
            ]

            # 베이스라인 실험 수행
            baseline_result = self.mllm.evaluate_baseline(
                question=question,
                clue_images=clue_paths,
                non_clue_images=non_clue_paths,
            )

            baseline_results.append(baseline_result)
            ground_truth_answers.append(answers)

        # 베이스라인 메트릭 계산
        baseline_metrics = self.evaluator.evaluate_baseline_experiments(
            baseline_results, ground_truth_answers
        )

        self.results["baseline_experiments"] = {
            "results": baseline_results,
            "metrics": baseline_metrics,
        }

        logger.info(f"베이스라인 실험 완료: {baseline_metrics}")
        return self.results["baseline_experiments"]

    def run_top_k_experiments(
        self, k_values: List[int] = [1, 3, 5, 7, 10, 15, 20], num_queries: int = 100
    ) -> Dict[str, Any]:
        """
        Top-K RAG 실험 실행

        Args:
            k_values: 평가할 k 값들
            num_queries: 평가할 쿼리 수

        Returns:
            Top-K 실험 결과
        """
        logger.info("Top-K RAG 실험 시작")

        top_k_results = {}
        ground_truth_answers = []

        # 쿼리 데이터로더
        query_dataloader = self.data_loader.get_query_dataloader()

        for k in k_values:
            logger.info(f"Top-{k} 실험 실행")

            k_results = []
            k_ground_truth = []

            for i, query_data in enumerate(
                tqdm(query_dataloader, desc=f"Top-{k} 실험")
            ):
                if i >= num_queries:
                    break

                question = query_data["question"]
                answers = query_data["answers"]
                species = query_data["species"]

                # Visual-RAG 시스템으로 답변 생성
                rag_result = self.mllm.answer_question(
                    question=question, species=species, max_length=512
                )

                k_results.append(rag_result)
                k_ground_truth.append(answers)

            # k별 정확도 계산
            k_metrics = self.evaluator.evaluate_generation(
                questions=[r["question"] for r in k_results],
                generated_answers=[r["answer"] for r in k_results],
                ground_truth_answers=k_ground_truth,
            )

            top_k_results[f"top_{k}"] = {"results": k_results, "metrics": k_metrics}

        self.results["top_k_experiments"] = top_k_results

        logger.info("Top-K RAG 실험 완료")
        return self.results["top_k_experiments"]

    def run_one_in_k_experiments(
        self, k_values: List[int] = [1, 3, 5, 7, 10, 15, 20], num_queries: int = 100
    ) -> Dict[str, Any]:
        """
        1-in-K 실험 실행

        Args:
            k_values: 평가할 k 값들
            num_queries: 평가할 쿼리 수

        Returns:
            1-in-K 실험 결과
        """
        logger.info("1-in-K 실험 시작")

        one_in_k_results = {}
        ground_truth_answers = []

        # 쿼리 데이터로더
        query_dataloader = self.data_loader.get_query_dataloader()

        for k in k_values:
            logger.info(f"1-in-{k} 실험 실행")

            k_results = []
            k_ground_truth = []

            for i, query_data in enumerate(
                tqdm(query_dataloader, desc=f"1-in-{k} 실험")
            ):
                if i >= num_queries:
                    break

                question = query_data["question"]
                answers = query_data["answers"]
                clue_images = query_data["clue_images"]
                non_clue_images = query_data["non_clue_images"]

                # 단서 이미지와 방해 이미지 경로 추출
                clue_paths = [
                    img["path"] for img in clue_images if os.path.exists(img["path"])
                ]
                non_clue_paths = [
                    img["path"]
                    for img in non_clue_images
                    if os.path.exists(img["path"])
                ]

                # 1-in-K 이미지 구성 (1개 단서 + k-1개 방해)
                if clue_paths and len(non_clue_paths) >= k - 1:
                    # 단서 이미지 1개 선택
                    selected_clue = random.choice(clue_paths)

                    # 방해 이미지 k-1개 선택
                    selected_non_clues = random.sample(
                        non_clue_paths, min(k - 1, len(non_clue_paths))
                    )

                    # 이미지 순서: 단서 이미지를 맨 앞에 배치
                    one_in_k_images = [selected_clue] + selected_non_clues

                    # MLLM으로 답변 생성
                    response = self.mllm.generate_response(
                        question, one_in_k_images, max_length=512
                    )

                    k_results.append(
                        {
                            "question": question,
                            "answer": response,
                            "k": k,
                            "images": one_in_k_images,
                        }
                    )
                    k_ground_truth.append(answers)

            # k별 정확도 계산
            if k_results:
                k_metrics = self.evaluator.evaluate_generation(
                    questions=[r["question"] for r in k_results],
                    generated_answers=[r["answer"] for r in k_results],
                    ground_truth_answers=k_ground_truth,
                )

                one_in_k_results[f"one_in_{k}"] = {
                    "results": k_results,
                    "metrics": k_metrics,
                }

        self.results["one_in_k_experiments"] = one_in_k_results

        logger.info("1-in-K 실험 완료")
        return self.results["one_in_k_experiments"]

    def run_retrieval_evaluation(
        self, k_values: List[int] = [1, 5, 10, 20], num_queries: int = 100
    ) -> Dict[str, Any]:
        """
        검색 성능 평가

        Args:
            k_values: 평가할 k 값들
            num_queries: 평가할 쿼리 수

        Returns:
            검색 평가 결과
        """
        logger.info("검색 성능 평가 시작")

        query_results = []
        ground_truth = []

        # 쿼리 데이터로더
        query_dataloader = self.data_loader.get_query_dataloader()

        for i, query_data in enumerate(tqdm(query_dataloader, desc="검색 평가")):
            if i >= num_queries:
                break

            question = query_data["question"]
            species = query_data["species"]
            clue_images = query_data["clue_images"]

            # 검색 수행
            retrieved_images = self.retriever.retrieve(
                query=question,
                k=max(k_values),
                species_filter=[species] if species else None,
            )

            # 관련 이미지 인덱스 추출
            relevant_indices = []
            for img in clue_images:
                # 검색 결과에서 해당 이미지의 인덱스 찾기
                for j, retrieved in enumerate(retrieved_images):
                    if retrieved["image_path"] == img["path"]:
                        relevant_indices.append(j)
                        break

            query_results.append(
                {"question": question, "retrieved_images": retrieved_images}
            )

            ground_truth.append({"relevant_indices": relevant_indices})

        # 검색 메트릭 계산
        retrieval_metrics = self.evaluator.evaluate_retrieval(
            query_results, ground_truth, k_values
        )

        self.results["retrieval_metrics"] = {
            "query_results": query_results,
            "ground_truth": ground_truth,
            "metrics": retrieval_metrics,
        }

        logger.info(f"검색 성능 평가 완료: {retrieval_metrics}")
        return self.results["retrieval_metrics"]

    def calculate_gcue_metrics(self) -> Dict[str, Any]:
        """
        gCUE 메트릭 계산

        Returns:
            gCUE 메트릭 결과
        """
        logger.info("gCUE 메트릭 계산 시작")

        # 베이스라인 메트릭에서 기본 정확도 추출
        baseline_metrics = self.results["baseline_experiments"].get("metrics", {})
        a_z = baseline_metrics.get("zero_shot_accuracy", 0.0)
        a_nc = baseline_metrics.get("non_clue_accuracy", 0.0)
        a_gt = baseline_metrics.get("gt_clue_accuracy", 0.0)

        # 1-in-K 메트릭에서 각 k별 정확도 추출
        one_in_k_metrics = {}
        for k_name, k_data in self.results["one_in_k_experiments"].items():
            k_metrics = k_data.get("metrics", {})
            one_in_k_metrics[k_name] = k_metrics.get("accuracy", 0.0)

        # gCUE 메트릭 계산
        gcue_metrics = self.evaluator.calculate_gcue_metrics(
            baseline_metrics, one_in_k_metrics
        )

        self.results["gcue_metrics"] = {
            "baseline_accuracies": {
                "zero_shot": a_z,
                "non_clue": a_nc,
                "gt_clue": a_gt,
            },
            "one_in_k_accuracies": one_in_k_metrics,
            "gcue_metrics": gcue_metrics,
        }

        logger.info(f"gCUE 메트릭 계산 완료: {gcue_metrics}")
        return self.results["gcue_metrics"]

    def run_full_experiment(
        self,
        num_queries: int = 100,
        k_values: List[int] = [1, 3, 5, 7, 10, 15, 20],
        save_path: str = None,
    ) -> Dict[str, Any]:
        """
        전체 실험 실행

        Args:
            num_queries: 평가할 쿼리 수
            k_values: 평가할 k 값들
            save_path: 결과 저장 경로

        Returns:
            전체 실험 결과
        """
        logger.info("Visual-RAG 전체 실험 시작")

        # 1. 베이스라인 실험
        self.run_baseline_experiments(num_queries)

        # 2. Top-K RAG 실험
        self.run_top_k_experiments(k_values, num_queries)

        # 3. 1-in-K 실험
        self.run_one_in_k_experiments(k_values, num_queries)

        # 4. 검색 성능 평가
        self.run_retrieval_evaluation(k_values, num_queries)

        # 5. gCUE 메트릭 계산
        self.calculate_gcue_metrics()

        # 결과 저장
        if save_path:
            save_json(self.results, save_path)
            logger.info(f"실험 결과 저장: {save_path}")

        logger.info("Visual-RAG 전체 실험 완료")
        return self.results

    def print_summary(self):
        """실험 결과 요약 출력"""
        print("\n" + "=" * 50)
        print("Visual-RAG 실험 결과 요약")
        print("=" * 50)

        # 베이스라인 결과
        if "baseline_experiments" in self.results:
            baseline_metrics = self.results["baseline_experiments"].get("metrics", {})
            print(f"\n베이스라인 실험:")
            print(
                f"  Zero-shot 정확도: {baseline_metrics.get('zero_shot_accuracy', 0.0):.3f}"
            )
            print(
                f"  GT Clue 정확도: {baseline_metrics.get('gt_clue_accuracy', 0.0):.3f}"
            )
            print(
                f"  Non-clue 정확도: {baseline_metrics.get('non_clue_accuracy', 0.0):.3f}"
            )

        # Top-K 결과
        if "top_k_experiments" in self.results:
            print(f"\nTop-K RAG 실험:")
            for k_name, k_data in self.results["top_k_experiments"].items():
                k_metrics = k_data.get("metrics", {})
                print(f"  {k_name} 정확도: {k_metrics.get('accuracy', 0.0):.3f}")

        # 1-in-K 결과
        if "one_in_k_experiments" in self.results:
            print(f"\n1-in-K 실험:")
            for k_name, k_data in self.results["one_in_k_experiments"].items():
                k_metrics = k_data.get("metrics", {})
                print(f"  {k_name} 정확도: {k_metrics.get('accuracy', 0.0):.3f}")

        # gCUE 메트릭
        if "gcue_metrics" in self.results:
            gcue_metrics = self.results["gcue_metrics"].get("gcue_metrics", {})
            print(f"\ngCUE 메트릭:")
            for metric_name, value in gcue_metrics.items():
                print(f"  {metric_name}: {value:.3f}")

        # 검색 메트릭
        if "retrieval_metrics" in self.results:
            retrieval_metrics = self.results["retrieval_metrics"].get("metrics", {})
            print(f"\n검색 메트릭:")
            for metric_name, value in retrieval_metrics.items():
                print(f"  {metric_name}: {value:.3f}")


def create_experiment_runner(
    config_path: str,
    jsonl_path: str,
    img_root: str = None,
    index_path: str = None,
    metadata_path: str = None,
    device: str = "auto",
) -> VisualRAGExperimentRunner:
    """
    실험 실행기 생성

    Args:
        config_path: 설정 파일 경로
        jsonl_path: JSONL 데이터 파일 경로
        img_root: 이미지 루트 디렉토리
        index_path: FAISS 인덱스 파일 경로
        metadata_path: 메타데이터 파일 경로
        device: 디바이스

    Returns:
        VisualRAGExperimentRunner 인스턴스
    """
    # 설정 로드
    config = load_json(config_path)

    # 데이터 로더 생성
    data_loader = load_visual_rag_data(
        jsonl_path=jsonl_path,
        img_root=img_root,
        batch_size=config.get("models", {}).get("batch_size", 32),
    )

    # 검색 시스템 로드
    if index_path and metadata_path:
        retriever = load_visual_rag_retriever(
            model_name=config.get("models", {}).get(
                "name", "openai/clip-vit-large-patch14-336"
            ),
            index_path=index_path,
            metadata_path=metadata_path,
            device=device,
        )
    else:
        logger.warning(
            "인덱스 파일이 제공되지 않았습니다. 검색 기능을 사용할 수 없습니다."
        )
        retriever = None

    # MLLM 시스템 생성
    mllm = MLLMFactory.create_mllm(
        model_name=config.get("mllm", {}).get("name", "Qwen/Qwen2-VL-2B-Instruct"),
        device=device,
    )

    # 평가 시스템 생성
    evaluator = VisualRAGEvaluator()

    return VisualRAGExperimentRunner(
        config=config,
        data_loader=data_loader,
        retriever=retriever,
        mllm=mllm,
        evaluator=evaluator,
    )


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # 설정 파일 생성
    test_config = {
        "models": {
            "name": "openai/clip-vit-large-patch14-336",
            "device": "auto",
            "batch_size": 32,
        },
        "mllm": {"name": "Qwen/Qwen2-VL-2B-Instruct"},
        "evaluation": {"topk": 30, "k_list": "1,5,10,30", "runs": 5, "lambda_": 0.5},
    }

    save_json(test_config, "test_config.json")

    # 샘플 데이터 생성
    from .data_loader import create_sample_data

    create_sample_data("test_data.jsonl", num_samples=10)

    print("테스트 설정 및 데이터 생성 완료")
