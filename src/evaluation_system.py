#!/usr/bin/env python
"""
Visual-RAG 평가 시스템 모듈
검색 메트릭, LLM-as-Judge, gCUE 메트릭 구현
"""
import os
import logging
import numpy as np
import json
from typing import List, Dict, Any, Tuple, Optional
from collections import defaultdict
import re

from .utils import save_json, load_json, get_device

logger = logging.getLogger(__name__)


class RetrievalMetrics:
    """
    검색 메트릭 계산 클래스
    """

    @staticmethod
    def recall_at_k(
        relevant_indices: List[int], retrieved_indices: List[int], k: int
    ) -> float:
        """
        Recall@K 계산

        Args:
            relevant_indices: 관련 이미지 인덱스 리스트
            retrieved_indices: 검색된 이미지 인덱스 리스트
            k: 상위 k개

        Returns:
            Recall@K 점수
        """
        if not relevant_indices:
            return 0.0

        retrieved_k = set(retrieved_indices[:k])
        relevant_set = set(relevant_indices)

        intersection = len(retrieved_k.intersection(relevant_set))
        return intersection / len(relevant_set)

    @staticmethod
    def precision_at_k(
        relevant_indices: List[int], retrieved_indices: List[int], k: int
    ) -> float:
        """
        Precision@K 계산

        Args:
            relevant_indices: 관련 이미지 인덱스 리스트
            retrieved_indices: 검색된 이미지 인덱스 리스트
            k: 상위 k개

        Returns:
            Precision@K 점수
        """
        if k == 0:
            return 0.0

        retrieved_k = set(retrieved_indices[:k])
        relevant_set = set(relevant_indices)

        intersection = len(retrieved_k.intersection(relevant_set))
        return intersection / k

    @staticmethod
    def hit_at_k(
        relevant_indices: List[int], retrieved_indices: List[int], k: int
    ) -> float:
        """
        Hit@K 계산 (적어도 하나의 관련 이미지가 상위 k개에 있는지)

        Args:
            relevant_indices: 관련 이미지 인덱스 리스트
            retrieved_indices: 검색된 이미지 인덱스 리스트
            k: 상위 k개

        Returns:
            Hit@K 점수 (0 또는 1)
        """
        if not relevant_indices:
            return 0.0

        retrieved_k = set(retrieved_indices[:k])
        relevant_set = set(relevant_indices)

        return 1.0 if retrieved_k.intersection(relevant_set) else 0.0

    @staticmethod
    def ndcg_at_k(
        relevant_indices: List[int], retrieved_indices: List[int], k: int
    ) -> float:
        """
        NDCG@K 계산

        Args:
            relevant_indices: 관련 이미지 인덱스 리스트
            retrieved_indices: 검색된 이미지 인덱스 리스트
            k: 상위 k개

        Returns:
            NDCG@K 점수
        """
        if not relevant_indices:
            return 0.0

        # DCG 계산
        dcg = 0.0
        for i, idx in enumerate(retrieved_indices[:k]):
            if idx in relevant_indices:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0

        # IDCG 계산 (이상적인 순서)
        idcg = 0.0
        for i in range(min(len(relevant_indices), k)):
            idcg += 1.0 / np.log2(i + 2)

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def hit_count_at_k(
        relevant_indices: List[int], retrieved_indices: List[int], k: int
    ) -> int:
        """
        Hit Count@K 계산 (상위 k개에 있는 관련 이미지 수)

        Args:
            relevant_indices: 관련 이미지 인덱스 리스트
            retrieved_indices: 검색된 이미지 인덱스 리스트
            k: 상위 k개

        Returns:
            Hit Count@K
        """
        retrieved_k = set(retrieved_indices[:k])
        relevant_set = set(relevant_indices)

        return len(retrieved_k.intersection(relevant_set))


class LLMJudge:
    """
    LLM-as-Judge 평가 시스템
    """

    def __init__(self, model_name: str = "gpt-4o-mini", api_key: str = None):
        """
        Args:
            model_name: 평가 모델 이름
            api_key: API 키
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            logger.warning("OpenAI API 키가 설정되지 않았습니다.")

    def evaluate_answer(
        self, question: str, generated_answer: str, ground_truth_answers: List[str]
    ) -> float:
        """
        답변 평가

        Args:
            question: 질문
            generated_answer: 생성된 답변
            ground_truth_answers: 정답 리스트

        Returns:
            평가 점수 (0-1)
        """
        if not self.api_key:
            # API 키가 없으면 간단한 문자열 매칭으로 평가
            return self._simple_evaluation(generated_answer, ground_truth_answers)

        try:
            import openai

            client = openai.OpenAI(api_key=self.api_key)

            # 평가 프롬프트 구성
            prompt = self._create_evaluation_prompt(
                question, generated_answer, ground_truth_answers
            )

            # API 호출
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=10,
            )

            # 점수 추출
            score_text = response.choices[0].message.content.strip()
            score = self._extract_score(score_text)

            return score

        except Exception as e:
            logger.error(f"LLM Judge 평가 실패: {e}")
            return self._simple_evaluation(generated_answer, ground_truth_answers)

    def _create_evaluation_prompt(
        self, question: str, generated_answer: str, ground_truth_answers: List[str]
    ) -> str:
        """평가 프롬프트 생성"""
        prompt = f"""
다음 질문과 답변을 평가해주세요.

질문: {question}

생성된 답변: {generated_answer}

정답: {', '.join(ground_truth_answers)}

평가 기준:
- 1.0: 완전히 정확한 답변
- 0.8-0.9: 대부분 정확하지만 일부 부정확
- 0.6-0.7: 부분적으로 정확
- 0.4-0.5: 약간 관련 있지만 부정확
- 0.0-0.3: 완전히 부정확하거나 관련 없음

0과 1 사이의 숫자로 점수를 주세요:
"""
        return prompt

    def _extract_score(self, score_text: str) -> float:
        """점수 텍스트에서 숫자 추출"""
        try:
            # 숫자 패턴 찾기
            numbers = re.findall(r"0\.\d+|1\.0|0|1", score_text)
            if numbers:
                return float(numbers[0])
            else:
                return 0.5  # 기본값
        except:
            return 0.5

    def _simple_evaluation(
        self, generated_answer: str, ground_truth_answers: List[str]
    ) -> float:
        """간단한 문자열 매칭 평가"""
        generated_lower = generated_answer.lower()

        for gt_answer in ground_truth_answers:
            gt_lower = gt_answer.lower()
            if gt_lower in generated_lower or generated_lower in gt_lower:
                return 1.0

        # 부분 매칭 확인
        for gt_answer in ground_truth_answers:
            gt_words = set(gt_answer.lower().split())
            gen_words = set(generated_lower.split())
            overlap = len(gt_words.intersection(gen_words))
            if overlap > 0 and overlap / len(gt_words) > 0.5:
                return 0.7

        return 0.0


class GCUEMetrics:
    """
    gCUE (generalized Clue Utilization Efficiency) 메트릭 계산
    """

    @staticmethod
    def calculate_gcue(
        a_k: float, a_gt: float, a_z: float, a_nc: float, lambda_: float = 0.5
    ) -> float:
        """
        gCUE 계산

        Args:
            a_k: 1-in-k 정확도
            a_gt: GT clue 정확도
            a_z: Zero-shot 정확도
            a_nc: Non-clue 정확도
            lambda_: 람다 파라미터

        Returns:
            gCUE 점수
        """
        # B(λ) = λ * A_Z + (1-λ) * A_NC
        b_lambda = lambda_ * a_z + (1 - lambda_) * a_nc

        # gCUE = (A_k - B(λ)) / (A_GT - B(λ))
        denominator = a_gt - b_lambda

        if denominator == 0:
            return 0.0

        gcue = (a_k - b_lambda) / denominator
        return max(0.0, min(1.0, gcue))  # 0-1 범위로 클리핑

    @staticmethod
    def calculate_robustness(a_k: float, a_gt: float, a_z: float, a_nc: float) -> float:
        """
        강건성 계산 (방해물에 대한 저항력)

        Args:
            a_k: 1-in-k 정확도
            a_gt: GT clue 정확도
            a_z: Zero-shot 정확도
            a_nc: Non-clue 정확도

        Returns:
            강건성 점수
        """
        # 강건성 = (A_k - A_NC) / (A_GT - A_NC)
        denominator = a_gt - a_nc

        if denominator == 0:
            return 0.0

        robustness = (a_k - a_nc) / denominator
        return max(0.0, min(1.0, robustness))


class VisualRAGEvaluator:
    """
    Visual-RAG 통합 평가 시스템
    """

    def __init__(
        self, llm_judge: LLMJudge = None, retrieval_metrics: RetrievalMetrics = None
    ):
        """
        Args:
            llm_judge: LLM Judge 인스턴스
            retrieval_metrics: 검색 메트릭 인스턴스
        """
        self.llm_judge = llm_judge or LLMJudge()
        self.retrieval_metrics = retrieval_metrics or RetrievalMetrics()

    def evaluate_retrieval(
        self,
        query_results: List[Dict[str, Any]],
        ground_truth: List[Dict[str, Any]],
        k_values: List[int] = [1, 5, 10, 20],
    ) -> Dict[str, float]:
        """
        검색 성능 평가

        Args:
            query_results: 쿼리별 검색 결과
            ground_truth: 쿼리별 정답 정보
            k_values: 평가할 k 값들

        Returns:
            검색 메트릭 딕셔너리
        """
        metrics = defaultdict(list)

        for i, (result, gt) in enumerate(zip(query_results, ground_truth)):
            retrieved_indices = [
                img["index"] for img in result.get("retrieved_images", [])
            ]
            relevant_indices = gt.get("relevant_indices", [])

            for k in k_values:
                # Recall@K
                recall = self.retrieval_metrics.recall_at_k(
                    relevant_indices, retrieved_indices, k
                )
                metrics[f"recall@{k}"].append(recall)

                # Precision@K
                precision = self.retrieval_metrics.precision_at_k(
                    relevant_indices, retrieved_indices, k
                )
                metrics[f"precision@{k}"].append(precision)

                # Hit@K
                hit = self.retrieval_metrics.hit_at_k(
                    relevant_indices, retrieved_indices, k
                )
                metrics[f"hit@{k}"].append(hit)

                # NDCG@K
                ndcg = self.retrieval_metrics.ndcg_at_k(
                    relevant_indices, retrieved_indices, k
                )
                metrics[f"ndcg@{k}"].append(ndcg)

                # Hit Count@K
                hit_count = self.retrieval_metrics.hit_count_at_k(
                    relevant_indices, retrieved_indices, k
                )
                metrics[f"hit_count@{k}"].append(hit_count)

        # 평균 계산
        avg_metrics = {}
        for metric_name, values in metrics.items():
            avg_metrics[metric_name] = np.mean(values)

        return avg_metrics

    def evaluate_generation(
        self,
        questions: List[str],
        generated_answers: List[str],
        ground_truth_answers: List[List[str]],
    ) -> Dict[str, float]:
        """
        생성 성능 평가

        Args:
            questions: 질문 리스트
            generated_answers: 생성된 답변 리스트
            ground_truth_answers: 정답 리스트

        Returns:
            생성 메트릭 딕셔너리
        """
        scores = []

        for question, gen_answer, gt_answers in zip(
            questions, generated_answers, ground_truth_answers
        ):
            score = self.llm_judge.evaluate_answer(question, gen_answer, gt_answers)
            scores.append(score)

        return {"accuracy": np.mean(scores), "scores": scores}

    def evaluate_baseline_experiments(
        self,
        baseline_results: List[Dict[str, Any]],
        ground_truth_answers: List[List[str]],
    ) -> Dict[str, float]:
        """
        베이스라인 실험 평가

        Args:
            baseline_results: 베이스라인 실험 결과
            ground_truth_answers: 정답 리스트

        Returns:
            베이스라인 메트릭 딕셔너리
        """
        metrics = {}

        # 각 베이스라인별 정확도 계산
        for baseline_name in ["zero_shot", "gt_clue", "non_clue"]:
            answers = []
            for result in baseline_results:
                if baseline_name in result:
                    answers.append(result[baseline_name].get("answer", ""))
                else:
                    answers.append("")

            # 정확도 계산
            scores = []
            for answer, gt_answers in zip(answers, ground_truth_answers):
                score = self.llm_judge.evaluate_answer("", answer, gt_answers)
                scores.append(score)

            metrics[f"{baseline_name}_accuracy"] = np.mean(scores)

        return metrics

    def evaluate_one_in_k_experiments(
        self,
        one_in_k_results: List[Dict[str, Any]],
        ground_truth_answers: List[List[str]],
        k_values: List[int] = [1, 3, 5, 7, 10, 15, 20],
    ) -> Dict[str, float]:
        """
        1-in-K 실험 평가

        Args:
            one_in_k_results: 1-in-K 실험 결과
            ground_truth_answers: 정답 리스트
            k_values: k 값들

        Returns:
            1-in-K 메트릭 딕셔너리
        """
        metrics = {}

        for k in k_values:
            # k에 해당하는 결과 필터링
            k_results = [result for result in one_in_k_results if result.get("k") == k]

            if not k_results:
                continue

            # 정확도 계산
            scores = []
            for result, gt_answers in zip(k_results, ground_truth_answers):
                answer = result.get("answer", "")
                score = self.llm_judge.evaluate_answer("", answer, gt_answers)
                scores.append(score)

            metrics[f"one_in_{k}_accuracy"] = np.mean(scores)

        return metrics

    def calculate_gcue_metrics(
        self,
        baseline_metrics: Dict[str, float],
        one_in_k_metrics: Dict[str, float],
        lambda_: float = 0.5,
    ) -> Dict[str, float]:
        """
        gCUE 메트릭 계산

        Args:
            baseline_metrics: 베이스라인 메트릭
            one_in_k_metrics: 1-in-K 메트릭
            lambda_: 람다 파라미터

        Returns:
            gCUE 메트릭 딕셔너리
        """
        gcue_metrics = {}

        # 기본 정확도들
        a_z = baseline_metrics.get("zero_shot_accuracy", 0.0)
        a_nc = baseline_metrics.get("non_clue_accuracy", 0.0)
        a_gt = baseline_metrics.get("gt_clue_accuracy", 0.0)

        # 각 k에 대한 gCUE 계산
        for metric_name, a_k in one_in_k_metrics.items():
            if metric_name.startswith("one_in_") and metric_name.endswith("_accuracy"):
                k = int(metric_name.split("_")[2])

                gcue = GCUEMetrics.calculate_gcue(a_k, a_gt, a_z, a_nc, lambda_)
                robustness = GCUEMetrics.calculate_robustness(a_k, a_gt, a_z, a_nc)

                gcue_metrics[f"gcue_{k}"] = gcue
                gcue_metrics[f"robustness_{k}"] = robustness

        return gcue_metrics


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # 검색 메트릭 테스트
    retrieval_metrics = RetrievalMetrics()

    relevant = [1, 3, 5]
    retrieved = [1, 2, 3, 4, 5]

    recall_5 = retrieval_metrics.recall_at_k(relevant, retrieved, 5)
    precision_5 = retrieval_metrics.precision_at_k(relevant, retrieved, 5)
    hit_5 = retrieval_metrics.hit_at_k(relevant, retrieved, 5)
    ndcg_5 = retrieval_metrics.ndcg_at_k(relevant, retrieved, 5)

    print(f"Recall@5: {recall_5}")
    print(f"Precision@5: {precision_5}")
    print(f"Hit@5: {hit_5}")
    print(f"NDCG@5: {ndcg_5}")

    # gCUE 메트릭 테스트
    gcue = GCUEMetrics.calculate_gcue(0.8, 0.9, 0.3, 0.2, 0.5)
    print(f"gCUE: {gcue}")
