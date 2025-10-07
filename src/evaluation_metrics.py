"""
Retrieval Evaluation Metrics Implementation
Recall@k, NDCG@k, Hit@k, Hit Count@k 메트릭을 구현 
"""

import numpy as np
from typing import List, Dict
import json
import os


class RetrievalEvaluator:
    """Retrieval evaluation metrics implementation"""

    def __init__(self):
        self.metrics = {}

    def recall_at_k(
        self, retrieved_items: List[str], relevant_items: List[str], k: int
    ) -> float:
        """
        Calculate Recall@k

        Args:
            retrieved_items: List of retrieved item paths
            relevant_items: List of relevant (ground truth) item paths
            k: Number of top items to consider

        Returns:
            Recall@k score
        """
        if len(relevant_items) == 0:
            return 0.0

        retrieved_k = retrieved_items[:k]
        relevant_set = set(relevant_items)
        retrieved_set = set(retrieved_k)

        intersection = len(relevant_set.intersection(retrieved_set))
        recall = intersection / len(relevant_set)

        return recall * 100

    def ndcg_at_k(
        self, retrieved_items: List[str], relevant_items: List[str], k: int
    ) -> float:
        """
        Calculate NDCG@k (Normalized Discounted Cumulative Gain)

        Args:
            retrieved_items: List of retrieved item paths
            relevant_items: List of relevant (ground truth) item paths
            k: Number of top items to consider

        Returns:
            NDCG@k score
        """
        if len(relevant_items) == 0:
            return 0.0

        retrieved_k = retrieved_items[:k]
        relevant_set = set(relevant_items)

        # Calculate DCG@k
        dcg = 0.0
        for i, item in enumerate(retrieved_k):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1) = 0

        # Calculate IDCG@k (Ideal DCG)
        idcg = 0.0
        for i in range(min(len(relevant_items), k)):
            idcg += 1.0 / np.log2(i + 2)

        if idcg == 0:
            return 0.0

        ndcg = dcg / idcg 
        return ndcg * 100

    def hit_at_k(
        self, retrieved_items: List[str], relevant_items: List[str], k: int
    ) -> float:
        """
        Calculate Hit@k (whether any relevant item is in top-k)

        Args:
            retrieved_items: List of retrieved item paths
            relevant_items: List of relevant (ground truth) item paths
            k: Number of top items to consider

        Returns:
            Hit@k score (1.0 if hit, 0.0 if no hit)
        """
        if len(relevant_items) == 0:
            return 0.0

        retrieved_k = retrieved_items[:k]
        relevant_set = set(relevant_items)
        retrieved_set = set(retrieved_k)

        intersection = len(relevant_set.intersection(retrieved_set))
        hit = 1.0 if intersection > 0 else 0.0

        return hit * 100

    def hit_count_at_k(
        self, retrieved_items: List[str], relevant_items: List[str], k: int
    ) -> int:
        """
        Calculate Hit Count@k (number of relevant items in top-k)

        Args:
            retrieved_items: List of retrieved item paths
            relevant_items: List of relevant (ground truth) item paths
            k: Number of top items to consider

        Returns:
            Number of relevant items found in top-k
        """
        if len(relevant_items) == 0:
            return 0

        retrieved_k = retrieved_items[:k]
        relevant_set = set(relevant_items)
        retrieved_set = set(retrieved_k)

        intersection = len(relevant_set.intersection(retrieved_set))
        return intersection

    def evaluate_single_query(
        self,
        retrieved_items: List[str],
        relevant_items: List[str],
        k_values: List[int] = [1, 5, 10, 20, 30],
    ) -> Dict[str, float]:
        """
        Evaluate a single query with multiple k values

        Args:
            retrieved_items: List of retrieved item paths
            relevant_items: List of relevant (ground truth) item paths
            k_values: List of k values to evaluate

        Returns:
            Dictionary of metric scores
        """
        results = {}

        for k in k_values:
            results[f"recall@{k}"] = self.recall_at_k(
                retrieved_items, relevant_items, k
            )
            results[f"ndcg@{k}"] = self.ndcg_at_k(retrieved_items, relevant_items, k)
            results[f"hit@{k}"] = self.hit_at_k(retrieved_items, relevant_items, k)
            results[f"hit_count@{k}"] = self.hit_count_at_k(
                retrieved_items, relevant_items, k
            )

        return results

    def evaluate_retrieval_system(
        self,
        retrieval_results: Dict,
        ground_truth: Dict,
        k_values: List[int] = [1, 5, 10, 20, 30],
    ) -> Dict[str, float]:
        """
        Evaluate entire retrieval system

        Args:
            retrieval_results: Dictionary mapping query_idx to retrieved items
            ground_truth: Dictionary mapping query_idx to relevant items
            k_values: List of k values to evaluate

        Returns:
            Dictionary of average metric scores
        """
        all_results = []

        for query_idx in retrieval_results:
            if query_idx in ground_truth:
                query_results = self.evaluate_single_query(
                    retrieval_results[query_idx], ground_truth[query_idx], k_values
                )
                all_results.append(query_results)

        # Calculate averages
        avg_results = {}
        for metric in all_results[0].keys():
            scores = [result[metric] for result in all_results]
            avg_results[metric] = np.mean(scores)

        return avg_results

    def get_relevant_items_from_labels(
        self, query_data: Dict, image_paths: List[str]
    ) -> List[str]:
        """
        Extract relevant items from query labels (label=1 items)

        Args:
            query_data: Query data with images and labels
            image_paths: List of image paths for this query

        Returns:
            List of relevant image paths
        """
        relevant_items = []

        for image_path, label in query_data["images"].items():
            if label == 1:  # Relevant items have label 1
                full_path = os.path.join("data", "train", image_path)
                if full_path in image_paths:
                    relevant_items.append(full_path)

        return relevant_items

    def evaluate_within_species(
        self,
        retrieval_system,
        retriever_name: str,
        k_values: List[int] = [1, 5, 10, 20, 30],
    ) -> Dict[str, float]:
        """
        Evaluate retrieval within species corpus D_s(q)

        Args:
            retrieval_system: Initialized retrieval system
            retriever_name: Name of the retriever to evaluate
            k_values: List of k values to evaluate

        Returns:
            Dictionary of average metric scores
        """
        all_results = []

        for query_idx, query in enumerate(retrieval_system.queries):
            # Get retrieved items for this query
            retrieved_paths, scores = retrieval_system.search_within_species(
                retriever_name, query["question"], query_idx, k=max(k_values)
            )

            # Get relevant items (label=1)
            relevant_items = self.get_relevant_items_from_labels(
                query, retrieval_system.image_paths[retriever_name][query_idx]
            )

            # Evaluate this query
            query_results = self.evaluate_single_query(
                retrieved_paths, relevant_items, k_values
            )
            all_results.append(query_results)

            # print(
            #     f"Query {query_idx}: {len(relevant_items)} relevant items, "
            #     f"Recall@5: {query_results['recall@5']:.4f}, "
            #     f"NDCG@5: {query_results['ndcg@5']:.4f}"
            # )

        # Calculate averages
        avg_results = {}
        for metric in all_results[0].keys():
            scores = [result[metric] for result in all_results]
            avg_results[metric] = np.mean(scores)
            # avg_results[f"{metric}_std"] = np.std(scores)

        return avg_results

    def print_evaluation_results(self, results: Dict[str, float], retriever_name: str):
        """Print evaluation results in a formatted way"""
        print(f"\n=== {retriever_name} Evaluation Results ===")

        k_values = [1, 5, 10, 20, 30]

        print("\nRecall@k:")
        for k in k_values:
            metric = f"recall@{k}"
            if metric in results:
                print(
                    f"  Recall@{k}: {results[metric]:.4f} ± {results.get(f'{metric}_std', 0):.4f}"
                )

        print("\nNDCG@k:")
        for k in k_values:
            metric = f"ndcg@{k}"
            if metric in results:
                print(
                    f"  NDCG@{k}: {results[metric]:.4f} ± {results.get(f'{metric}_std', 0):.4f}"
                )

        print("\nHit@k:")
        for k in k_values:
            metric = f"hit@{k}"
            if metric in results:
                print(
                    f"  Hit@{k}: {results[metric]:.4f} ± {results.get(f'{metric}_std', 0):.4f}"
                )

        print("\nHit Count@k:")
        for k in k_values:
            metric = f"hit_count@{k}"
            if metric in results:
                print(
                    f"  Hit Count@{k}: {results[metric]:.4f} ± {results.get(f'{metric}_std', 0):.4f}"
                )


def create_evaluation_report(
    retrieval_system, retriever_names: List[str] = ["CLIP", "BGE", "VLM2Vec"]
):
    """Create comprehensive evaluation report for all retrievers"""

    evaluator = RetrievalEvaluator()
    all_results = {}

    for retriever_name in retriever_names:
        if retriever_name in retrieval_system.retrievers:
            print(f"\nEvaluating {retriever_name}...")
            results = evaluator.evaluate_within_species(
                retrieval_system, retriever_name
            )
            all_results[retriever_name] = results
            evaluator.print_evaluation_results(results, retriever_name)
        else:
            print(f"Retriever {retriever_name} not found!")

    return all_results


if __name__ == "__main__":
    # Example usage
    from retrieval_system import RetrievalSystem

    # Initialize system
    retrieval_system = RetrievalSystem()
    retrieval_system.load_data()
    retrieval_system.initialize_retrievers()

    # Extract embeddings and build indices
    for retriever_name in ["CLIP"]:  # Start with CLIP only for testing
        retrieval_system.extract_image_embeddings(retriever_name)
        retrieval_system.build_faiss_index(retriever_name)

    # Evaluate
    results = create_evaluation_report(retrieval_system, ["CLIP"])

    # Save results
    import json

    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
