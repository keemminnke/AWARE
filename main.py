"""
Adaptive Retrieval System - Main Entry Point
Test search using existing datasets
"""

import argparse
import sys, time
from pathlib import Path
from typing import Optional
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.adaptive_retrieval import AdaptiveRetrievalSystem
from src.metrics import RetrievalEvaluator


DATASET_ALIASES = {
    "mscoco": "mscoco2014_karpathy",
    "flickr": "flickr_1k_test",
}

DATASET_DISPLAY = {
    "mscoco2014_karpathy": "MSCOCO Karpathy Test",
    "flickr_1k_test": "Flickr 1K Test",
}

# Dataset name to path filter string mapping
DATASET_TO_PATH_FILTER = {
    "mscoco2014_karpathy": "mscoco2014",
    "flickr_1k_test": "flickr_1k",
}

# Per-dataset automatic split mapping
DATASET_AUTO_SPLIT = {
    "mscoco2014_karpathy": "test",
    "flickr_1k_test": None,  # Flickr is already test only
}

# Optimal hyperparameters per dataset (Sequential Tuning result)
DATASET_OPTIMAL_PARAMS = {
    "mscoco2014_karpathy": {
        "ace_threshold": 0.03,
        "boost_factor": 1.0,
        "blend_alpha": 0.2,
    },
    "flickr_1k_test": {
        "ace_threshold": 0.04,
        "boost_factor": 1.0,
        "blend_alpha": 0.3,
    },
}

# k values to use for evaluation metric calculation
EVAL_K_VALUES = [1, 5, 10, 20, 30]


def canonical_dataset_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    return DATASET_ALIASES.get(name.lower(), name.lower())


def display_dataset(name: Optional[str]) -> str:
    if not name:
        return "UNKNOWN"
    return DATASET_DISPLAY.get(name.lower(), name.upper())


def guess_dataset_from_path(path: str) -> str:
    lower = path.lower()
    if "mscoco" in lower:
        return DATASET_DISPLAY.get("mscoco2014_karpathy", "MSCOCO")
    if "flickr" in lower:
        return DATASET_DISPLAY.get("flickr_1k_test", "FLICKR")
    return "UNKNOWN"


def update_cumulative_stats(all_metrics, mrr_scores, query_count, args, use_progress_bar, progress_bar=None):
    """Calculate and display cumulative statistics"""
    avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0

    if use_progress_bar and progress_bar is not None:
        avg_r1 = (
            sum(m["recall@1"] for m in all_metrics) / len(all_metrics)
            if all_metrics
            else 0.0
        )
        avg_r10 = (
            sum(m["recall@10"] for m in all_metrics) / len(all_metrics)
            if all_metrics
            else 0.0
        )
        avg_r30 = (
            sum(m["recall@30"] for m in all_metrics) / len(all_metrics)
            if all_metrics
            else 0.0
        )
        progress_bar.set_postfix(
            {
                "R@1": f"{avg_r1:.1f}",
                "R@10": f"{avg_r10:.1f}",
                "R@30": f"{avg_r30:.1f}",
                "MRR": f"{avg_mrr:.3f}",
            }
        )
    else:
        avg_recall = sum(
            m[f"recall@{args.top_k}"] for m in all_metrics
        ) / len(all_metrics)
        avg_ndcg = sum(m[f"ndcg@{args.top_k}"] for m in all_metrics) / len(
            all_metrics
        )
        print(f"\n{'─'*80}")
        print(
            f"Cumulative average ({query_count} queries): "
            f"Recall@{args.top_k}={avg_recall:.1f}% | "
            f"NDCG@{args.top_k}={avg_ndcg:.1f}% | "
            f"MRR={avg_mrr:.4f}"
        )
        print(f"{'─'*80}")


def process_batch(
    system,
    evaluator,
    batch_queries,
    batch_start,
    args,
    all_metrics,
    mrr_scores,
    strategy_counts,
    use_progress_bar,
    split_image_paths=None,
    query_logs=None,
):
    """Process batch queries (improved GPU efficiency)"""
    import os

    # Prepare batch data
    batch_questions = [q["question"] for q in batch_queries]
    batch_indices = [q.get("img_id", 0) for q in batch_queries]

    search_k = max(args.top_k, 256)

    # Perform batch search
    start_time = time.time()
    # Convert dataset name for path filtering
    path_filter = (
        DATASET_TO_PATH_FILTER.get(args.dataset, args.dataset) if args.dataset else None
    )

    # Select retriever based on search_mode
    retriever_name = "CLIP" if args.search_mode in ["clip", "clip_blip"] else "BLIP"

    batch_results = system.adaptive_search_batch_gpu(
        retriever_name=retriever_name,
        questions=batch_questions,
        query_indices=batch_indices,
        k=search_k,
        verbose=False,
        dataset_name=path_filter,
        use_weighted_query=args.use_adaptive,
        use_rerank=args.use_rerank,
        search_mode=args.search_mode,
        boost_factor=args.boost_factor,
        blend_alpha=args.blend_alpha,
        batch_size=args.batch_size,
        split_image_paths=split_image_paths,
        use_blip_itm_rerank=args.use_blip_itm_rerank,
    )
    end_time = time.time()
    batch_latency = (end_time - start_time) * 1000 / len(batch_queries)

    # Process batch results
    for i, (paths, scores, info) in enumerate(batch_results):
        query_data = batch_queries[i]
        idx = batch_indices[i]
        question = batch_questions[i]

        # Perform evaluation
        metrics = evaluator.evaluate_single_query(
            retrieved_items=paths,
            relevant_items=[query_data["img_path"]],
            k_values=EVAL_K_VALUES,
        )
        all_metrics.append(metrics)

        # Calculate MRR
        gt_rank = next(
            (i + 1 for i, p in enumerate(paths) if p == query_data["img_path"]), 0
        )
        mrr_scores.append(1.0 / gt_rank if gt_rank > 0 else 0.0)

        # Update strategy count
        strategy_counts[info["strategy"]] += 1

        # Collect per-query logs (if query_logs is provided)
        if query_logs is not None:
            log_entry = {
                "query_idx": batch_start + i,
                "img_id": idx,
                "question": question,
                "gt_image": query_data["img_path"],
                "dataset": query_data.get("dataset", ""),
                "strategy": info["strategy"],
                "max_ace_score": info.get("max_ace_score", 0.0),
                "mean_ace_score": info.get("mean_ace_score", 0.0),
                "ace_threshold": info.get("ace_threshold", 0.0),
                "key_tokens": (
                    str([t[0] for t in info.get("key_tokens", [])])
                    if info.get("key_tokens")
                    else ""
                ),
                "gt_rank": gt_rank if gt_rank > 0 else -1,
                "recall@1": metrics["recall@1"],
                "recall@5": metrics["recall@5"],
                "recall@10": metrics["recall@10"],
                "ndcg@10": metrics["ndcg@10"],
                "mrr": mrr_scores[-1],
                "top_1_image": paths[0] if len(paths) > 0 else "",
                "top_1_score": float(scores[0]) if len(scores) > 0 else 0.0,
            }
            query_logs.append(log_entry)

        # Detailed output (non-progress bar mode)
        if not use_progress_bar:
            print(f"{'─'*80}")
            print(f"Query #{batch_start + i} (img_id={idx})")
            print(f"{'─'*80}")
            print(f"Question: {question[:100]}...")
            print(f"Image: {query_data['img_path']}")
            print(f"Dataset: {display_dataset(query_data.get('dataset'))}")

            if args.use_adaptive:
                print(f"\nStrategy: {info['strategy'].upper()}")
                if info.get("metrics", {}).get("attention_entropy") is not None:
                    print(f"Entropy: {info['metrics']['attention_entropy']:.4f}")
                    print(
                        f"Top3 Concentration: {info['metrics']['top3_concentration']:.4f}"
                    )

            # Search results
            print(f"\nSearch results (Top {args.top_k}):")
            for j, (path, score) in enumerate(
                zip(paths[: args.top_k], scores[: args.top_k]), 1
            ):
                is_gt = "✓ GT" if path == query_data["img_path"] else ""
                dataset_label = guess_dataset_from_path(path)
                print(
                    f"  {j}. [{dataset_label:11s}] {os.path.basename(path):<30} ({score:.4f}) {is_gt}"
                )

            # Real-time performance
            print(f"\nReal-time performance:")
            print(f"  Recall@{args.top_k}: {metrics[f'recall@{args.top_k}']:.1f}%")
            print(f"  NDCG@{args.top_k}: {metrics[f'ndcg@{args.top_k}']:.1f}%")
            print(f"  GT_Rank: {gt_rank if gt_rank > 0 else 'Not in top-30'}")

    return batch_latency


def test_adaptive_search(args, split_image_paths=None):
    """Test adaptive search"""

    print("\n" + "=" * 80)

    # Display search mode
    mode_names = {
        "clip": "CLIP Baseline",
        "blip": "BLIP Baseline",
        "clip_blip": "CLIP + BLIP Re-ranking"
    }
    mode_name = mode_names.get(args.search_mode, args.search_mode)

    if args.use_adaptive:
        print(f"Adaptive Retrieval System - {mode_name}")
    else:
        print(f"Standard Retrieval System - {mode_name}")

    if args.batch_size > 1:
        print(f"GPU batch mode: batch_size={args.batch_size}")
    print("=" * 80)

    # Initialize system
    print(f"\n[1] Initializing system...")
    system = AdaptiveRetrievalSystem(
        data_path=args.data_path,
        ace_threshold=args.ace_threshold,
        gpu_memory_fraction=args.gpu_memory_fraction,
        use_fp16=args.use_fp16,
    )

    latencies = []

    # Display GPU settings
    if args.gpu_memory_fraction < 1.0:
        print(f"  → GPU memory limit: {args.gpu_memory_fraction*100:.0f}%")
    if args.use_fp16:
        print(f"  → FP16 mode enabled")

    # Load data
    print(f"\n[2] Loading data...")
    queries = system.load_data()
    print(f"  → Loaded {len(queries):,} queries total")

    # Filter by dataset
    if args.dataset:
        queries = [
            q for q in queries if q.get("dataset", "").lower() == args.dataset.lower()
        ]
        print(
            f"  → Filtered dataset '{display_dataset(args.dataset)}': {len(queries):,} queries"
        )

        if len(queries) == 0:
            print(
                f"\nError: No queries found for dataset '{display_dataset(args.dataset)}'."
            )
            available = ", ".join(display_dataset(name) for name in DATASET_DISPLAY)
            print(f"Available datasets: {available}")
            sys.exit(1)

    # Split filtering (automatically applied per dataset)
    split_image_paths = None
    auto_split = DATASET_AUTO_SPLIT.get(args.dataset) if args.dataset else None

    if auto_split:
        # Split-based filtering (for MSCOCO)
        split_image_paths = set()
        for entry in queries:
            if entry.get("split", "").lower() == auto_split.lower():
                split_image_paths.add(entry["img_path"])

        print(
            f"  → '{auto_split}' split search scope: {len(split_image_paths):,} images"
        )

        # Also filter queries by split
        queries = [
            q for q in queries if q.get("split", "").lower() == auto_split.lower()
        ]
        print(f"  → '{auto_split}' split queries: {len(queries):,}")

        if len(queries) == 0:
            print(f"\nError: No queries found for '{auto_split}' split.")
            sys.exit(1)

    elif args.dataset == "flickr_1k_test":
        # For Flickr: dataset-based filtering (1,000 images only)
        split_image_paths = set()
        for entry in queries:
            if entry.get("dataset") == "flickr_1k_test":
                split_image_paths.add(entry["img_path"])

        print(
            f"  → Flickr search scope: {len(split_image_paths):,} images"
        )

    # Initialize retriever
    print(f"\n[3] Initializing CLIP Retriever...")
    system.initialize_retrievers()

    # Load embeddings and FAISS index
    print(f"\n[4] Loading embeddings and FAISS index...")
    system.load_embeddings_and_paths("CLIP")
    system.load_faiss_index("CLIP", args.data_path)

    # Select queries to test
    if args.query_indices:
        # Use specified indices
        test_indices = [int(idx) for idx in args.query_indices.split(",")]
        # Find indices from original data
        test_queries = []
        for idx in test_indices:
            if idx < len(system.queries):
                # Find the query from filtered queries
                original_query = system.queries[idx]
                if args.dataset:
                    if (
                        original_query.get("dataset", "").lower()
                        == args.dataset.lower()
                    ):
                        test_queries.append(original_query)
                else:
                    test_queries.append(original_query)
    else:
        # Use all filtered queries
        test_queries = queries

    if not test_queries:
        print(f"\nError: No queries to test.")
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"Test starting: {len(test_queries):,} queries")
    if args.dataset:
        dataset_info = display_dataset(args.dataset)
        if auto_split:
            dataset_info += f" ({auto_split} split)"
        print(f"Dataset: {dataset_info}")

    # Handle max_queries: -1 means all, otherwise specified count
    if args.max_queries == -1:
        queries_to_test = test_queries
        print(f"Mode: Test all queries ({len(queries_to_test):,})")
        use_progress_bar = True  # Use progress bar for all mode
    else:
        queries_to_test = test_queries[: args.max_queries]
        print(f"Mode: Test up to {args.max_queries} queries")
        use_progress_bar = False  # Use detailed output for partial mode

    print(f"{'='*80}\n")

    # Initialize performance evaluation
    evaluator = RetrievalEvaluator()
    all_metrics = []
    mrr_scores = []
    strategy_counts = {"global": 0, "weighted": 0, "blip_global": 0}

    # Collect per-query logs (only in adaptive mode)
    query_logs = [] if args.use_adaptive else None

    # Batch processing mode (batch_size > 1)
    if args.batch_size > 1:
        # Setup progress bar
        if use_progress_bar:
            progress_bar = tqdm(
                total=len(queries_to_test),
                desc="Processing batches",
                unit="query",
                ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            )

        # Process by batches
        for batch_start in range(0, len(queries_to_test), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(queries_to_test))
            batch_queries = queries_to_test[batch_start:batch_end]

            # Process batch
            batch_latency = process_batch(
                system,
                evaluator,
                batch_queries,
                batch_start,
                args,
                all_metrics,
                mrr_scores,
                strategy_counts,
                use_progress_bar,
                split_image_paths,
                query_logs,
            )

            latencies.append(batch_latency)

            # Cumulative statistics (every 10 queries)
            query_count = batch_start + len(batch_queries)
            if query_count % 10 == 0 or query_count == len(queries_to_test):
                update_cumulative_stats(all_metrics, mrr_scores, query_count, args, use_progress_bar, progress_bar if use_progress_bar else None)

            if use_progress_bar:
                progress_bar.update(len(batch_queries))

        if use_progress_bar:
            progress_bar.close()

    else:
        # Legacy single processing mode
        # Setup progress bar (all mode only)
        if use_progress_bar:
            progress_bar = tqdm(
                queries_to_test,
                desc="Processing queries",
                unit="query",
                ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            )
        else:
            progress_bar = queries_to_test

        # Test each query
        query_count = 0
        for query_data in progress_bar:
            query_count += 1
            # Find original index
            idx = query_data.get("img_id", 0)
            question = query_data["question"]

            # Detailed output (only when not using progress bar)
            if not use_progress_bar:
                print(f"{'─'*80}")
                print(f"Query (img_id={idx})")
                print(f"{'─'*80}")
                print(f"Question: {question[:100]}...")
                print(f"Image: {query_data['img_path']}")
                print(f"Dataset: {display_dataset(query_data.get('dataset'))}")

            # Perform adaptive search (search at least 30 for evaluation)
            search_k = max(args.top_k, 30)
            # Convert dataset name for path filtering
            path_filter = (
                DATASET_TO_PATH_FILTER.get(args.dataset, args.dataset)
                if args.dataset
                else None
            )
            paths, scores, info = system.adaptive_search(
                retriever_name="CLIP",
                question=question,
                query_idx=idx,
                k=search_k,
                verbose=args.verbose,
                dataset_name=path_filter,  # Use path filtering string
                use_weighted_query=args.use_adaptive,  # Whether to use weighted query
                boost_factor=args.boost_factor,
                blend_alpha=args.blend_alpha,
                split_image_paths=split_image_paths,
            )

            # Update strategy count
            strategy = info["strategy"].lower()
            if strategy in strategy_counts:
                strategy_counts[strategy] += 1

            # Display results (only when not using progress bar)
            if not use_progress_bar:
                if info.get("adaptive_enabled", True):
                    print(f"\nStrategy: {info['strategy'].upper()} (Adaptive)")
                else:
                    print(f"\nStrategy: {info['strategy'].upper()} (Standard)")

                if not args.verbose and info.get("adaptive_enabled", True):
                    if info.get("max_ace_score") is not None:
                        print(f"ACE Analysis:")
                        print(f"  - Max ACE Score: {info['max_ace_score']:.6f}")
                        print(
                            f"  - Threshold: {info.get('ace_threshold', 0.0387):.6f}"
                        )

                if info["strategy"] == "weighted":
                    print(f"Original query: '{info['original_query']}'")
                    if info.get("important_token_indices"):
                        print(f"Emphasized token indices: {info['important_token_indices']}")
                        print(f"Boost Factor: {info['boost_factor']}")

                print(f"\nTop {min(args.top_k, len(paths))} search results:")
                for i, (path, score) in enumerate(zip(paths, scores)):
                    filename = path.split("/")[-1]
                    dataset = guess_dataset_from_path(path)
                    # Compare with ground truth
                    is_gt = "✓ GT" if path == query_data["img_path"] else ""
                    print(
                        f"  {i+1}. [{dataset:11s}] {filename:30s} (score={score:.4f}) {is_gt}"
                    )

            # Performance evaluation (for multiple k values)
            ground_truth = [query_data["img_path"]]
            query_metrics = evaluator.evaluate_single_query(
                paths, ground_truth, k_values=EVAL_K_VALUES
            )
            all_metrics.append(query_metrics)

            # Calculate MRR (at what rank was the image found)
            try:
                gt_rank = paths.index(query_data["img_path"]) + 1
                mrr_scores.append(1.0 / gt_rank)
                if not use_progress_bar:
                    print(
                        f"\nPerformance: Recall@{args.top_k}={query_metrics[f'recall@{args.top_k}']:.1f}% | "
                        f"NDCG@{args.top_k}={query_metrics[f'ndcg@{args.top_k}']:.1f}% | "
                        f"GT_Rank={gt_rank}"
                    )
            except ValueError:
                mrr_scores.append(0.0)
                if not use_progress_bar:
                    print(
                        f"\nPerformance: Recall@{args.top_k}={query_metrics[f'recall@{args.top_k}']:.1f}% | "
                        f"NDCG@{args.top_k}={query_metrics[f'ndcg@{args.top_k}']:.1f}% | "
                        f"GT_Rank=N/A (not in top-{args.top_k})"
                    )

            # Update cumulative average (displayed as postfix in progress bar mode)
            if query_count % 10 == 0 or query_count == len(queries_to_test):
                update_cumulative_stats(all_metrics, mrr_scores, query_count, args, use_progress_bar, progress_bar if use_progress_bar else None)

            if not use_progress_bar:
                print()

    # Display final performance statistics
    print(f"{'='*80}")
    print(f"Test completed")
    print(f"{'='*80}")

    if len(all_metrics) > 0:
        print("\n" + "=" * 80)
        print(f"Final performance evaluation (total {len(all_metrics)} queries)")
        print("=" * 80)

        # Calculate averages for all k values
        results = {}
        for k in EVAL_K_VALUES:
            results[f"recall@{k}"] = sum(m[f"recall@{k}"] for m in all_metrics) / len(
                all_metrics
            )
            results[f"ndcg@{k}"] = sum(m[f"ndcg@{k}"] for m in all_metrics) / len(
                all_metrics
            )
        avg_mrr = sum(mrr_scores) / len(mrr_scores)

        # Display metrics in table format
        print(f"\n{'Metric':<15} {'@1':<8} {'@5':<8} {'@10':<8} {'@20':<8} {'@30':<8}")
        print("-" * 65)

        # Recall
        print(f"{'Recall':<15} ", end="")
        for k in EVAL_K_VALUES:
            print(f"{results[f'recall@{k}']:>7.2f} ", end="")
        print()

        # NDCG
        print(f"{'NDCG':<15} ", end="")
        for k in EVAL_K_VALUES:
            print(f"{results[f'ndcg@{k}']:>7.2f} ", end="")
        print()

        # MRR
        print(f"\n{'MRR:':<15} {avg_mrr:.4f}")
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            print(f"\nAverage Latency: {avg_latency:.2f} ms/query")
            print(
                f"Max Latency: {max(latencies):.2f} ms | Min Latency: {min(latencies):.2f} ms"
            )

        # Strategy distribution (in Adaptive mode)
        if args.use_adaptive:
            total_queries = strategy_counts["global"] + strategy_counts["weighted"]
            if total_queries > 0:
                global_pct = 100 * strategy_counts["global"] / total_queries
                weighted_pct = 100 * strategy_counts["weighted"] / total_queries
                print(f"\nStrategy distribution:")
                print(
                    f"  • Global:   {strategy_counts['global']:3d} ({global_pct:5.1f}%)"
                )
                print(
                    f"  • Weighted: {strategy_counts['weighted']:3d} ({weighted_pct:5.1f}%)"
                )

        # Rank distribution
        rank_distribution = {}
        for i, score in enumerate(mrr_scores):
            if score > 0:
                rank = int(1.0 / score)
                rank_distribution[rank] = rank_distribution.get(rank, 0) + 1

        if rank_distribution:
            print(f"\nRank distribution (Ground Truth found at):")
            for rank in sorted(rank_distribution.keys())[:10]:  # Top 10 ranks
                count = rank_distribution[rank]
                pct = 100 * count / len(all_metrics)
                bar = "█" * int(pct / 2)
                print(f"  Rank {rank:2d}: {count:3d} ({pct:5.1f}%) {bar}")

        print("=" * 80)

    # Save per-query logs (only in adaptive mode)
    if query_logs:
        import json
        import csv
        from datetime import datetime

        # Generate timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_suffix = f"_{args.dataset}" if args.dataset else ""

        # Save CSV
        csv_path = f"query_logs{dataset_suffix}_{timestamp}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            if query_logs:
                writer = csv.DictWriter(f, fieldnames=query_logs[0].keys())
                writer.writeheader()
                writer.writerows(query_logs)
        print(f"\nPer-query logs saved: {csv_path}")

        # Save JSON (with richer metadata)
        json_path = f"query_logs{dataset_suffix}_{timestamp}.json"
        log_data = {
            "metadata": {
                "timestamp": timestamp,
                "dataset": args.dataset,
                "total_queries": len(query_logs),
                "use_adaptive": args.use_adaptive,
                "ace_threshold": args.ace_threshold,
                "boost_factor": args.boost_factor,
                "blend_alpha": args.blend_alpha,
            },
            "queries": query_logs,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        print(f"Per-query logs saved (JSON): {json_path}")

    if args.use_adaptive:
        system.print_stats()
    else:
        print("\n" + "=" * 60)
        print("Standard Retrieval Statistics:")
        print(f"  Total queries: {system.stats['total_queries']}")
        print(f"  All queries used global search (adaptive disabled)")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Weighted Adaptive Retrieval System - Weight-based search test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # MSCOCO Test Split - Baseline (100 queries)
  python3 main.py --dataset mscoco --max_queries 100

  # MSCOCO Test Split - Adaptive (all)
  python3 main.py --dataset mscoco --use_adaptive --max_queries -1

  # Flickr 1K Test - Baseline (100 queries)
  python3 main.py --dataset flickr --max_queries 100

  # Flickr 1K Test - Adaptive (all)
  python3 main.py --dataset flickr --use_adaptive --max_queries -1

  # Adjust boost factor (important token emphasis ratio)
  python3 main.py --dataset mscoco --use_adaptive --boost_factor 3.0

  # Adjust blending ratio (EOS vs Weighted)
  python3 main.py --dataset mscoco --use_adaptive --blend_alpha 0.5
        """,
    )

    # Test configuration
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mscoco", "flickr"],
        default=None,
        help="Select dataset to test (mscoco: MSCOCO Test Split, flickr: Flickr 1K Test)",
    )
    parser.add_argument(
        "--query_indices",
        type=str,
        default=None,
        help="Test query indices (comma-separated, e.g.: 0,10,100)",
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=100,
        help="Maximum test queries (default: 100, -1 for all)",
    )
    parser.add_argument(
        "--top_k", type=int, default=30, help="Number of images to retrieve (default: 5)"
    )
    parser.add_argument("--verbose", action="store_true", help="Verbose output")

    # Retrieval mode selection
    parser.add_argument(
        "--search_mode",
        type=str,
        choices=["clip", "blip", "clip_blip"],
        default="clip",
        help="Search mode: clip (CLIP only), blip (BLIP only), clip_blip (CLIP + BLIP rerank). default: clip",
    )
    parser.add_argument(
        "--use_adaptive",
        action="store_true",
        help="Use Adaptive Retrieval (automatic global/weighted selection based on threshold). Can be used with --search_mode",
    )
    parser.add_argument(
        "--use_blip_itm_rerank",
        action="store_true",
        help="Use ITM re-ranking in BLIP mode (Stage 1: ITC fast search -> Stage 2: ITM+ITC rerank)",
    )
    # GPU efficiency
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="GPU embedding generation batch size (default: 128, recommended 32-128 depending on memory)",
    )
    parser.add_argument(
        "--gpu_memory_fraction",
        type=float,
        default=1.0,
        help="GPU memory usage ratio (0.0-1.0, default: 1.0=100%%)",
    )
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use FP16 (Mixed Precision) - 50%% memory reduction, minor accuracy loss",
    )
    # ACE paper-style single parameter
    parser.add_argument(
        "--ace_threshold",
        type=float,
        default=0.0387,  # This value is automatically replaced with dataset-specific optimum
        help="theta (ACE threshold) - used for strategy decision and token selection (default: auto-tuned per dataset)",
    )
    parser.add_argument(
        "--boost_factor",
        type=float,
        default=1.5,  # This value is automatically replaced with dataset-specific optimum
        help="Important token weight ratio - how much to emphasize important tokens (default: auto-tuned per dataset)",
    )
    parser.add_argument(
        "--blend_alpha",
        type=float,
        default=0.2,  # This value is automatically replaced with dataset-specific optimum
        help="EOS-weighted embedding blending ratio - 0=EOS only, 1=weighted only (default: auto-tuned per dataset)",
    )

    # Data path
    parser.add_argument(
        "--data_path", type=str, default="data", help="Data path (default: data)"
    )

    args = parser.parse_args()
    args.dataset_original = args.dataset
    args.dataset = canonical_dataset_name(args.dataset)

    # Set use_rerank based on search_mode (internal compatibility)
    args.use_rerank = (args.search_mode == "clip_blip")

    # Automatically apply optimal hyperparameters per dataset
    if args.dataset and args.use_adaptive:
        optimal_params = DATASET_OPTIMAL_PARAMS.get(args.dataset)
        if optimal_params:
            # Apply optimal values only if not explicitly specified from CLI
            parser_defaults = {
                'ace_threshold': 0.0387,
                'boost_factor': 1.5,
                'blend_alpha': 0.2,
            }

            # ace_threshold
            if args.ace_threshold == parser_defaults['ace_threshold']:
                args.ace_threshold = optimal_params['ace_threshold']
                print(f"Using optimal ace_threshold for {display_dataset(args.dataset)}: {args.ace_threshold}")

            # boost_factor
            if args.boost_factor == parser_defaults['boost_factor']:
                args.boost_factor = optimal_params['boost_factor']
                print(f"Using optimal boost_factor for {display_dataset(args.dataset)}: {args.boost_factor}")

            # blend_alpha
            if args.blend_alpha == parser_defaults['blend_alpha']:
                args.blend_alpha = optimal_params['blend_alpha']
                print(f"Using optimal blend_alpha for {display_dataset(args.dataset)}: {args.blend_alpha}")

    # Run test
    try:
        test_adaptive_search(args)
    except KeyboardInterrupt:
        print("\n\nInterrupted.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
