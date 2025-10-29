"""
Adaptive Retrieval System - Main Entry Point
기존 데이터셋을 사용한 검색 테스트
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

# 데이터셋 이름 → 경로 필터링용 문자열 매핑
DATASET_TO_PATH_FILTER = {
    "mscoco2014_karpathy": "mscoco2014",
    "flickr_1k_test": "flickr_1k",
}

# 데이터셋별 자동 split 매핑
DATASET_AUTO_SPLIT = {
    "mscoco2014_karpathy": "test",
    "flickr_1k_test": None,  # flickr는 이미 test only
}

# 데이터셋별 최적 하이퍼파라미터 (Sequential Tuning 결과)
DATASET_OPTIMAL_PARAMS = {
    "mscoco2014_karpathy": {
        "rind_threshold": 0.03,
        "boost_factor": 1.0,
        "blend_alpha": 0.2,
    },
    "flickr_1k_test": {
        "rind_threshold": 0.04,
        "boost_factor": 1.0,
        "blend_alpha": 0.3,
    },
}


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
    """배치 쿼리 처리 (GPU 효율성 향상)"""
    import os

    # 배치 데이터 준비
    batch_questions = [q["question"] for q in batch_queries]
    batch_indices = [q.get("img_id", 0) for q in batch_queries]

    search_k = max(args.top_k, 128)

    # 배치 검색 수행
    start_time = time.time()
    # 경로 필터링용 데이터셋 이름 변환
    path_filter = (
        DATASET_TO_PATH_FILTER.get(args.dataset, args.dataset) if args.dataset else None
    )

    # search_mode에 따라 retriever 선택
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

    # 배치 결과 처리
    for i, (paths, scores, info) in enumerate(batch_results):
        query_data = batch_queries[i]
        idx = batch_indices[i]
        question = batch_questions[i]

        # 평가 수행
        metrics = evaluator.evaluate_single_query(
            retrieved_items=paths,
            relevant_items=[query_data["img_path"]],
            k_values=[1, 5, 10, 20, 30],
        )
        all_metrics.append(metrics)

        # MRR 계산
        gt_rank = next(
            (i + 1 for i, p in enumerate(paths) if p == query_data["img_path"]), 0
        )
        mrr_scores.append(1.0 / gt_rank if gt_rank > 0 else 0.0)

        # 전략 카운트
        strategy_counts[info["strategy"]] += 1

        # 쿼리별 로그 수집 (query_logs가 제공된 경우)
        if query_logs is not None:
            log_entry = {
                "query_idx": batch_start + i,
                "img_id": idx,
                "question": question,
                "gt_image": query_data["img_path"],
                "dataset": query_data.get("dataset", ""),
                "strategy": info["strategy"],
                "max_rind_score": info.get("max_rind_score", 0.0),
                "mean_rind_score": info.get("mean_rind_score", 0.0),
                "rind_threshold": info.get("rind_threshold", 0.0),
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

        # 상세 출력 (비진행바 모드)
        if not use_progress_bar:
            print(f"{'─'*80}")
            print(f"Query #{batch_start + i} (img_id={idx})")
            print(f"{'─'*80}")
            print(f"Question: {question[:100]}...")
            print(f"Image: {query_data['img_path']}")
            print(f"Dataset: {display_dataset(query_data.get('dataset'))}")

            if args.use_adaptive:
                print(f"\n전략: {info['strategy'].upper()}")
                if info.get("metrics", {}).get("attention_entropy") is not None:
                    print(f"Entropy: {info['metrics']['attention_entropy']:.4f}")
                    print(
                        f"Top3 Concentration: {info['metrics']['top3_concentration']:.4f}"
                    )

            # 검색 결과
            print(f"\n검색 결과 (Top {args.top_k}):")
            for j, (path, score) in enumerate(
                zip(paths[: args.top_k], scores[: args.top_k]), 1
            ):
                is_gt = "✓ GT" if path == query_data["img_path"] else ""
                dataset_label = guess_dataset_from_path(path)
                print(
                    f"  {j}. [{dataset_label:11s}] {os.path.basename(path):<30} ({score:.4f}) {is_gt}"
                )

            # 실시간 성능
            print(f"\n실시간 성능:")
            print(f"  Recall@{args.top_k}: {metrics[f'recall@{args.top_k}']:.1f}%")
            print(f"  NDCG@{args.top_k}: {metrics[f'ndcg@{args.top_k}']:.1f}%")
            print(f"  GT_Rank: {gt_rank if gt_rank > 0 else 'Not in top-30'}")

    return batch_latency


def test_adaptive_search(args, split_image_paths=None):
    """Adaptive search 테스트"""

    print("\n" + "=" * 80)

    # Search mode 출력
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
        print(f"🚀 GPU 배치 모드: batch_size={args.batch_size}")
    print("=" * 80)

    # 시스템 초기화
    print(f"\n[1] 시스템 초기화...")
    system = AdaptiveRetrievalSystem(
        data_path=args.data_path,
        rind_threshold=args.rind_threshold,
        gpu_memory_fraction=args.gpu_memory_fraction,
        use_fp16=args.use_fp16,
    )

    latencies = []

    # GPU 설정 출력
    if args.gpu_memory_fraction < 1.0:
        print(f"  → GPU 메모리 제한: {args.gpu_memory_fraction*100:.0f}%")
    if args.use_fp16:
        print(f"  → FP16 모드 활성화")

    # 데이터 로드
    print(f"\n[2] 데이터 로드...")
    queries = system.load_data()
    print(f"  → 총 {len(queries):,}개 쿼리 로드")

    # 데이터셋 필터링
    if args.dataset:
        original_count = len(queries)
        queries = [
            q for q in queries if q.get("dataset", "").lower() == args.dataset.lower()
        ]
        print(
            f"  → 데이터셋 '{display_dataset(args.dataset)}' 필터링: {len(queries):,}개"
        )

        if len(queries) == 0:
            print(
                f"\n오류: '{display_dataset(args.dataset)}' 데이터셋에 해당하는 쿼리가 없습니다."
            )
            available = ", ".join(display_dataset(name) for name in DATASET_DISPLAY)
            print(f"사용 가능한 데이터셋: {available}")
            sys.exit(1)

    # Split 필터링 (데이터셋별 자동 적용)
    split_image_paths = None
    auto_split = DATASET_AUTO_SPLIT.get(args.dataset) if args.dataset else None

    # 데이터 로드
    all_data = system.load_data()

    if auto_split:
        # Split 기반 필터링 (MSCOCO의 경우)
        split_image_paths = set()
        for entry in all_data:
            if entry.get("split", "").lower() == auto_split.lower():
                split_image_paths.add(entry["img_path"])

        print(
            f"  → '{auto_split}' split 검색 범위: {len(split_image_paths):,}개 이미지"
        )
    elif args.dataset == "flickr_1k_test":
        # Flickr의 경우: 데이터셋 기반 필터링 (1,000개 이미지만)
        split_image_paths = set()
        for entry in all_data:
            if entry.get("dataset") == "flickr_1k_test":
                split_image_paths.add(entry["img_path"])

        print(
            f"  → Flickr 검색 범위: {len(split_image_paths):,}개 이미지"
        )

    # 쿼리 필터링 (auto_split이 있는 경우에만)
    if auto_split:
        original_count = len(queries)
        queries = [
            q for q in queries if q.get("split", "").lower() == auto_split.lower()
        ]
        print(f"  → '{auto_split}' split 쿼리: {len(queries):,}개")

        if len(queries) == 0:
            print(f"\n오류: '{auto_split}' split에 해당하는 쿼리가 없습니다.")
            sys.exit(1)

    # Retriever 초기화
    print(f"\n[3] CLIP Retriever 초기화...")
    system.initialize_retrievers()

    # 임베딩 및 인덱스 로드
    print(f"\n[4] 임베딩 및 FAISS 인덱스 로드...")
    system.load_embeddings_and_paths("CLIP")
    system.load_faiss_index("CLIP", args.data_path)

    # 테스트할 쿼리 선택
    if args.query_indices:
        # 지정된 인덱스 사용
        test_indices = [int(idx) for idx in args.query_indices.split(",")]
        # 원본 데이터에서의 인덱스를 찾기
        test_queries = []
        for idx in test_indices:
            if idx < len(system.queries):
                # 필터링된 queries에서 해당 쿼리 찾기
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
        # 필터링된 전체 쿼리 사용
        test_queries = queries

    if not test_queries:
        print(f"\n오류: 테스트할 쿼리가 없습니다.")
        sys.exit(1)

    print(f"\n{'='*80}")
    print(f"테스트 시작: {len(test_queries):,}개 쿼리")
    if args.dataset:
        dataset_info = display_dataset(args.dataset)
        if auto_split:
            dataset_info += f" ({auto_split} split)"
        print(f"데이터셋: {dataset_info}")

    # max_queries 처리: -1이면 전체, 그 외에는 해당 개수만큼
    if args.max_queries == -1:
        queries_to_test = test_queries
        print(f"모드: 전체 쿼리 테스트 ({len(queries_to_test):,}개)")
        use_progress_bar = True  # 전체 모드에서는 진행 바 사용
    else:
        queries_to_test = test_queries[: args.max_queries]
        print(f"모드: 최대 {args.max_queries}개 테스트")
        use_progress_bar = False  # 일부 모드에서는 상세 출력

    print(f"{'='*80}\n")

    # 성능 평가 초기화
    evaluator = RetrievalEvaluator()
    all_metrics = []
    mrr_scores = []
    strategy_counts = {"global": 0, "weighted": 0, "blip_global": 0}

    # 쿼리별 로그 수집 (adaptive 모드에서만)
    query_logs = [] if args.use_adaptive else None

    # 배치 처리 모드 (batch_size > 1)
    if args.batch_size > 1:
        # 진행 바 설정
        if use_progress_bar:
            progress_bar = tqdm(
                total=len(queries_to_test),
                desc="Processing batches",
                unit="query",
                ncols=100,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            )

        # 배치 단위로 처리
        for batch_start in range(0, len(queries_to_test), args.batch_size):
            batch_end = min(batch_start + args.batch_size, len(queries_to_test))
            batch_queries = queries_to_test[batch_start:batch_end]

            # 배치 처리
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

            # 누적 통계 (10개마다)
            query_count = batch_start + len(batch_queries)
            if query_count % 10 == 0 or query_count == len(queries_to_test):
                avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0

                if use_progress_bar:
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
                        f"누적 평균 ({query_count}개): "
                        f"Recall@{args.top_k}={avg_recall:.1f}% | "
                        f"NDCG@{args.top_k}={avg_ndcg:.1f}% | "
                        f"MRR={avg_mrr:.4f}"
                    )
                    print(f"{'─'*80}")

            if use_progress_bar:
                progress_bar.update(len(batch_queries))

        if use_progress_bar:
            progress_bar.close()

    else:
        # 기존 단일 처리 모드
        # 진행 바 설정 (전체 모드일 때만)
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

        # 각 쿼리 테스트
        query_count = 0
        for query_data in progress_bar:
            query_count += 1
            # 원본 인덱스 찾기
            idx = query_data.get("img_id", 0)
            question = query_data["question"]

            # 상세 출력 (진행 바 사용 안 할 때만)
            if not use_progress_bar:
                print(f"{'─'*80}")
                print(f"Query (img_id={idx})")
                print(f"{'─'*80}")
                print(f"Question: {question[:100]}...")
                print(f"Image: {query_data['img_path']}")
                print(f"Dataset: {display_dataset(query_data.get('dataset'))}")

            # Adaptive search 수행 (평가를 위해 최소 30개 검색)
            search_k = max(args.top_k, 30)
            # 경로 필터링용 데이터셋 이름 변환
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
                dataset_name=path_filter,  # 경로 필터링용 문자열 사용
                use_weighted_query=args.use_adaptive,  # 가중치 쿼리 사용 여부
                boost_factor=args.boost_factor,
                blend_alpha=args.blend_alpha,
                split_image_paths=split_image_paths,
            )

            # 전략 카운트 업데이트
            strategy = info["strategy"].lower()
            if strategy in strategy_counts:
                strategy_counts[strategy] += 1

            # 결과 출력 (진행 바 사용 안 할 때만)
            if not use_progress_bar:
                if info.get("adaptive_enabled", True):
                    print(f"\n전략: {info['strategy'].upper()} (Adaptive)")
                else:
                    print(f"\n전략: {info['strategy'].upper()} (Standard)")

                if not args.verbose and info.get("adaptive_enabled", True):
                    if info.get("max_rind_score") is not None:
                        print(f"RIND 분석:")
                        print(f"  - Max RIND Score: {info['max_rind_score']:.6f}")
                        print(
                            f"  - Threshold: {info.get('rind_threshold', 0.0387):.6f}"
                        )

                if info["strategy"] == "weighted":
                    print(f"원문 쿼리 유지: '{info['original_query']}'")
                    if info.get("important_token_indices"):
                        print(f"강조된 토큰 인덱스: {info['important_token_indices']}")
                        print(f"Boost Factor: {info['boost_factor']}")

                print(f"\nTop {min(args.top_k, len(paths))} 검색 결과:")
                for i, (path, score) in enumerate(zip(paths, scores)):
                    filename = path.split("/")[-1]
                    dataset = guess_dataset_from_path(path)
                    # Ground truth와 비교
                    is_gt = "✓ GT" if path == query_data["img_path"] else ""
                    print(
                        f"  {i+1}. [{dataset:11s}] {filename:30s} (score={score:.4f}) {is_gt}"
                    )

            # 성능 평가 (여러 k 값에 대해)
            ground_truth = [query_data["img_path"]]
            k_values = [1, 5, 10, 20, 30]
            query_metrics = evaluator.evaluate_single_query(
                paths, ground_truth, k_values=k_values
            )
            all_metrics.append(query_metrics)

            # MRR 계산 (자기 자신을 몇 위에서 찾았는지)
            try:
                gt_rank = paths.index(query_data["img_path"]) + 1
                mrr_scores.append(1.0 / gt_rank)
                if not use_progress_bar:
                    print(
                        f"\n성능: Recall@{args.top_k}={query_metrics[f'recall@{args.top_k}']:.1f}% | "
                        f"NDCG@{args.top_k}={query_metrics[f'ndcg@{args.top_k}']:.1f}% | "
                        f"GT_Rank={gt_rank}"
                    )
            except ValueError:
                mrr_scores.append(0.0)
                if not use_progress_bar:
                    print(
                        f"\n성능: Recall@{args.top_k}={query_metrics[f'recall@{args.top_k}']:.1f}% | "
                        f"NDCG@{args.top_k}={query_metrics[f'ndcg@{args.top_k}']:.1f}% | "
                        f"GT_Rank=N/A (not in top-{args.top_k})"
                    )

            # 누적 평균 업데이트 (진행 바 모드에서는 postfix로 표시)
            if query_count % 10 == 0 or query_count == len(queries_to_test):
                avg_mrr = sum(mrr_scores) / len(mrr_scores)

                if use_progress_bar:
                    # tqdm postfix 업데이트 (주요 k 값들만)
                    avg_r1 = sum(m["recall@1"] for m in all_metrics) / len(all_metrics)
                    avg_r10 = sum(m["recall@10"] for m in all_metrics) / len(
                        all_metrics
                    )
                    avg_r30 = sum(m["recall@30"] for m in all_metrics) / len(
                        all_metrics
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
                    # 상세 모드에서는 기존처럼 출력
                    avg_recall = sum(
                        m[f"recall@{args.top_k}"] for m in all_metrics
                    ) / len(all_metrics)
                    avg_ndcg = sum(m[f"ndcg@{args.top_k}"] for m in all_metrics) / len(
                        all_metrics
                    )
                    print(f"\n{'─'*80}")
                    print(
                        f" 누적 평균 ({query_count}개): "
                        f"Recall@{args.top_k}={avg_recall:.1f}% | "
                        f"NDCG@{args.top_k}={avg_ndcg:.1f}% | "
                        f"MRR={avg_mrr:.4f}"
                    )
                    print(f"{'─'*80}")

            if not use_progress_bar:
                print()

    # 최종 성능 통계 출력
    print(f"{'='*80}")
    print(f"테스트 완료")
    print(f"{'='*80}")

    if len(all_metrics) > 0:
        print("\n" + "=" * 80)
        print(f"최종 성능 평가 결과 (총 {len(all_metrics)}개 쿼리)")
        print("=" * 80)

        # 모든 k 값에 대해 평균 계산
        k_values = [1, 5, 10, 20, 30]
        results = {}
        for k in k_values:
            results[f"recall@{k}"] = sum(m[f"recall@{k}"] for m in all_metrics) / len(
                all_metrics
            )
            results[f"ndcg@{k}"] = sum(m[f"ndcg@{k}"] for m in all_metrics) / len(
                all_metrics
            )
        avg_mrr = sum(mrr_scores) / len(mrr_scores)

        # 메트릭별로 표 형식 출력
        print(f"\n{'Metric':<15} {'@1':<8} {'@5':<8} {'@10':<8} {'@20':<8} {'@30':<8}")
        print("-" * 65)

        # Recall
        print(f"{'Recall':<15} ", end="")
        for k in k_values:
            print(f"{results[f'recall@{k}']:>7.2f} ", end="")
        print()

        # NDCG
        print(f"{'NDCG':<15} ", end="")
        for k in k_values:
            print(f"{results[f'ndcg@{k}']:>7.2f} ", end="")
        print()

        # MRR
        print(f"\n{'MRR:':<15} {avg_mrr:.4f}")
        if latencies:
            avg_latency = sum(latencies) / len(latencies)
            print(f"\n평균 Latency: {avg_latency:.2f} ms/쿼리")
            print(
                f"최대 Latency: {max(latencies):.2f} ms | 최소 Latency: {min(latencies):.2f} ms"
            )

        # 전략 분포 (Adaptive 모드일 때)
        if args.use_adaptive:
            total_queries = strategy_counts["global"] + strategy_counts["weighted"]
            if total_queries > 0:
                global_pct = 100 * strategy_counts["global"] / total_queries
                weighted_pct = 100 * strategy_counts["weighted"] / total_queries
                print(f"\n전략 분포:")
                print(
                    f"  • Global:   {strategy_counts['global']:3d}개 ({global_pct:5.1f}%)"
                )
                print(
                    f"  • Weighted: {strategy_counts['weighted']:3d}개 ({weighted_pct:5.1f}%)"
                )

        # 순위 분포
        rank_distribution = {}
        for i, score in enumerate(mrr_scores):
            if score > 0:
                rank = int(1.0 / score)
                rank_distribution[rank] = rank_distribution.get(rank, 0) + 1

        if rank_distribution:
            print(f"\n순위 분포 (Ground Truth 발견 위치):")
            for rank in sorted(rank_distribution.keys())[:10]:  # Top 10 ranks
                count = rank_distribution[rank]
                pct = 100 * count / len(all_metrics)
                bar = "█" * int(pct / 2)
                print(f"  Rank {rank:2d}: {count:3d}개 ({pct:5.1f}%) {bar}")

        print("=" * 80)

    # 쿼리별 로그 저장 (adaptive 모드에서만)
    if query_logs:
        import json
        import csv
        from datetime import datetime

        # 타임스탬프 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_suffix = f"_{args.dataset}" if args.dataset else ""

        # CSV 저장
        csv_path = f"query_logs{dataset_suffix}_{timestamp}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            if query_logs:
                writer = csv.DictWriter(f, fieldnames=query_logs[0].keys())
                writer.writeheader()
                writer.writerows(query_logs)
        print(f"\n✓ 쿼리별 로그 저장: {csv_path}")

        # JSON 저장 (더 풍부한 메타데이터 포함)
        json_path = f"query_logs{dataset_suffix}_{timestamp}.json"
        log_data = {
            "metadata": {
                "timestamp": timestamp,
                "dataset": args.dataset,
                "total_queries": len(query_logs),
                "use_adaptive": args.use_adaptive,
                "rind_threshold": args.rind_threshold,
                "boost_factor": args.boost_factor,
                "blend_alpha": args.blend_alpha,
            },
            "queries": query_logs,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        print(f"✓ 쿼리별 로그 저장 (JSON): {json_path}")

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
        description="Weighted Adaptive Retrieval System - 가중치 기반 검색 테스트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예제:
  # MSCOCO Test Split - Baseline (100개)
  python3 main.py --dataset mscoco --max_queries 100
 
  # MSCOCO Test Split - Adaptive (전체)
  python3 main.py --dataset mscoco --use_adaptive --max_queries -1
 
  # Flickr 1K Test - Baseline (100개)
  python3 main.py --dataset flickr --max_queries 100
 
  # Flickr 1K Test - Adaptive (전체)
  python3 main.py --dataset flickr --use_adaptive --max_queries -1
  
  # Boost factor 조정 (중요 토큰 강조 배율)
  python3 main.py --dataset mscoco --use_adaptive --boost_factor 3.0
  
  # 블렌딩 비율 조정 (EOS vs Weighted)
  python3 main.py --dataset mscoco --use_adaptive --blend_alpha 0.5
        """,
    )

    # 테스트 설정
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["mscoco", "flickr"],
        default=None,
        help="테스트할 데이터셋 선택 (mscoco: MSCOCO Test Split, flickr: Flickr 1K Test)",
    )
    parser.add_argument(
        "--query_indices",
        type=str,
        default=None,
        help="테스트할 쿼리 인덱스 (쉼표로 구분, 예: 0,10,100)",
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=100,
        help="최대 테스트 쿼리 개수 (default: 100, -1이면 전체)",
    )
    parser.add_argument(
        "--top_k", type=int, default=30, help="검색할 이미지 개수 (default: 5)"
    )
    parser.add_argument("--verbose", action="store_true", help="상세 출력")

    # Retrieval 모드 선택
    parser.add_argument(
        "--search_mode",
        type=str,
        choices=["clip", "blip", "clip_blip"],
        default="clip",
        help="검색 모드 선택: clip (CLIP만), blip (BLIP만), clip_blip (CLIP + BLIP rerank). default: clip",
    )
    parser.add_argument(
        "--use_adaptive",
        action="store_true",
        help="Adaptive Retrieval 사용 (임계값 기반 global/weighted 자동 선택). --search_mode와 함께 사용 가능",
    )
    parser.add_argument(
        "--use_rerank",
        action="store_true",
        help="[Deprecated] BLIP re-ranking 사용. 대신 --search_mode clip_blip 사용 권장",
    )
    parser.add_argument(
        "--use_blip_itm_rerank",
        action="store_true",
        help="BLIP 모드에서 ITM re-ranking 사용 (Stage 1: ITC fast search → Stage 2: ITM+ITC rerank)",
    )
    # GPU 효율성
    parser.add_argument(
        "--batch_size",
        type=int,
        default=128,
        help="GPU 임베딩 생성 배치 크기 (default: 128, 메모리에 따라 32-128 권장)",
    )
    parser.add_argument(
        "--gpu_memory_fraction",
        type=float,
        default=1.0,
        help="GPU 메모리 사용 비율 (0.0-1.0, default: 1.0=100%%)",
    )
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="FP16 (Mixed Precision) 사용 - 메모리 50%% 절감, 약간의 정확도 손실",
    )
    # RIND 논문식 단일 파라미터
    parser.add_argument(
        "--rind_threshold",
        type=float,
        default=0.0387,  # 이 값은 데이터셋별 최적값으로 자동 대체됨
        help="θ (RIND 임계값) - 전략 결정 + 토큰 선택에 사용 (default: auto-tuned per dataset)",
    )
    parser.add_argument(
        "--boost_factor",
        type=float,
        default=1.5,  # 이 값은 데이터셋별 최적값으로 자동 대체됨
        help="중요 토큰 가중치 배율 - 중요 토큰을 몇 배 강조할지 (default: auto-tuned per dataset)",
    )
    parser.add_argument(
        "--blend_alpha",
        type=float,
        default=0.2,  # 이 값은 데이터셋별 최적값으로 자동 대체됨
        help="EOS-weighted 임베딩 블렌딩 비율 - 0=EOS만, 1=weighted만 (default: auto-tuned per dataset)",
    )

    # 데이터 경로
    parser.add_argument(
        "--data_path", type=str, default="data", help="데이터 경로 (default: data)"
    )

    args = parser.parse_args()
    args.dataset_original = args.dataset
    args.dataset = canonical_dataset_name(args.dataset)

    # Backward compatibility: --use_rerank를 search_mode로 변환
    if args.use_rerank and args.search_mode == "clip":
        args.search_mode = "clip_blip"
        print("ℹ️  --use_rerank is deprecated. Using --search_mode clip_blip instead.")

    # search_mode에 따라 use_rerank 설정 (내부 호환성)
    args.use_rerank = (args.search_mode == "clip_blip")

    # 데이터셋별 최적 하이퍼파라미터 자동 적용
    if args.dataset and args.use_adaptive:
        optimal_params = DATASET_OPTIMAL_PARAMS.get(args.dataset)
        if optimal_params:
            # CLI에서 명시적으로 지정하지 않은 경우에만 최적값 적용
            parser_defaults = {
                'rind_threshold': 0.0387,
                'boost_factor': 1.5,
                'blend_alpha': 0.2,
            }

            # rind_threshold
            if args.rind_threshold == parser_defaults['rind_threshold']:
                args.rind_threshold = optimal_params['rind_threshold']
                print(f"📊 Using optimal rind_threshold for {display_dataset(args.dataset)}: {args.rind_threshold}")

            # boost_factor
            if args.boost_factor == parser_defaults['boost_factor']:
                args.boost_factor = optimal_params['boost_factor']
                print(f"📊 Using optimal boost_factor for {display_dataset(args.dataset)}: {args.boost_factor}")

            # blend_alpha
            if args.blend_alpha == parser_defaults['blend_alpha']:
                args.blend_alpha = optimal_params['blend_alpha']
                print(f"📊 Using optimal blend_alpha for {display_dataset(args.dataset)}: {args.blend_alpha}")

    # 테스트 실행
    try:
        test_adaptive_search(args)
    except KeyboardInterrupt:
        print("\n\n중단됨.")
        sys.exit(0)
    except Exception as e:
        print(f"\n오류 발생: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
