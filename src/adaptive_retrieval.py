"""
Adaptive Retrieval System: CLIP Attention 기반 동적 전역/영역 검색
"""

import torch
import numpy as np
from typing import List, Tuple, Dict
from src.retrieval import RetrievalSystem
from src.adaptive_retrieval_strategy import (
    create_adaptive_retrieval_strategy,
    AdaptiveRetrievalStrategy,
)
from src.blip import re_rank_blip_ultrafast, re_rank_blip_ultrafast_batch


class AdaptiveRetrievalSystem(RetrievalSystem):
    """
    Attention 기반으로 동적으로 전역 vs 영역 검색을 결정하는 시스템
    """

    def __init__(
        self,
        data_path: str = "data",
        # RIND 논문식 단일 파라미터
        rind_threshold: float = 0.0387,  # θ: RIND 임계값 (~30% weighted)
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        # GPU 제어 파라미터
        gpu_memory_fraction: float = 1.0,
        use_fp16: bool = False,
    ):
        super().__init__(
            data_path,
            device,
            gpu_memory_fraction=gpu_memory_fraction,
            use_fp16=use_fp16,
        )
        self.gpu_memory_fraction = gpu_memory_fraction
        self.use_fp16 = use_fp16

        # RIND 기반 Adaptive Retrieval 전략 초기화 (논문식)
        print("Initializing RIND-based Adaptive Retrieval Strategy (paper-style)...")
        self.adaptive_strategy = create_adaptive_retrieval_strategy(
            clip_model_name="openai/clip-vit-large-patch14-336",
            device=device,
            rind_threshold=rind_threshold,
        )
        print(f"RIND Strategy initialized! (θ={rind_threshold:.6f}, SRIND=Hi×amax×si)")

        # CLIP Tokenizer 초기화 (한번만, offset mapping 지원)
        print("Loading CLIP tokenizer for token mapping...")
        from transformers import CLIPTokenizerFast

        self.clip_tokenizer = CLIPTokenizerFast.from_pretrained(
            "openai/clip-vit-large-patch14-336"
        )
        print("CLIP tokenizer loaded!")

        # 통계 추적
        self.stats = {"global_searches": 0, "weighted_searches": 0, "total_queries": 0}

    def load_data(self) -> List[Dict]:
        """Load and convert image-caption dataset to query format"""
        image_entries = super().load_data()

        # Convert each caption to a separate query
        queries = []
        for entry in image_entries:
            if "captions" in entry and entry["captions"]:
                # Create a separate query for each caption
                for caption in entry["captions"]:
                    query = entry.copy()
                    query["question"] = caption
                    queries.append(query)
            elif "question" not in entry:
                # If no captions, skip or use empty
                entry["question"] = ""
                queries.append(entry)

        return queries

    def adaptive_search(
        self,
        retriever_name: str,
        question: str,
        query_idx: int,
        k: int = 10,
        verbose: bool = False,
        dataset_name: str = None,
        use_weighted_query: bool = True,
        use_rerank: bool = False,
        boost_factor: float = 2.0,
        blend_alpha: float = 0.3,
        split_image_paths: set = None,
    ) -> Tuple[List[str], np.ndarray, Dict]:
        """
        가중치 기반 Adaptive 검색 (원문 쿼리 유지 + 토큰 가중치)

        Args:
            retriever_name: 사용할 retriever 이름 (e.g., "CLIP")
            question: 검색 쿼리 (원문 그대로 유지!)
            query_idx: 쿼리 인덱스
            k: 검색할 결과 개수
            verbose: 상세 출력 여부
            dataset_name: 검색할 데이터셋
            use_weighted_query: True면 중요 토큰에 가중치 적용, False면 일반 검색
            boost_factor: 중요 토큰에 적용할 가중치 배율

        Returns:
            (retrieved_paths, scores, strategy_info)
            - retrieved_paths: 검색된 이미지 경로들
            - scores: 유사도 점수들
            - strategy_info: 전략 결정 정보
        """
        # 가중치 미적용 - 일반 검색
        if not use_weighted_query:
            if verbose:
                print(f"-> Using standard search (weighted query disabled)")

            # 사전 후보 제한: dataset/split 기준으로 인덱스를 제한하여 검색
            if dataset_name:
                retrieved_paths, scores = self.search_by_dataset(
                    retriever_name,
                    question,
                    dataset_name,
                    k=k,
                    split_image_paths=split_image_paths,
                )
            else:
                retrieved_paths, scores = self.search_global(
                    retriever_name,
                    question,
                    k=k,
                    split_image_paths=split_image_paths,
                )

            # BLIP re-ranking for non-weighted path
            if use_rerank:
                reranked = re_rank_blip_ultrafast(
                    text_query=question,
                    image_paths=retrieved_paths,
                    alpha=0.7,
                    batch_size=64,
                    top_k=len(retrieved_paths)
                )
                retrieved_paths, scores = zip(*reranked)

            # 통계 업데이트
            self.stats["total_queries"] += 1
            self.stats["global_searches"] += 1

            strategy_info = {
                "strategy": "global",
                "original_query": question,
                "reconstructed_query": question,
                "key_tokens": [],
                "metrics": {"attention_entropy": None, "top3_concentration": None},
                "weighted_query_enabled": False,
            }

            return retrieved_paths, scores, strategy_info

        # 1. 쿼리 분석 - RIND 기반 전략 결정
        analysis = self.adaptive_strategy.process_query(question, verbose=verbose)

        # 2. RIND 전략에 따라 분기
        rind_strategy = analysis["strategy"]  # "weighted" or "global"
        key_tokens = analysis["key_tokens"]  # [(token, weight, pos), ...]

        # RIND가 global을 선택하거나 중요 토큰이 없으면 원래 encode_text() 사용
        if rind_strategy == "global" or len(key_tokens) == 0:
            if verbose:
                print(
                    f"-> Using GLOBAL search (RIND strategy: {rind_strategy}, key_tokens: {len(key_tokens)})"
                )

            # 사전 후보 제한: dataset/split 기준으로 인덱스를 제한하여 검색
            if dataset_name:
                retrieved_paths, scores = self.search_by_dataset(
                    retriever_name=retriever_name,
                    text_query=question,
                    dataset_name=dataset_name,
                    k=k,
                    split_image_paths=split_image_paths,
                )
            else:
                retrieved_paths, scores = self.search_global(
                    retriever_name=retriever_name,
                    text_query=question,
                    k=k,
                    split_image_paths=split_image_paths,
                )

            # BLIP re-ranking for global search (base CLIP + BLIP)
            if use_rerank:
                reranked = re_rank_blip_ultrafast(
                    text_query=question,
                    image_paths=retrieved_paths,
                    alpha=0.7,
                    batch_size=64,
                    top_k=len(retrieved_paths)
                )
                retrieved_paths, scores = zip(*reranked)

            self.stats["total_queries"] += 1
            self.stats["global_searches"] += 1

            strategy_info = {
                "strategy": "global",
                "original_query": question,
                "reconstructed_query": question,
                "key_tokens": key_tokens,
                "max_rind_score": analysis.get("max_rind_score", 0.0),
                "mean_rind_score": analysis.get("mean_rind_score", 0.0),
                "rind_threshold": analysis.get(
                    "rind_threshold", self.adaptive_strategy.rind_threshold
                ),
                "important_token_indices": [],
                "boost_factor": boost_factor,
                "weighted_query_enabled": False,
            }

            return retrieved_paths, scores, strategy_info

        # 3. Weighted 전략: spaCy → CLIP 토큰 매핑 (offset 기반)
        if verbose:
            print(f"-> Using WEIGHTED query embedding (RIND strategy: weighted)")
            print(f"   Original Query: {question}")
            print(f"   Important Tokens: {[t for t, _, _ in key_tokens]}")

        # spaCy 문서 재생성
        doc = self.adaptive_strategy.analyzer.nlp(question)

        # CLIP tokenizer로 토큰화 (offset mapping 사용)
        clip_encoding = self.clip_tokenizer(
            question,
            return_offsets_mapping=True,
            add_special_tokens=True,
            return_tensors=None,
        )
        clip_offsets = clip_encoding["offset_mapping"]

        # spaCy 토큰 → CLIP 토큰 인덱스 매핑 (character offset 기반)
        important_token_indices = []

        for token_text, weight, pos, spacy_idx, (spacy_start, spacy_end) in key_tokens:
            # key_tokens에 이미 spaCy 인덱스와 char offset이 포함됨
            # CLIP 토큰과 매칭 (offset 기반)
            for clip_idx, (clip_start, clip_end) in enumerate(clip_offsets):
                # offset이 (0, 0)인 경우는 special token (SOS/EOS/PAD)
                if clip_start == 0 and clip_end == 0:
                    continue

                # overlap 확인: 두 범위가 겹치는지
                if not (clip_end <= spacy_start or clip_start >= spacy_end):
                    # clip_idx는 이미 special token을 포함한 인덱스
                    important_token_indices.append(clip_idx)

        # 중복 제거 및 정렬
        important_token_indices = sorted(list(set(important_token_indices)))

        if verbose:
            print(f"   Token Indices to Boost: {important_token_indices}")

        # 4. 가중치 기반 검색 수행 (dataset_name 고려)
        retrieved_paths, scores = self.search_global_weighted(
            retriever_name=retriever_name,
            text_query=question,
            important_token_indices=important_token_indices,
            boost_factor=boost_factor,
            blend_alpha=blend_alpha,
            k=k,
            dataset_name=dataset_name,
            split_image_paths=split_image_paths,
        )

        # BLIP ITM+ITC re-ranking for weighted search (weighted CLIP + BLIP)
        if use_rerank:
            reranked = re_rank_blip_ultrafast(
                text_query=question,
                image_paths=retrieved_paths,
                alpha=0.7,
                batch_size=64,
                top_k=len(retrieved_paths)
            )
            retrieved_paths, scores = zip(*reranked)

        # 통계 업데이트
        self.stats["total_queries"] += 1
        self.stats["weighted_searches"] += 1

        # 5. Split 필터링 (지정된 경우)
        if split_image_paths is not None:
            filtered_paths = []
            filtered_scores = []
            for path, score in zip(retrieved_paths, scores):
                if path in split_image_paths:
                    filtered_paths.append(path)
                    filtered_scores.append(score)
            retrieved_paths = filtered_paths
            scores = np.array(filtered_scores) if filtered_scores else np.array([])

        # 6. 결과 정보 구성
        strategy_info = {
            "strategy": "weighted",
            "original_query": question,
            "reconstructed_query": question,
            "key_tokens": key_tokens,
            "max_rind_score": analysis.get("max_rind_score", 0.0),
            "mean_rind_score": analysis.get("mean_rind_score", 0.0),
            "rind_threshold": analysis.get(
                "rind_threshold", self.adaptive_strategy.rind_threshold
            ),
            "important_token_indices": important_token_indices,
            "boost_factor": boost_factor,
            "weighted_query_enabled": True,
        }

        return retrieved_paths, scores, strategy_info

    def adaptive_search_batch_gpu(
        self,
        retriever_name: str,
        questions: List[str],
        query_indices: List[int],
        k: int = 10,
        verbose: bool = False,
        dataset_name: str = None,
        use_weighted_query: bool = True,
        use_rerank: bool = False,
        search_mode: str = "clip",
        boost_factor: float = 2.0,
        blend_alpha: float = 0.3,
        batch_size: int = 32,
        split_image_paths: set = None,
        use_blip_itm_rerank: bool = False,
    ) -> List[Tuple[List[str], np.ndarray, Dict]]:
        """
        여러 쿼리를 가중치 기반으로 배치 처리 (최적화)

        Args:
            retriever_name: 사용할 retriever 이름
            questions: 검색 쿼리 리스트
            query_indices: 쿼리 인덱스 리스트
            k: 검색할 결과 개수
            verbose: 상세 출력 여부
            dataset_name: 검색할 데이터셋
            use_weighted_query: 가중치 쿼리 사용 여부
            boost_factor: 중요 토큰 가중치 배율
            batch_size: 배치 크기 (사용 안 함, 호환성 유지)

        Returns:
            List of (retrieved_paths, scores, strategy_info) tuples
        """
        # Weighted 쿼리를 사용하지 않으면 전체 배치로 처리 가능
        if not use_weighted_query:
            results = []

            # ===== BLIP Only Mode =====
            if search_mode == "blip":
                from src.blip import get_blip_fast_retriever
                blip_retriever = get_blip_fast_retriever(data_dir=self.data_path)

                # Split 필터링: BLIP의 전체 이미지 중에서 split에 해당하는 것만 선택
                if split_image_paths is not None:
                    # split_image_paths를 순회 (5k개) - 124k개 순회보다 훨씬 빠름!
                    filtered_paths = [p for p in split_image_paths if p in blip_retriever.path_to_idx]
                    print(f"[DEBUG] Split filtering: {len(split_image_paths)} → {len(filtered_paths)} images")
                    # 모든 쿼리에 동일한 candidate list 사용
                    candidate_paths_list = [filtered_paths] * len(questions)
                else:
                    print(f"[DEBUG] No split filtering - searching all {len(blip_retriever.image_paths)} images")
                    # 전체 이미지에서 검색 (None이면 search_batch가 전체 검색)
                    candidate_paths_list = [None] * len(questions)

                # BLIP 검색
                if use_blip_itm_rerank:
                    # ITM + ITC 방식: Stage 1 (ITC로 256개) → Stage 2 (ITM+ITC로 k개)
                    print(f"[BLIP ITM+ITC] Stage 1: ITC search for 256 candidates")

                    # Stage 1: ITC로 많은 후보 가져오기
                    stage1_k = 256
                    if candidate_paths_list[0] is not None:
                        itc_results = blip_retriever.search_batch(
                            text_queries=questions,
                            candidate_paths_list=candidate_paths_list,
                            k=stage1_k,
                            text_batch_size=32,
                        )
                    else:
                        itc_results = []
                        for question in questions:
                            result = blip_retriever.search(question, k=stage1_k, candidate_paths=None)
                            itc_results.append(result)

                    # Stage 2: ITM+ITC로 최종 k개 선택
                    print(f"[BLIP ITM+ITC] Stage 2: ITM+ITC scoring for top {k}")
                    blip_results = []
                    for i, question in enumerate(questions):
                        if itc_results[i]:
                            paths, scores = zip(*itc_results[i])
                            # ITM + ITC scoring
                            final_results = re_rank_blip_ultrafast(
                                text_query=question,
                                image_paths=list(paths),
                                alpha=0.7,  # ITM weight
                                batch_size=64,
                                top_k=k,
                            )
                            blip_results.append(final_results)
                        else:
                            blip_results.append([])
                else:
                    # ITC only (embedding-based, 빠름)
                    if candidate_paths_list[0] is not None:
                        blip_results = blip_retriever.search_batch(
                            text_queries=questions,
                            candidate_paths_list=candidate_paths_list,
                            k=k,
                            text_batch_size=32,
                        )
                    else:
                        blip_results = []
                        for question in questions:
                            result = blip_retriever.search(question, k=k, candidate_paths=None)
                            blip_results.append(result)

                # 결과 구성
                for i, (question, query_idx) in enumerate(zip(questions, query_indices)):
                    if blip_results[i]:
                        paths, scores = zip(*blip_results[i])
                    else:
                        paths, scores = [], []

                    self.stats["total_queries"] += 1
                    self.stats["global_searches"] += 1

                    strategy_info = {
                        "strategy": "blip_global",
                        "original_query": question,
                        "reconstructed_query": question,
                        "key_tokens": [],
                        "metrics": {"attention_entropy": None, "top3_concentration": None},
                        "weighted_query_enabled": False,
                    }
                    results.append((paths, scores, strategy_info))

                return results

            # ===== CLIP or CLIP+BLIP Mode =====
            # Step 1: CLIP 검색 (배치로 처리!)
            all_clip_paths = []
            all_clip_scores = []

            # 텍스트를 배치로 인코딩 (빠름!)
            retriever = self.retrievers[retriever_name]
            text_embeddings = retriever.encode_text_batch(questions, batch_size=32)
            import faiss
            faiss.normalize_L2(text_embeddings)

            # 각 쿼리에 대해 검색
            all_paths = self.image_paths[retriever_name]["global"]

            # Split 필터링이 있으면 적용
            if split_image_paths is not None:
                candidate_idx = [i for i, p in enumerate(all_paths) if p in split_image_paths]
                if candidate_idx:
                    candidate_embs = self.image_embeddings[retriever_name]["global"][candidate_idx]
                    dimension = candidate_embs.shape[1]
                    tmp_index = faiss.IndexFlatIP(dimension)
                    faiss.normalize_L2(candidate_embs)
                    tmp_index.add(candidate_embs)

                    scores, indices = tmp_index.search(text_embeddings, k)
                    for i in range(len(questions)):
                        retrieved_paths = [all_paths[candidate_idx[idx]] for idx in indices[i]]
                        all_clip_paths.append(retrieved_paths)
                        all_clip_scores.append(scores[i])
                else:
                    # 후보가 없으면 빈 결과
                    for i in range(len(questions)):
                        all_clip_paths.append([])
                        all_clip_scores.append(np.array([]))
            else:
                # 전체 검색
                index = self.faiss_indices[retriever_name]
                scores, indices = index.search(text_embeddings, k)
                for i in range(len(questions)):
                    retrieved_paths = [all_paths[idx] for idx in indices[i]]
                    all_clip_paths.append(retrieved_paths)
                    all_clip_scores.append(scores[i])

            # Step 2: BLIP re-ranking (배치 처리!)
            if use_rerank:
                from src.blip import get_blip_fast_retriever
                retriever = get_blip_fast_retriever(data_dir=self.data_path)

                # 배치로 한 번에 처리!
                blip_results = retriever.search_batch(
                    text_queries=questions,
                    candidate_paths_list=all_clip_paths,
                    k=k,
                    text_batch_size=32,
                )

                # 결과 재구성
                for i, (question, query_idx) in enumerate(zip(questions, query_indices)):
                    reranked = blip_results[i]
                    if reranked:
                        paths, scores = zip(*reranked)
                    else:
                        paths, scores = all_clip_paths[i], all_clip_scores[i]

                    self.stats["total_queries"] += 1
                    self.stats["global_searches"] += 1

                    strategy_info = {
                        "strategy": "global",
                        "original_query": question,
                        "reconstructed_query": question,
                        "key_tokens": [],
                        "metrics": {"attention_entropy": None, "top3_concentration": None},
                        "weighted_query_enabled": False,
                    }
                    results.append((paths, scores, strategy_info))
            else:
                # BLIP 없이 CLIP 결과만 사용
                for i, (question, query_idx) in enumerate(zip(questions, query_indices)):
                    paths = all_clip_paths[i]
                    scores = all_clip_scores[i]

                    self.stats["total_queries"] += 1
                    self.stats["global_searches"] += 1

                    strategy_info = {
                        "strategy": "global",
                        "original_query": question,
                        "reconstructed_query": question,
                        "key_tokens": [],
                        "metrics": {"attention_entropy": None, "top3_concentration": None},
                        "weighted_query_enabled": False,
                    }
                    results.append((paths, scores, strategy_info))

            return results

        # Weighted 쿼리 사용 시: 전략 분석 후 그룹화하여 처리
        # 1. 모든 쿼리 배치 분석 (최적화)
        analyses = self.adaptive_strategy.process_queries_batch(
            questions, verbose=False
        )

        # 2. Global vs Weighted 그룹화
        global_queries = []
        weighted_queries = []

        for i, (question, query_idx, analysis) in enumerate(
            zip(questions, query_indices, analyses)
        ):
            if analysis["strategy"] == "global" or len(analysis["key_tokens"]) == 0:
                global_queries.append((i, question, query_idx, analysis))
            else:
                weighted_queries.append((i, question, query_idx, analysis))

        # 3. 결과 저장 (원래 순서 유지)
        results = [None] * len(questions)

        # 4. Global 쿼리 배치 처리 (더 빠름)
        if global_queries:
            for orig_idx, question, query_idx, analysis in global_queries:
                # dataset/split 기준으로 사전 후보 제한
                if dataset_name:
                    paths, scores = self.search_by_dataset(
                        retriever_name=retriever_name,
                        text_query=question,
                        dataset_name=dataset_name,
                        k=k,
                        split_image_paths=split_image_paths,
                    )
                else:
                    paths, scores = self.search_global(
                        retriever_name=retriever_name,
                        text_query=question,
                        k=k,
                        split_image_paths=split_image_paths,
                    )

                # BLIP re-ranking for global search too! (base CLIP + BLIP)
                if use_rerank:
                    reranked = re_rank_blip_ultrafast(
                        text_query=question,
                        image_paths=paths,
                        alpha=0.7,
                        batch_size=64,
                        top_k=len(paths)
                    )
                    paths, scores = zip(*reranked)

                self.stats["total_queries"] += 1
                self.stats["global_searches"] += 1

                strategy_info = {
                    "strategy": "global",
                    "original_query": question,
                    "reconstructed_query": question,
                    "key_tokens": analysis["key_tokens"],
                    "max_rind_score": analysis.get("max_rind_score", 0.0),
                    "mean_rind_score": analysis.get("mean_rind_score", 0.0),
                    "rind_threshold": analysis.get(
                        "rind_threshold", self.adaptive_strategy.rind_threshold
                    ),
                    "important_token_indices": [],
                    "boost_factor": boost_factor,
                    "weighted_query_enabled": False,
                }

                # (사후 Split 필터링은 불필요; 사전 후보 제한으로 해결)

                results[orig_idx] = (paths, scores, strategy_info)

        # 5. Weighted 쿼리 배치 처리 (최적화!)
        if weighted_queries:
            # Step 1: 모든 weighted 쿼리에 대해 CLIP 검색 먼저 수행
            weighted_clip_results = []
            weighted_metadata = []

            for orig_idx, question, query_idx, analysis in weighted_queries:
                # spaCy 문서
                doc = self.adaptive_strategy.analyzer.nlp(question)

                # CLIP 토큰화 (offset mapping 사용)
                clip_encoding = self.clip_tokenizer(
                    question,
                    return_offsets_mapping=True,
                    add_special_tokens=True,
                    return_tensors=None,
                )
                clip_offsets = clip_encoding["offset_mapping"]

                # 토큰 매핑 (offset 기반)
                important_token_indices = []
                key_tokens = analysis["key_tokens"]

                for (
                    token_text,
                    weight,
                    pos,
                    spacy_idx,
                    (spacy_start, spacy_end),
                ) in key_tokens:
                    # key_tokens에 이미 spaCy 인덱스와 char offset이 포함됨
                    # CLIP 토큰과 매칭 (offset 기반)
                    for clip_idx, (clip_start, clip_end) in enumerate(clip_offsets):
                        if clip_start == 0 and clip_end == 0:
                            continue

                        if not (clip_end <= spacy_start or clip_start >= spacy_end):
                            important_token_indices.append(clip_idx)

                important_token_indices = sorted(list(set(important_token_indices)))

                # CLIP weighted 검색 (dataset_name/split 고려)
                paths, scores = self.search_global_weighted(
                    retriever_name=retriever_name,
                    text_query=question,
                    important_token_indices=important_token_indices,
                    boost_factor=boost_factor,
                    blend_alpha=blend_alpha,
                    k=k,
                    dataset_name=dataset_name,
                    split_image_paths=split_image_paths,
                )

                weighted_clip_results.append(paths)
                weighted_metadata.append({
                    "orig_idx": orig_idx,
                    "question": question,
                    "query_idx": query_idx,
                    "analysis": analysis,
                    "key_tokens": key_tokens,
                    "important_token_indices": important_token_indices,
                    "scores": scores,
                })

            # Step 2: BLIP 배치 재랭킹 (한 번에!)
            if use_rerank and weighted_clip_results:
                batch_queries = [meta["question"] for meta in weighted_metadata]
                batch_reranked = re_rank_blip_ultrafast_batch(
                    text_queries=batch_queries,
                    candidate_paths_list=weighted_clip_results,
                    alpha=0.7,
                    batch_size=64,
                )

                # Step 3: 결과 구성
                for i, meta in enumerate(weighted_metadata):
                    if batch_reranked[i]:
                        paths, scores = zip(*batch_reranked[i])
                    else:
                        paths, scores = weighted_clip_results[i], meta["scores"]

                    self.stats["total_queries"] += 1
                    self.stats["weighted_searches"] += 1

                    strategy_info = {
                        "strategy": "weighted",
                        "original_query": meta["question"],
                        "reconstructed_query": meta["question"],
                        "key_tokens": meta["key_tokens"],
                        "max_rind_score": meta["analysis"].get("max_rind_score", 0.0),
                        "mean_rind_score": meta["analysis"].get("mean_rind_score", 0.0),
                        "rind_threshold": meta["analysis"].get(
                            "rind_threshold", self.adaptive_strategy.rind_threshold
                        ),
                        "important_token_indices": meta["important_token_indices"],
                        "boost_factor": boost_factor,
                        "weighted_query_enabled": True,
                    }

                    results[meta["orig_idx"]] = (paths, scores, strategy_info)
            else:
                # BLIP 재랭킹 없이 CLIP 결과만 사용
                for i, meta in enumerate(weighted_metadata):
                    paths = weighted_clip_results[i]
                    scores = meta["scores"]

                    self.stats["total_queries"] += 1
                    self.stats["weighted_searches"] += 1

                    strategy_info = {
                        "strategy": "weighted",
                        "original_query": meta["question"],
                        "reconstructed_query": meta["question"],
                        "key_tokens": meta["key_tokens"],
                        "max_rind_score": meta["analysis"].get("max_rind_score", 0.0),
                        "mean_rind_score": meta["analysis"].get("mean_rind_score", 0.0),
                        "rind_threshold": meta["analysis"].get(
                            "rind_threshold", self.adaptive_strategy.rind_threshold
                        ),
                        "important_token_indices": meta["important_token_indices"],
                        "boost_factor": boost_factor,
                        "weighted_query_enabled": True,
                    }

                    results[meta["orig_idx"]] = (paths, scores, strategy_info)

        return results

    def _search_with_embedding_global(
        self, retriever_name: str, query_embedding: np.ndarray, k: int
    ) -> Tuple[List[str], np.ndarray]:
        """사전 계산된 임베딩으로 전역 검색"""
        import faiss

        # 이미 배치로 인코딩된 경우 reshape
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        faiss.normalize_L2(query_embedding)

        index = self.faiss_indices[retriever_name]
        scores, indices = index.search(query_embedding, k)

        all_paths = self.image_paths[retriever_name]["global"]
        retrieved_paths = [all_paths[idx] for idx in indices[0]]

        return retrieved_paths, scores[0]

    def _search_batch_with_embeddings_global(
        self, retriever_name: str, query_embeddings: np.ndarray, k: int
    ) -> Tuple[List[List[str]], List[np.ndarray]]:
        """배치 임베딩으로 전역 검색"""
        import faiss

        # 정규화
        query_embeddings = query_embeddings.astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # FAISS 배치 검색 (한번에!)
        index = self.faiss_indices[retriever_name]
        all_scores, all_indices = index.search(query_embeddings, k)

        # 결과 변환
        all_paths = self.image_paths[retriever_name]["global"]
        batch_retrieved_paths = []
        batch_scores = []

        for indices, scores in zip(all_indices, all_scores):
            retrieved_paths = [all_paths[idx] for idx in indices]
            batch_retrieved_paths.append(retrieved_paths)
            batch_scores.append(scores)

        return batch_retrieved_paths, batch_scores

    def _search_with_embedding(
        self,
        retriever_name: str,
        query_embedding: np.ndarray,
        k: int,
        dataset_name: str,
    ) -> Tuple[List[str], np.ndarray]:
        """사전 계산된 임베딩으로 데이터셋 내 검색"""
        import faiss

        # 이미 배치로 인코딩된 경우 reshape
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)

        faiss.normalize_L2(query_embedding)

        # 전체 경로 및 임베딩 가져오기
        all_paths = self.image_paths[retriever_name]["global"]
        all_embeddings = self.image_embeddings[retriever_name]["global"]

        # 데이터셋 필터링
        dataset_indices = [
            i
            for i, path in enumerate(all_paths)
            if dataset_name.lower() in path.lower()
        ]

        if not dataset_indices:
            return [], np.array([])

        # 필터링된 임베딩으로 임시 인덱스 생성
        filtered_embeddings = all_embeddings[dataset_indices].astype(np.float32)
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)

        # 검색
        scores, indices = temp_index.search(
            query_embedding, min(k, len(dataset_indices))
        )
        retrieved_paths = [all_paths[dataset_indices[idx]] for idx in indices[0]]

        return retrieved_paths, scores[0]

    def _search_batch_with_embeddings(
        self,
        retriever_name: str,
        query_embeddings: np.ndarray,
        k: int,
        dataset_name: str,
    ) -> Tuple[List[List[str]], List[np.ndarray]]:
        """배치 임베딩으로 데이터셋 내 검색"""
        import faiss

        # 정규화
        query_embeddings = query_embeddings.astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # 전체 경로 및 임베딩 가져오기
        all_paths = self.image_paths[retriever_name]["global"]
        all_embeddings = self.image_embeddings[retriever_name]["global"]

        # 데이터셋 필터링
        dataset_indices = [
            i
            for i, path in enumerate(all_paths)
            if dataset_name.lower() in path.lower()
        ]

        if not dataset_indices:
            return [[] for _ in range(len(query_embeddings))], [
                np.array([]) for _ in range(len(query_embeddings))
            ]

        # 필터링된 임베딩으로 임시 인덱스 생성 (한번만!)
        filtered_embeddings = all_embeddings[dataset_indices].astype(np.float32)
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)

        # 배치 검색 (한번에!)
        all_scores, all_indices = temp_index.search(
            query_embeddings, min(k, len(dataset_indices))
        )

        # 결과 변환
        batch_retrieved_paths = []
        batch_scores = []

        for indices, scores in zip(all_indices, all_scores):
            retrieved_paths = [all_paths[dataset_indices[idx]] for idx in indices]
            batch_retrieved_paths.append(retrieved_paths)
            batch_scores.append(scores)

        return batch_retrieved_paths, batch_scores

    def batch_adaptive_search(
        self,
        retriever_name: str,
        k: int = 10,
        verbose: bool = False,
        save_results: bool = True,
        output_path: str = "adaptive_retrieval_results.json",
        use_weighted_query: bool = True,
        boost_factor: float = 2.0,
    ) -> List[Dict]:
        """
        모든 쿼리에 대해 adaptive search 수행 (가중치 기반)

        Returns:
            List of result dictionaries
        """
        import json
        from tqdm import tqdm

        results = []

        print(f"\n{'='*60}")
        print(f"Starting Weighted Adaptive Batch Retrieval")
        print(f"Retriever: {retriever_name}, k={k}")
        print(f"Boost Factor: {boost_factor}")
        print(f"{'='*60}\n")

        for query_idx, query_data in enumerate(
            tqdm(self.queries, desc="Adaptive Search")
        ):
            question = query_data["question"]

            # Adaptive search (가중치 기반)
            retrieved_paths, scores, strategy_info = self.adaptive_search(
                retriever_name=retriever_name,
                question=question,
                query_idx=query_idx,
                k=k,
                verbose=verbose,
                use_weighted_query=use_weighted_query,
                boost_factor=boost_factor,
            )

            # 결과 저장
            result = {
                "query_idx": query_idx,
                "question": question,
                "strategy": strategy_info["strategy"],
                "reconstructed_query": strategy_info["reconstructed_query"],
                "key_tokens": [
                    (t, float(w), p) for t, w, p in strategy_info["key_tokens"]
                ],
                "metrics": strategy_info["metrics"],
                "retrieved_images": [
                    {"path": path, "score": float(score)}
                    for path, score in zip(retrieved_paths, scores)
                ],
                "num_results": len(retrieved_paths),
            }
            results.append(result)

        # 통계 출력
        print(f"\n{'='*60}")
        print(f"Adaptive Retrieval Statistics:")
        print(f"  Total queries: {self.stats['total_queries']}")
        print(
            f"  Global searches: {self.stats['global_searches']} "
            f"({100*self.stats['global_searches']/max(1,self.stats['total_queries']):.1f}%)"
        )
        print(
            f"  Weighted searches: {self.stats['weighted_searches']} "
            f"({100*self.stats['weighted_searches']/max(1,self.stats['total_queries']):.1f}%)"
        )
        print(f"{'='*60}\n")

        # 결과 저장
        if save_results:
            with open(output_path, "w") as f:
                json.dump({"stats": self.stats, "results": results}, f, indent=2)
            print(f"Results saved to: {output_path}")

        return results

    def print_stats(self):
        """통계 출력"""
        total = max(1, self.stats["total_queries"])
        print(f"\n{'='*60}")
        print(f"Weighted Adaptive Retrieval Statistics:")
        print(f"  Total queries: {self.stats['total_queries']}")
        print(
            f"  Global: {self.stats['global_searches']} ({100*self.stats['global_searches']/total:.1f}%)"
        )
        print(
            f"  Weighted: {self.stats['weighted_searches']} "
            f"({100*self.stats['weighted_searches']/total:.1f}%)"
        )
        print(f"{'='*60}\n")


def demo_adaptive_retrieval():
    """Adaptive Retrieval 데모 (가중치 기반)"""
    print("\n" + "=" * 80)
    print("Weighted Adaptive Retrieval System Demo")
    print("=" * 80 + "\n")

    # 시스템 초기화
    system = AdaptiveRetrievalSystem(
        data_path="data",
        top_k_tokens=5,
        min_token_weight=0.05,
    )

    # 데이터 로드
    queries = system.load_data()
    print(f"Loaded {len(queries)} queries")

    # Retriever 초기화
    system.initialize_retrievers()
    print("CLIP retriever initialized")

    # 임베딩 및 인덱스 로드
    system.load_embeddings_and_paths("CLIP")
    system.load_faiss_index("CLIP", "data")
    print("Embeddings and FAISS index loaded")

    # 몇 개 쿼리로 테스트
    print(f"\n{'='*80}")
    print("Testing Weighted Adaptive Search on Sample Queries")
    print(f"{'='*80}\n")

    sample_indices = [0, 1, 2, 5, 10]

    for idx in sample_indices:
        if idx >= len(queries):
            continue

        query_data = queries[idx]
        question = query_data["question"]

        print(f"\n{'-'*80}")
        print(f"Query #{idx}")
        print(f"{'-'*80}")

        # Adaptive search (가중치 기반)
        paths, scores, info = system.adaptive_search(
            retriever_name="CLIP",
            question=question,
            query_idx=idx,
            k=5,
            verbose=True,
            boost_factor=2.0,
        )

        print(f"\nTop 5 Results:")
        for i, (path, score) in enumerate(zip(paths, scores)):
            filename = path.split("/")[-1]
            print(f"  {i+1}. score={score:.4f} | {filename}")

    # 통계 출력
    system.print_stats()


if __name__ == "__main__":
    demo_adaptive_retrieval()
