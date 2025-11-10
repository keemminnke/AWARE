"""
Adaptive Retrieval System: CLIP Attention-based Dynamic Global/Regional Search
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
    System that dynamically decides between global vs regional search based on attention
    """

    def __init__(
        self,
        data_path: str = "data",
        # ACE paper-style single parameter
        ace_threshold: float = 0.0387,  # θ: ACE threshold (~30% weighted)
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        # GPU control parameters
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

        # Initialize ACE-based Adaptive Retrieval strategy (paper-style)
        print("Initializing ACE-based Adaptive Retrieval Strategy (paper-style)...")
        self.adaptive_strategy = create_adaptive_retrieval_strategy(
            clip_model_name="openai/clip-vit-large-patch14-336",
            device=device,
            ace_threshold=ace_threshold,
        )
        print(f"ACE Strategy initialized! (θ={ace_threshold:.6f}, SACE=Hi×amax×si)")

        # Initialize CLIP Tokenizer (once, supports offset mapping)
        print("Loading CLIP tokenizer for token mapping...")
        from transformers import CLIPTokenizerFast

        self.clip_tokenizer = CLIPTokenizerFast.from_pretrained(
            "openai/clip-vit-large-patch14-336"
        )
        print("CLIP tokenizer loaded!")

        # Track statistics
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
        Weight-based Adaptive search (preserves original query + token weights)

        Args:
            retriever_name: Name of retriever to use (e.g., "CLIP")
            question: Search query (keep original text as-is!)
            query_idx: Query index
            k: Number of results to retrieve
            verbose: Whether to output detailed information
            dataset_name: Dataset to search
            use_weighted_query: If True, apply weights to important tokens; if False, standard search
            boost_factor: Weight multiplier to apply to important tokens

        Returns:
            (retrieved_paths, scores, strategy_info)
            - retrieved_paths: List of retrieved image paths
            - scores: Similarity scores
            - strategy_info: Strategy decision information
        """
        # No weights applied - standard search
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

            # Update statistics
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

        # 1. Query analysis - ACE-based strategy decision
        analysis = self.adaptive_strategy.process_query(question, verbose=verbose)

        # 2. Branch based on ACE strategy
        ace_strategy = analysis["strategy"]  # "weighted" or "global"
        key_tokens = analysis["key_tokens"]  # [(token, weight, pos), ...]

        # If ACE selects global or no important tokens, use original encode_text()
        if ace_strategy == "global" or len(key_tokens) == 0:
            if verbose:
                print(
                    f"-> Using GLOBAL search (ACE strategy: {ace_strategy}, key_tokens: {len(key_tokens)})"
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
                "max_ace_score": analysis.get("max_ace_score", 0.0),
                "mean_ace_score": analysis.get("mean_ace_score", 0.0),
                "ace_threshold": analysis.get(
                    "ace_threshold", self.adaptive_strategy.ace_threshold
                ),
                "important_token_indices": [],
                "boost_factor": boost_factor,
                "weighted_query_enabled": False,
            }

            return retrieved_paths, scores, strategy_info

        # 3. Weighted strategy: spaCy → CLIP token mapping (offset-based)
        if verbose:
            print(f"-> Using WEIGHTED query embedding (ACE strategy: weighted)")
            print(f"   Original Query: {question}")
            print(f"   Important Tokens: {[t for t, _, _ in key_tokens]}")

        # Regenerate spaCy document
        doc = self.adaptive_strategy.analyzer.nlp(question)

        # Tokenize with CLIP tokenizer (using offset mapping)
        clip_encoding = self.clip_tokenizer(
            question,
            return_offsets_mapping=True,
            add_special_tokens=True,
            return_tensors=None,
        )
        clip_offsets = clip_encoding["offset_mapping"]

        # Map spaCy tokens → CLIP token indices (based on character offsets)
        important_token_indices = []

        for token_text, weight, pos, spacy_idx, (spacy_start, spacy_end) in key_tokens:
            # key_tokens already includes spaCy index and char offset
            # Match with CLIP tokens (offset-based)
            for clip_idx, (clip_start, clip_end) in enumerate(clip_offsets):
                # If offset is (0, 0), it's a special token (SOS/EOS/PAD)
                if clip_start == 0 and clip_end == 0:
                    continue

                # Check overlap: do the two ranges overlap?
                if not (clip_end <= spacy_start or clip_start >= spacy_end):
                    # clip_idx already includes special tokens
                    important_token_indices.append(clip_idx)

        # Remove duplicates and sort
        important_token_indices = sorted(list(set(important_token_indices)))

        if verbose:
            print(f"   Token Indices to Boost: {important_token_indices}")

        # 4. Perform weight-based search (considering dataset_name)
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

        # Update statistics
        self.stats["total_queries"] += 1
        self.stats["weighted_searches"] += 1

        # 5. Split filtering (if specified)
        if split_image_paths is not None:
            filtered_paths = []
            filtered_scores = []
            for path, score in zip(retrieved_paths, scores):
                if path in split_image_paths:
                    filtered_paths.append(path)
                    filtered_scores.append(score)
            retrieved_paths = filtered_paths
            scores = np.array(filtered_scores) if filtered_scores else np.array([])

        # 6. Construct result information
        strategy_info = {
            "strategy": "weighted",
            "original_query": question,
            "reconstructed_query": question,
            "key_tokens": key_tokens,
            "max_ace_score": analysis.get("max_ace_score", 0.0),
            "mean_ace_score": analysis.get("mean_ace_score", 0.0),
            "ace_threshold": analysis.get(
                "ace_threshold", self.adaptive_strategy.ace_threshold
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
        Process multiple queries in batch with weight-based approach (optimized)

        Args:
            retriever_name: Name of retriever to use
            questions: List of search queries
            query_indices: List of query indices
            k: Number of results to retrieve
            verbose: Whether to output detailed information
            dataset_name: Dataset to search
            use_weighted_query: Whether to use weighted queries
            boost_factor: Weight multiplier for important tokens
            batch_size: Batch size (not used, kept for compatibility)

        Returns:
            List of (retrieved_paths, scores, strategy_info) tuples
        """
        # If not using weighted queries, can process entire batch
        if not use_weighted_query:
            results = []

            # ===== BLIP Only Mode =====
            if search_mode == "blip":
                from src.blip import get_blip_fast_retriever
                blip_retriever = get_blip_fast_retriever(data_dir=self.data_path)

                # Split filtering: select only those in split from BLIP's all images
                if split_image_paths is not None:
                    # Iterate through split_image_paths (5k) - much faster than iterating 124k!
                    filtered_paths = [p for p in split_image_paths if p in blip_retriever.path_to_idx]
                    print(f"[DEBUG] Split filtering: {len(split_image_paths)} → {len(filtered_paths)} images")
                    # Use same candidate list for all queries
                    candidate_paths_list = [filtered_paths] * len(questions)
                else:
                    print(f"[DEBUG] No split filtering - searching all {len(blip_retriever.image_paths)} images")
                    # Search all images (if None, search_batch searches all)
                    candidate_paths_list = [None] * len(questions)

                # BLIP search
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

                # Construct results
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
            # Step 1: CLIP search (process in batch!)
            all_clip_paths = []
            all_clip_scores = []

            # Encode text in batch (fast!)
            retriever = self.retrievers[retriever_name]
            text_embeddings = retriever.encode_text_batch(questions, batch_size=32)
            import faiss
            faiss.normalize_L2(text_embeddings)

            # Search for each query
            all_paths = self.image_paths[retriever_name]["global"]

            # Apply split filtering if present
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
                    # If no candidates, return empty results
                    for i in range(len(questions)):
                        all_clip_paths.append([])
                        all_clip_scores.append(np.array([]))
            else:
                # Global search
                index = self.faiss_indices[retriever_name]
                scores, indices = index.search(text_embeddings, k)
                for i in range(len(questions)):
                    retrieved_paths = [all_paths[idx] for idx in indices[i]]
                    all_clip_paths.append(retrieved_paths)
                    all_clip_scores.append(scores[i])

            # Step 2: BLIP re-ranking (batch processing!)
            if use_rerank:
                from src.blip import get_blip_fast_retriever
                retriever = get_blip_fast_retriever(data_dir=self.data_path)

                # Process all at once in batch!
                blip_results = retriever.search_batch(
                    text_queries=questions,
                    candidate_paths_list=all_clip_paths,
                    k=k,
                    text_batch_size=32,
                )

                # Reconstruct results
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
                # Use only CLIP results without BLIP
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

        # When using weighted queries: analyze strategy then group and process
        # 1. Batch analyze all queries (optimized)
        analyses = self.adaptive_strategy.process_queries_batch(
            questions, verbose=False
        )

        # 2. Group into Global vs Weighted
        global_queries = []
        weighted_queries = []

        for i, (question, query_idx, analysis) in enumerate(
            zip(questions, query_indices, analyses)
        ):
            if analysis["strategy"] == "global" or len(analysis["key_tokens"]) == 0:
                global_queries.append((i, question, query_idx, analysis))
            else:
                weighted_queries.append((i, question, query_idx, analysis))

        # 3. Store results (maintain original order)
        results = [None] * len(questions)

        # 4. Batch process Global queries (faster)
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
                    "max_ace_score": analysis.get("max_ace_score", 0.0),
                    "mean_ace_score": analysis.get("mean_ace_score", 0.0),
                    "ace_threshold": analysis.get(
                        "ace_threshold", self.adaptive_strategy.ace_threshold
                    ),
                    "important_token_indices": [],
                    "boost_factor": boost_factor,
                    "weighted_query_enabled": False,
                }

                # (Post-split filtering unnecessary; resolved by pre-candidate filtering)

                results[orig_idx] = (paths, scores, strategy_info)

        # 5. Batch process Weighted queries (optimized!)
        if weighted_queries:
            # Step 1: First perform CLIP search for all weighted queries
            weighted_clip_results = []
            weighted_metadata = []

            for orig_idx, question, query_idx, analysis in weighted_queries:
                # spaCy document
                doc = self.adaptive_strategy.analyzer.nlp(question)

                # CLIP tokenization (using offset mapping)
                clip_encoding = self.clip_tokenizer(
                    question,
                    return_offsets_mapping=True,
                    add_special_tokens=True,
                    return_tensors=None,
                )
                clip_offsets = clip_encoding["offset_mapping"]

                # Token mapping (offset-based)
                important_token_indices = []
                key_tokens = analysis["key_tokens"]

                for (
                    token_text,
                    weight,
                    pos,
                    spacy_idx,
                    (spacy_start, spacy_end),
                ) in key_tokens:
                    # key_tokens already includes spaCy index and char offset
                    # Match with CLIP tokens (offset-based)
                    for clip_idx, (clip_start, clip_end) in enumerate(clip_offsets):
                        if clip_start == 0 and clip_end == 0:
                            continue

                        if not (clip_end <= spacy_start or clip_start >= spacy_end):
                            important_token_indices.append(clip_idx)

                important_token_indices = sorted(list(set(important_token_indices)))

                # CLIP weighted search (considering dataset_name/split)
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

            # Step 2: BLIP batch re-ranking (all at once!)
            if use_rerank and weighted_clip_results:
                batch_queries = [meta["question"] for meta in weighted_metadata]
                batch_reranked = re_rank_blip_ultrafast_batch(
                    text_queries=batch_queries,
                    candidate_paths_list=weighted_clip_results,
                    alpha=0.7,
                    batch_size=64,
                )

                # Step 3: Construct results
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
                        "max_ace_score": meta["analysis"].get("max_ace_score", 0.0),
                        "mean_ace_score": meta["analysis"].get("mean_ace_score", 0.0),
                        "ace_threshold": meta["analysis"].get(
                            "ace_threshold", self.adaptive_strategy.ace_threshold
                        ),
                        "important_token_indices": meta["important_token_indices"],
                        "boost_factor": boost_factor,
                        "weighted_query_enabled": True,
                    }

                    results[meta["orig_idx"]] = (paths, scores, strategy_info)
            else:
                # Use only CLIP results without BLIP re-ranking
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
                        "max_ace_score": meta["analysis"].get("max_ace_score", 0.0),
                        "mean_ace_score": meta["analysis"].get("mean_ace_score", 0.0),
                        "ace_threshold": meta["analysis"].get(
                            "ace_threshold", self.adaptive_strategy.ace_threshold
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
        """Global search with precomputed embeddings"""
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
        """Global search with batch embeddings"""
        import faiss

        # Normalize
        query_embeddings = query_embeddings.astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # FAISS batch search (all at once!)
        index = self.faiss_indices[retriever_name]
        all_scores, all_indices = index.search(query_embeddings, k)

        # Convert results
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
        """Within-dataset search with precomputed embeddings"""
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

        # Create temporary index with filtered embeddings
        filtered_embeddings = all_embeddings[dataset_indices].astype(np.float32)
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)

        # Search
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
        """Within-dataset search with batch embeddings"""
        import faiss

        # Normalize
        query_embeddings = query_embeddings.astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # Get all paths and embeddings
        all_paths = self.image_paths[retriever_name]["global"]
        all_embeddings = self.image_embeddings[retriever_name]["global"]

        # Dataset filtering
        dataset_indices = [
            i
            for i, path in enumerate(all_paths)
            if dataset_name.lower() in path.lower()
        ]

        if not dataset_indices:
            return [[] for _ in range(len(query_embeddings))], [
                np.array([]) for _ in range(len(query_embeddings))
            ]

        # Create temporary index with filtered embeddings (only once!)
        filtered_embeddings = all_embeddings[dataset_indices].astype(np.float32)
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)

        # Batch search (all at once!)
        all_scores, all_indices = temp_index.search(
            query_embeddings, min(k, len(dataset_indices))
        )

        # Convert results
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
        Perform adaptive search for all queries (weight-based)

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

            # Adaptive search (weight-based)
            retrieved_paths, scores, strategy_info = self.adaptive_search(
                retriever_name=retriever_name,
                question=question,
                query_idx=query_idx,
                k=k,
                verbose=verbose,
                use_weighted_query=use_weighted_query,
                boost_factor=boost_factor,
            )

            # Save results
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

        # Print statistics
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

        # Save results
        if save_results:
            with open(output_path, "w") as f:
                json.dump({"stats": self.stats, "results": results}, f, indent=2)
            print(f"Results saved to: {output_path}")

        return results

    def print_stats(self):
        """Print statistics"""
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
