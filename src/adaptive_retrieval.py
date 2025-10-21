"""
Adaptive Retrieval System: CLIP Attention 기반 동적 전역/영역 검색
"""

import torch
import numpy as np
from typing import List, Tuple, Dict
from src.retrieval import RetrievalSystem
from src.adaptive_retrieval_strategy import create_adaptive_retrieval_strategy, AdaptiveRetrievalStrategy


class AdaptiveRetrievalSystem(RetrievalSystem):
    """
    Attention 기반으로 동적으로 전역 vs 영역 검색을 결정하는 시스템
    """
    
    def __init__(
        self,
        data_path: str = "data",
        # Adaptive Retrieval 파라미터
        entropy_threshold: float = 2.0,
        concentration_threshold: float = 0.5,
        top_k_tokens: int = 3,
        min_token_weight: float = 0.05,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        # GPU 제어 파라미터
        gpu_memory_fraction: float = 1.0,
        use_fp16: bool = False
    ):
        super().__init__(data_path, device, gpu_memory_fraction=gpu_memory_fraction, use_fp16=use_fp16)
        self.gpu_memory_fraction = gpu_memory_fraction
        self.use_fp16 = use_fp16
        
        # Adaptive Retrieval 전략 초기화
        print("Initializing Adaptive Retrieval Strategy...")
        self.adaptive_strategy = create_adaptive_retrieval_strategy(
            clip_model_name="openai/clip-vit-large-patch14",
            device=device,
            entropy_threshold=entropy_threshold,
            concentration_threshold=concentration_threshold,
            top_k_tokens=top_k_tokens,
            min_token_weight=min_token_weight,
        )
        print("Adaptive Retrieval Strategy initialized!")
        
        # 통계 추적
        self.stats = {
            'global_searches': 0,
            'focused_searches': 0,
            'total_queries': 0
        }
    
    def load_data(self) -> List[Dict]:
        """Load and convert image-caption dataset to query format"""
        print("Loading image-caption dataset...")
        queries = super().load_data()
        
        # Convert captions to questions for adaptive retrieval
        for query in queries:
            if 'question' not in query and 'captions' in query:
                # Use the first caption as the question
                query['question'] = query['captions'][0] if query['captions'] else ""
        
        print(f"Loaded {len(queries)} queries with questions")
        return queries
    
    def adaptive_search(
        self,
        retriever_name: str,
        question: str,
        query_idx: int,
        k: int = 10,
        verbose: bool = False,
        dataset_name: str = None,
        use_adaptive_strategy: bool = True
    ) -> Tuple[List[str], np.ndarray, Dict]:
        """
        Attention 기반 동적 검색 또는 일반 검색
        
        Args:
            retriever_name: 사용할 retriever 이름 (e.g., "CLIP")
            question: 검색 쿼리
            query_idx: 쿼리 인덱스 (species-specific 검색용)
            k: 검색할 결과 개수
            verbose: 상세 출력 여부
            dataset_name: 검색할 데이터셋 (None이면 전체, 'mscoco' 또는 'flickr')
            use_adaptive_strategy: True면 임계값 기반 adaptive, False면 일반 global search만
            
        Returns:
            (retrieved_paths, scores, strategy_info)
            - retrieved_paths: 검색된 이미지 경로들
            - scores: 유사도 점수들
            - strategy_info: 전략 결정 정보
        """
        # use_adaptive_strategy가 False면 무조건 global search만
        if not use_adaptive_strategy:
            if verbose:
                print(f"→ Using standard global search (adaptive strategy disabled)")
            
            # 일반 global search 수행
            if dataset_name:
                retrieved_paths, scores = self.search_by_dataset(
                    retriever_name,
                    question,
                    dataset_name,
                    k=k
                )
            else:
                retrieved_paths, scores = self.search_global(
                    retriever_name,
                    question,
                    k=k
                )
            
            # 통계 업데이트
            self.stats['total_queries'] += 1
            self.stats['global_searches'] += 1
            
            # 전략 정보 (일반 검색)
            strategy_info = {
                'strategy': 'global',
                'reconstructed_query': question,
                'metrics': {
                    'attention_entropy': None,
                    'top3_concentration': None,
                },
                'important_tokens': [],
                'adaptive_enabled': False
            }
            
            return retrieved_paths, scores, strategy_info
        
        # 1. 쿼리 분석 및 전략 결정 (adaptive strategy 사용)
        analysis = self.adaptive_strategy.process_query(question, verbose=verbose)
        
        strategy = analysis['strategy']
        query_to_use = analysis['reconstructed_query']
        
        # 통계 업데이트
        self.stats['total_queries'] += 1
        if strategy == "global":
            self.stats['global_searches'] += 1
        else:
            self.stats['focused_searches'] += 1
        
        # 2. 전략에 따라 검색 수행
        if strategy == "global":
            # 전역 검색
            if verbose:
                print(f"→ Performing GLOBAL search with original query")
            
            # 데이터셋이 지정된 경우 해당 데이터셋 내에서만 검색
            if dataset_name:
                retrieved_paths, scores = self.search_by_dataset(
                    retriever_name,
                    question,  # 원본 쿼리 사용
                    dataset_name,
                    k=k
                )
            else:
                retrieved_paths, scores = self.search_global(
                    retriever_name,
                    question,  # 원본 쿼리 사용
                    k=k
                )
        else:
            # 집중 검색 (재구성된 쿼리 사용)
            if verbose:
                print(f"→ Performing FOCUSED search")
                print(f"   Original: {question}")
                print(f"   Reconstructed: {query_to_use}")
            
            # 데이터셋이 지정된 경우 해당 데이터셋 내에서만 검색
            if dataset_name:
                retrieved_paths, scores = self.search_by_dataset(
                    retriever_name,
                    query_to_use,  # 재구성된 쿼리 사용
                    dataset_name,
                    k=k
                )
            else:
                retrieved_paths, scores = self.search_focused(
                    retriever_name,
                    query_to_use,  # 재구성된 쿼리 사용
                    query_idx,
                    k=k
                )
        
        # 3. 결과 정보 구성
        strategy_info = {
            'strategy': strategy,
            'original_query': question,
            'reconstructed_query': query_to_use,
            'key_tokens': analysis['key_tokens'],
            'metrics': analysis['metrics'],
            'adaptive_enabled': True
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
        use_adaptive_strategy: bool = True,
        batch_size: int = 32
    ) -> List[Tuple[List[str], np.ndarray, Dict]]:
        """
        여러 쿼리를 배치로 처리하여 GPU 효율성 향상 (진짜 배치 처리!)
        
        Args:
            retriever_name: 사용할 retriever 이름
            questions: 검색 쿼리 리스트
            query_indices: 쿼리 인덱스 리스트
            k: 검색할 결과 개수
            verbose: 상세 출력 여부
            dataset_name: 검색할 데이터셋
            use_adaptive_strategy: adaptive 전략 사용 여부
            batch_size: 배치 크기 (GPU 임베딩 생성 시 사용)
            
        Returns:
            List of (retrieved_paths, scores, strategy_info) tuples
        """
        results = []
        
        # 1. 모든 쿼리 분석 (adaptive 모드일 때만) - 배치 처리!
        if use_adaptive_strategy:
            # 배치로 쿼리 분석 (SpaCy 병렬화)
            analyses = self.adaptive_strategy.process_query_batch(questions, verbose=False)
        else:
            # Standard 모드: 모든 쿼리를 원본 그대로 사용
            analyses = [{
                'strategy': 'global',
                'reconstructed_query': q,
                'key_tokens': [],
                'metrics': {'attention_entropy': None, 'top3_concentration': None}
            } for q in questions]
        
        # 2. 전략별로 쿼리 그룹화
        global_queries = []
        focused_queries = []
        
        for i, (question, query_idx, analysis) in enumerate(zip(questions, query_indices, analyses)):
            if analysis['strategy'] == 'global':
                global_queries.append((i, question, query_idx, analysis))
            else:
                focused_queries.append((i, analysis['reconstructed_query'], query_idx, analysis))
        
        # 3. Global 쿼리들 한번에 배치 처리 (진짜 배치!)
        if global_queries:
            batch_questions = [q[1] for q in global_queries]
            
            # 텍스트 임베딩 배치로 생성 (모든 쿼리를 한번에!)
            query_embeddings = self.retrievers[retriever_name].encode_text_batch(
                batch_questions, batch_size=batch_size
            )
            
            # FAISS 배치 검색 (한번에 모든 쿼리 검색!)
            if dataset_name:
                all_retrieved_paths, all_scores = self._search_batch_with_embeddings(
                    retriever_name, query_embeddings, k, dataset_name
                )
            else:
                all_retrieved_paths, all_scores = self._search_batch_with_embeddings_global(
                    retriever_name, query_embeddings, k
                )
            
            # 결과 패킹
            for (orig_idx, question, query_idx, analysis), retrieved_paths, scores in zip(
                global_queries, all_retrieved_paths, all_scores
            ):
                # 통계 업데이트
                self.stats['total_queries'] += 1
                self.stats['global_searches'] += 1
                
                strategy_info = {
                    'strategy': 'global',
                    'original_query': question,
                    'reconstructed_query': question,
                    'key_tokens': analysis['key_tokens'],
                    'metrics': analysis['metrics'],
                    'adaptive_enabled': use_adaptive_strategy
                }
                
                results.append((orig_idx, retrieved_paths, scores, strategy_info))
        
        # 4. Focused 쿼리들 한번에 배치 처리 (진짜 배치!)
        if focused_queries:
            batch_questions = [q[1] for q in focused_queries]
            
            # 텍스트 임베딩 배치로 생성 (모든 쿼리를 한번에!)
            query_embeddings = self.retrievers[retriever_name].encode_text_batch(
                batch_questions, batch_size=batch_size
            )
            
            # FAISS 배치 검색 (한번에 모든 쿼리 검색!)
            if dataset_name:
                all_retrieved_paths, all_scores = self._search_batch_with_embeddings(
                    retriever_name, query_embeddings, k, dataset_name
                )
            else:
                all_retrieved_paths, all_scores = self._search_batch_with_embeddings_global(
                    retriever_name, query_embeddings, k
                )
            
            # 결과 패킹
            for (orig_idx, reconstructed_query, query_idx, analysis), retrieved_paths, scores in zip(
                focused_queries, all_retrieved_paths, all_scores
            ):
                # 통계 업데이트
                self.stats['total_queries'] += 1
                self.stats['focused_searches'] += 1
                
                strategy_info = {
                    'strategy': 'focused',
                    'original_query': questions[orig_idx],
                    'reconstructed_query': reconstructed_query,
                    'key_tokens': analysis['key_tokens'],
                    'metrics': analysis['metrics'],
                    'adaptive_enabled': use_adaptive_strategy
                }
                
                results.append((orig_idx, retrieved_paths, scores, strategy_info))
        
        # 5. 원래 순서대로 정렬
        results.sort(key=lambda x: x[0])
        
        # 인덱스 제거하고 반환
        return [(paths, scores, info) for _, paths, scores, info in results]
    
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
        """배치 임베딩으로 전역 검색 """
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
        self, retriever_name: str, query_embedding: np.ndarray, k: int, dataset_name: str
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
            i for i, path in enumerate(all_paths) 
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
        scores, indices = temp_index.search(query_embedding, min(k, len(dataset_indices)))
        retrieved_paths = [all_paths[dataset_indices[idx]] for idx in indices[0]]
        
        return retrieved_paths, scores[0]
    
    def _search_batch_with_embeddings(
        self, retriever_name: str, query_embeddings: np.ndarray, k: int, dataset_name: str
    ) -> Tuple[List[List[str]], List[np.ndarray]]:
        """배치 임베딩으로 데이터셋 내 검색 """
        import faiss
        
        # 정규화
        query_embeddings = query_embeddings.astype(np.float32)
        faiss.normalize_L2(query_embeddings)
        
        # 전체 경로 및 임베딩 가져오기
        all_paths = self.image_paths[retriever_name]["global"]
        all_embeddings = self.image_embeddings[retriever_name]["global"]
        
        # 데이터셋 필터링
        dataset_indices = [
            i for i, path in enumerate(all_paths) 
            if dataset_name.lower() in path.lower()
        ]
        
        if not dataset_indices:
            return [[] for _ in range(len(query_embeddings))], [np.array([]) for _ in range(len(query_embeddings))]
        
        # 필터링된 임베딩으로 임시 인덱스 생성 (한번만!)
        filtered_embeddings = all_embeddings[dataset_indices].astype(np.float32)
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)
        
        # 배치 검색 (한번에!)
        all_scores, all_indices = temp_index.search(query_embeddings, min(k, len(dataset_indices)))
        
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
        output_path: str = "adaptive_retrieval_results.json"
    ) -> List[Dict]:
        """
        모든 쿼리에 대해 adaptive search 수행
        
        Returns:
            List of result dictionaries
        """
        import json
        from tqdm import tqdm
        
        results = []
        
        print(f"\n{'='*60}")
        print(f"Starting Adaptive Batch Retrieval")
        print(f"Retriever: {retriever_name}, k={k}")
        print(f"{'='*60}\n")
        
        for query_idx, query_data in enumerate(tqdm(self.queries, desc="Adaptive Search")):
            question = query_data["question"]
            
            # Adaptive search
            retrieved_paths, scores, strategy_info = self.adaptive_search(
                retriever_name=retriever_name,
                question=question,
                query_idx=query_idx,
                k=k,
                verbose=verbose
            )
            
            # 결과 저장
            result = {
                'query_idx': query_idx,
                'question': question,
                'strategy': strategy_info['strategy'],
                'reconstructed_query': strategy_info['reconstructed_query'],
                'key_tokens': [(t, float(w), p) for t, w, p in strategy_info['key_tokens']],
                'metrics': strategy_info['metrics'],
                'retrieved_images': [
                    {'path': path, 'score': float(score)}
                    for path, score in zip(retrieved_paths, scores)
                ],
                'num_results': len(retrieved_paths)
            }
            results.append(result)
        
        # 통계 출력
        print(f"\n{'='*60}")
        print(f"Adaptive Retrieval Statistics:")
        print(f"  Total queries: {self.stats['total_queries']}")
        print(f"  Global searches: {self.stats['global_searches']} "
              f"({100*self.stats['global_searches']/max(1,self.stats['total_queries']):.1f}%)")
        print(f"  Focused searches: {self.stats['focused_searches']} "
              f"({100*self.stats['focused_searches']/max(1,self.stats['total_queries']):.1f}%)")
        print(f"{'='*60}\n")
        
        # 결과 저장
        if save_results:
            with open(output_path, 'w') as f:
                json.dump({
                    'stats': self.stats,
                    'results': results
                }, f, indent=2)
            print(f"Results saved to: {output_path}")
        
        return results
    
    def print_stats(self):
        """통계 출력"""
        total = max(1, self.stats['total_queries'])
        print(f"\n{'='*60}")
        print(f"Adaptive Retrieval Statistics:")
        print(f"  Total queries: {self.stats['total_queries']}")
        print(f"  Global: {self.stats['global_searches']} ({100*self.stats['global_searches']/total:.1f}%)")
        print(f"  Focused: {self.stats['focused_searches']} "
              f"({100*self.stats['focused_searches']/total:.1f}%)")
        print(f"{'='*60}\n")


def demo_adaptive_retrieval():
    """Adaptive Retrieval 데모"""
    print("\n" + "="*80)
    print("Adaptive Retrieval System Demo")
    print("="*80 + "\n")
    
    # 시스템 초기화
    system = AdaptiveRetrievalSystem(
        data_path="data",
        entropy_threshold=2.0,
        concentration_threshold=0.5,
        top_k_tokens=5,
        min_token_weight=0.05
    )
    
    # 데이터 로드
    queries = system.load_data()
    print(f"✓ Loaded {len(queries)} queries")
    
    # Retriever 초기화
    system.initialize_retrievers()
    print("✓ CLIP retriever initialized")
    
    # 임베딩 및 인덱스 로드
    system.load_embeddings_and_paths('CLIP')
    system.load_faiss_index('CLIP', 'data')
    print("✓ Embeddings and FAISS index loaded")
    
    # 몇 개 쿼리로 테스트
    print(f"\n{'='*80}")
    print("Testing Adaptive Search on Sample Queries")
    print(f"{'='*80}\n")
    
    sample_indices = [0, 1, 2, 5, 10]  # 샘플 쿼리 인덱스
    
    for idx in sample_indices:
        if idx >= len(queries):
            continue
        
        query_data = queries[idx]
        question = query_data["question"]
        
        print(f"\n{'─'*80}")
        print(f"Query #{idx}")
        print(f"{'─'*80}")
        
        # Adaptive search
        paths, scores, info = system.adaptive_search(
            retriever_name='CLIP',
            question=question,
            query_idx=idx,
            k=5,
            verbose=True
        )
        
        print(f"\nTop 5 Results:")
        for i, (path, score) in enumerate(zip(paths, scores)):
            filename = path.split('/')[-1]
            print(f"  {i+1}. score={score:.4f} | {filename}")
    
    # 통계 출력
    system.print_stats()


if __name__ == "__main__":
    demo_adaptive_retrieval()

