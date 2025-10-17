"""
Adaptive Retrieval System - Main Entry Point
기존 데이터셋을 사용한 검색 테스트
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.adaptive_retrieval import AdaptiveRetrievalSystem


def test_adaptive_search(args):
    """Adaptive search 테스트"""
    
    print("\n" + "="*80)
    print("Adaptive Retrieval System - Test")
    print("="*80)
    
    # 시스템 초기화
    print(f"\n[1] 시스템 초기화...")
    system = AdaptiveRetrievalSystem(
        data_path=args.data_path,
        entropy_threshold=args.entropy_threshold,
        concentration_threshold=args.concentration_threshold,
        top_k_tokens=args.top_k_tokens,
        min_token_weight=args.min_token_weight
    )
    
    # 데이터 로드
    print(f"[2] 데이터 로드...")
    queries = system.load_data()
    print(f"  → 총 {len(queries):,}개 쿼리 로드")
    
    # 데이터셋 필터링
    if args.dataset:
        original_count = len(queries)
        queries = [q for q in queries if q.get('dataset', '').lower() == args.dataset.lower()]
        print(f"  → 데이터셋 '{args.dataset}' 필터링: {len(queries):,}개")
        
        if len(queries) == 0:
            print(f"\n오류: '{args.dataset}' 데이터셋에 해당하는 쿼리가 없습니다.")
            print(f"사용 가능한 데이터셋: mscoco, flickr")
            sys.exit(1)
    
    # Retriever 초기화
    print(f"[3] CLIP Retriever 초기화...")
    system.initialize_retrievers()
    
    # 임베딩 및 인덱스 로드
    print(f"[4] 임베딩 및 FAISS 인덱스 로드...")
    system.load_embeddings_and_paths('CLIP')
    system.load_faiss_index('CLIP', args.data_path)
    
    # 테스트할 쿼리 선택
    if args.query_indices:
        # 지정된 인덱스 사용
        test_indices = [int(idx) for idx in args.query_indices.split(',')]
        # 원본 데이터에서의 인덱스를 찾기
        test_queries = []
        for idx in test_indices:
            if idx < len(system.queries):
                # 필터링된 queries에서 해당 쿼리 찾기
                original_query = system.queries[idx]
                if args.dataset:
                    if original_query.get('dataset', '').lower() == args.dataset.lower():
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
        print(f"데이터셋: {args.dataset.upper()}")
    print(f"{'='*80}\n")
    
    # 각 쿼리 테스트
    for query_data in test_queries[:args.max_queries]:  # max_queries로 제한
        # 원본 인덱스 찾기
        idx = query_data.get('img_id', 0)
        question = query_data['question']
        
        print(f"{'─'*80}")
        print(f"Query (img_id={idx})")
        print(f"{'─'*80}")
        print(f"Question: {question[:100]}...")
        print(f"Image: {query_data['img_path']}")
        print(f"Dataset: {query_data.get('dataset', 'unknown').upper()}")
        
        # Adaptive search 수행
        paths, scores, info = system.adaptive_search(
            retriever_name='CLIP',
            question=question,
            query_idx=idx,
            k=args.top_k,
            verbose=args.verbose,
            dataset_name=args.dataset  # 데이터셋 필터링 추가
        )
        
        # 결과 출력
        print(f"\n전략: {info['strategy'].upper()}")
        
        if not args.verbose:
            print(f"메트릭:")
            print(f"  - Entropy: {info['metrics']['attention_entropy']:.4f}")
            print(f"  - Concentration: {info['metrics']['top3_concentration']:.4f}")
        
        if info['strategy'] == 'focused':
            print(f"재구성된 쿼리: '{info['reconstructed_query']}'")
        
        print(f"\nTop {min(args.top_k, len(paths))} 검색 결과:")
        for i, (path, score) in enumerate(zip(paths, scores)):
            filename = path.split('/')[-1]
            dataset = "MSCOCO" if "mscoco" in path else "Flickr"
            print(f"  {i+1}. [{dataset:7s}] {filename:30s} (score={score:.4f})")
        
        print()
    
    # 통계 출력
    print(f"{'='*80}")
    print(f"테스트 완료")
    print(f"{'='*80}")
    system.print_stats()

def main():
    parser = argparse.ArgumentParser(
        description='Adaptive Retrieval System - 데이터셋 기반 검색 테스트',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예제:
  # 전체 데이터셋 테스트 (최대 100개)
  python3 main.py
  
  # MSCOCO 데이터셋만 테스트
  python3 main.py --dataset mscoco
  
  # Flickr 데이터셋만 테스트
  python3 main.py --dataset flickr
  
  # 특정 쿼리 인덱스만 테스트
  python3 main.py --query_indices 0,10,100,1000
  
  # MSCOCO에서 특정 인덱스만
  python3 main.py --dataset mscoco --query_indices 0,10,100
  
  # Top-10 결과, 상세 출력
  python3 main.py --top_k 10 --verbose
  
  # 최대 10개만 테스트
  python3 main.py --max_queries 10
  
  # 임계값 조정 (더 많은 쿼리를 focused로)
  python3 main.py --entropy_threshold 3.0 --concentration_threshold 0.3
        """
    )
    
    # 테스트 설정
    parser.add_argument(
        '--dataset',
        type=str,
        choices=['mscoco', 'flickr'],
        default=None,
        help='테스트할 데이터셋 선택 (mscoco 또는 flickr, 미지정시 전체)'
    )
    parser.add_argument(
        '--query_indices',
        type=str,
        default=None,
        help='테스트할 쿼리 인덱스 (쉼표로 구분, 예: 0,10,100)'
    )
    parser.add_argument(
        '--max_queries',
        type=int,
        default=100,
        help='최대 테스트 쿼리 개수 (default: 100, 전체 테스트시 매우 오래 걸림)'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=5,
        help='검색할 이미지 개수 (default: 5)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='상세 출력'
    )
    
    # Adaptive Retrieval 파라미터
    parser.add_argument(
        '--entropy_threshold',
        type=float,
        default=2.0,
        help='Entropy 임계값 (default: 2.0, 낮을수록 focused 어려움)'
    )
    parser.add_argument(
        '--concentration_threshold',
        type=float,
        default=0.5,
        help='Concentration 임계값 (default: 0.5, 높을수록 focused 어려움)'
    )
    parser.add_argument(
        '--top_k_tokens',
        type=int,
        default=5,
        help='쿼리 재구성 시 사용할 토큰 수 (default: 5)'
    )
    parser.add_argument(
        '--min_token_weight',
        type=float,
        default=0.05,
        help='최소 토큰 가중치 (default: 0.05)'
    )
    
    # 데이터 경로
    parser.add_argument(
        '--data_path',
        type=str,
        default='data',
        help='데이터 경로 (default: data)'
    )
    
    args = parser.parse_args()
    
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
