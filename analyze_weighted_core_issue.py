"""
Weighted 전략 자체의 성능 문제 분석
- 왜 Weighted가 Global보다 못한지 근본 원인 파악
"""

import pandas as pd
import numpy as np

def analyze_weighted_failures():
    """Weighted 실패 케이스 상세 분석"""
    
    # 최신 로그 파일 사용
    import glob
    csv_files = glob.glob("query_logs_*.csv")
    if not csv_files:
        print("로그 파일을 찾을 수 없습니다.")
        return
    
    latest_csv = sorted(csv_files, key=lambda x: x)[-1]
    print(f"분석 파일: {latest_csv}")
    
    df = pd.read_csv(latest_csv)
    weighted = df[df['strategy'] == 'weighted']
    
    print(f"\n{'='*80}")
    print(f"Weighted 전략 상세 분석 ({len(weighted)}개 쿼리)")
    print(f"{'='*80}")
    
    # 1. 실패 케이스 분석
    failures = weighted[weighted['recall@5'] == 0]
    successes = weighted[weighted['recall@5'] > 0]
    
    print(f"\n1. 성공/실패 분포:")
    print(f"  성공: {len(successes)}개 ({len(successes)/len(weighted)*100:.1f}%)")
    print(f"  실패: {len(failures)}개 ({len(failures)/len(weighted)*100:.1f}%)")
    
    # 2. Key Tokens 분석
    print(f"\n2. Key Tokens 분석:")
    
    # 성공 케이스의 key tokens
    success_tokens = []
    failure_tokens = []
    
    for idx, row in successes.iterrows():
        if isinstance(row['key_tokens'], str) and row['key_tokens'].strip():
            tokens = eval(row['key_tokens']) if row['key_tokens'].startswith('[') else []
            success_tokens.extend(tokens)
    
    for idx, row in failures.iterrows():
        if isinstance(row['key_tokens'], str) and row['key_tokens'].strip():
            tokens = eval(row['key_tokens']) if row['key_tokens'].startswith('[') else []
            failure_tokens.extend(tokens)
    
    from collections import Counter
    success_counter = Counter(success_tokens)
    failure_counter = Counter(failure_tokens)
    
    print(f"\n  성공 케이스의 주요 Key Tokens:")
    for token, count in success_counter.most_common(10):
        print(f"    {token}: {count}회")
    
    print(f"\n  실패 케이스의 주요 Key Tokens:")
    for token, count in failure_counter.most_common(10):
        print(f"    {token}: {count}회")
    
    # 3. RIND 점수 분석
    print(f"\n3. RIND 점수 분석:")
    print(f"  성공 케이스:")
    print(f"    Max RIND - 평균: {successes['max_rind_score'].mean():.6f}")
    print(f"    Max RIND - 최대: {successes['max_rind_score'].max():.6f}")
    print(f"    Max RIND - 최소: {successes['max_rind_score'].min():.6f}")
    
    print(f"  실패 케이스:")
    print(f"    Max RIND - 평균: {failures['max_rind_score'].mean():.6f}")
    print(f"    Max RIND - 최대: {failures['max_rind_score'].max():.6f}")
    print(f"    Max RIND - 최소: {failures['max_rind_score'].min():.6f}")
    
    # 4. 쿼리 길이 분석
    print(f"\n4. 쿼리 길이 분석:")
    successes['query_length'] = successes['question'].str.split().str.len()
    failures['query_length'] = failures['question'].str.split().str.len()
    
    print(f"  성공 케이스 평균 길이: {successes['query_length'].mean():.1f} 단어")
    print(f"  실패 케이스 평균 길이: {failures['query_length'].mean():.1f} 단어")
    
    # 5. Key Token 개수 분석
    print(f"\n5. Key Token 개수 분석:")
    successes['key_token_count'] = successes['key_tokens'].apply(
        lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0
    )
    failures['key_token_count'] = failures['key_tokens'].apply(
        lambda x: len(eval(x)) if isinstance(x, str) and x.startswith('[') else 0
    )
    
    print(f"  성공 케이스 평균 Key Token 개수: {successes['key_token_count'].mean():.1f}")
    print(f"  실패 케이스 평균 Key Token 개수: {failures['key_token_count'].mean():.1f}")
    
    # 6. Top-1 예측 점수 분석
    print(f"\n6. Top-1 예측 점수 분석:")
    print(f"  성공 케이스 평균 Top-1 점수: {successes['top_1_score'].mean():.4f}")
    print(f"  실패 케이스 평균 Top-1 점수: {failures['top_1_score'].mean():.4f}")
    
    # 7. 실패 케이스 상세 분석
    print(f"\n7. 실패 케이스 상세 분석 (상위 10개):")
    print("-" * 80)
    
    failure_details = failures.nlargest(10, 'max_rind_score')
    for idx, row in failure_details.iterrows():
        print(f"\nQuery #{int(row['query_idx'])} (RIND={row['max_rind_score']:.6f})")
        print(f"  쿼리: {row['question'][:80]}...")
        print(f"  Key Tokens: {row['key_tokens']}")
        print(f"  GT Rank: {int(row['gt_rank']) if row['gt_rank'] > 0 else 'Not in top-30'}")
        print(f"  Top-1 예측: {row['top_1_image'].split('/')[-1]} (score: {row['top_1_score']:.4f})")
        print(f"  GT 이미지: {row['gt_image'].split('/')[-1]}")

def analyze_weighted_vs_global():
    """Weighted vs Global 직접 비교"""
    
    import glob
    csv_files = glob.glob("query_logs_*.csv")
    if not csv_files:
        print("로그 파일을 찾을 수 없습니다.")
        return
    
    latest_csv = sorted(csv_files, key=lambda x: x)[-1]
    df = pd.read_csv(latest_csv)
    
    print(f"\n{'='*80}")
    print(f"Weighted vs Global 직접 비교")
    print(f"{'='*80}")
    
    weighted = df[df['strategy'] == 'weighted']
    global_df = df[df['strategy'] == 'global']
    
    print(f"\nWeighted ({len(weighted)}개):")
    print(f"  R@1:  {weighted['recall@1'].mean():.1f}%")
    print(f"  R@5:  {weighted['recall@5'].mean():.1f}%")
    print(f"  R@10: {weighted['recall@10'].mean():.1f}%")
    print(f"  MRR:  {weighted['mrr'].mean():.4f}")
    
    print(f"\nGlobal ({len(global_df)}개):")
    print(f"  R@1:  {global_df['recall@1'].mean():.1f}%")
    print(f"  R@5:  {global_df['recall@5'].mean():.1f}%")
    print(f"  R@10: {global_df['recall@10'].mean():.1f}%")
    print(f"  MRR:  {global_df['mrr'].mean():.4f}")
    
    # 차이 계산
    print(f"\n차이 (Weighted - Global):")
    print(f"  R@1:  {weighted['recall@1'].mean() - global_df['recall@1'].mean():+.1f}%")
    print(f"  R@5:  {weighted['recall@5'].mean() - global_df['recall@5'].mean():+.1f}%")
    print(f"  R@10: {weighted['recall@10'].mean() - global_df['recall@10'].mean():+.1f}%")
    print(f"  MRR:  {weighted['mrr'].mean() - global_df['mrr'].mean():+.4f}")

def main():
    analyze_weighted_failures()
    analyze_weighted_vs_global()
    
    print("\n" + "="*80)
    print("Weighted 성능 개선 방향 제안")
    print("="*80)
    
    print("""
현재 Weighted 전략의 문제점:
1. Key Token 선택이 부정확할 수 있음
2. 가중치 적용 방식이 효과적이지 않을 수 있음
3. blend_alpha가 너무 낮아서 Weighted 임베딩 영향력 부족

개선 방향:
1. Key Token 선택 알고리즘 개선
2. 가중치 적용 방식 변경 (정규화 문제 해결)
3. blend_alpha 증가 (0.2 → 0.5~0.7)
4. RIND 점수 기반 차등 가중치 적용
""")

if __name__ == "__main__":
    main()

