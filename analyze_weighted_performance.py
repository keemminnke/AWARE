"""
Weighted vs Global 전략 성능 분석 스크립트
"""

import pandas as pd
import json
import sys
from collections import defaultdict

def load_logs(csv_path):
    """CSV 로그 파일 로드"""
    df = pd.read_csv(csv_path)
    return df

def analyze_strategy_performance(df):
    """전략별 성능 비교"""
    print("\n" + "="*80)
    print("전략별 성능 비교 (Weighted vs Global)")
    print("="*80)
    
    strategies = ['weighted', 'global']
    
    for strategy in strategies:
        strategy_df = df[df['strategy'] == strategy]
        
        if len(strategy_df) == 0:
            continue
        
        print(f"\n[{strategy.upper()}] 전략 ({len(strategy_df)}개 쿼리)")
        print("-" * 80)
        
        # Recall 계산 (이미 백분율로 저장되어 있음)
        recall_at_1 = strategy_df['recall@1'].mean()
        recall_at_5 = strategy_df['recall@5'].mean()
        recall_at_10 = strategy_df['recall@10'].mean()
        
        # NDCG 계산
        ndcg_at_10 = strategy_df['ndcg@10'].mean()
        
        # MRR 계산
        mrr = strategy_df['mrr'].mean()
        
        print(f"  Recall@1:  {recall_at_1:.1f}%")
        print(f"  Recall@5:  {recall_at_5:.1f}%")
        print(f"  Recall@10: {recall_at_10:.1f}%")
        print(f"  NDCG@10:   {ndcg_at_10:.1f}%")
        print(f"  MRR:       {mrr:.4f}")
        
        # GT Rank 분포
        print(f"\n  GT Rank 분포:")
        found = strategy_df[strategy_df['gt_rank'] > 0]
        not_found = len(strategy_df) - len(found)
        
        if len(found) > 0:
            rank_counts = found['gt_rank'].value_counts().sort_index()
            for rank, count in rank_counts.head(10).items():
                pct = count / len(strategy_df) * 100
                print(f"    Rank {int(rank):2d}: {count:3d}개 ({pct:5.1f}%)")
        
        if not_found > 0:
            pct = not_found / len(strategy_df) * 100
            print(f"    Not in top-30: {not_found:3d}개 ({pct:5.1f}%)")
        
        # RIND 점수 통계
        print(f"\n  RIND 점수 통계:")
        print(f"    Max RIND - 평균:  {strategy_df['max_rind_score'].mean():.6f}")
        print(f"    Max RIND - 최대:  {strategy_df['max_rind_score'].max():.6f}")
        print(f"    Max RIND - 최소:  {strategy_df['max_rind_score'].min():.6f}")
        print(f"    Mean RIND - 평균: {strategy_df['mean_rind_score'].mean():.6f}")

def analyze_weighted_failures(df):
    """Weighted 전략의 실패 케이스 분석"""
    print("\n" + "="*80)
    print("Weighted 전략 실패 케이스 분석 (Recall@5 = 0)")
    print("="*80)
    
    weighted_df = df[df['strategy'] == 'weighted']
    failures = weighted_df[weighted_df['recall@5'] == 0]
    
    print(f"\n총 Weighted 쿼리: {len(weighted_df)}개")
    print(f"실패 케이스 (Recall@5=0): {len(failures)}개 ({len(failures)/len(weighted_df)*100:.1f}%)")
    
    if len(failures) > 0:
        print("\n상위 10개 실패 케이스:")
        print("-" * 80)
        
        for idx, row in failures.head(10).iterrows():
            print(f"\nQuery #{int(row['query_idx'])} (img_id={int(row['img_id'])})")
            print(f"  쿼리: {row['question'][:80]}...")
            print(f"  GT 이미지: {row['gt_image'].split('/')[-1]}")
            print(f"  GT Rank: {int(row['gt_rank']) if row['gt_rank'] > 0 else 'Not in top-30'}")
            print(f"  Max RIND: {row['max_rind_score']:.6f} | Mean RIND: {row['mean_rind_score']:.6f}")
            print(f"  Key Tokens: {row['key_tokens']}")
            print(f"  Top-1 예측: {row['top_1_image'].split('/')[-1]} (score: {row['top_1_score']:.4f})")

def compare_same_query(df):
    """같은 이미지에 대한 Weighted vs Global 비교"""
    print("\n" + "="*80)
    print("같은 이미지에 대한 Weighted vs Global 성능 비교")
    print("="*80)
    
    # img_id별로 그룹화
    grouped = df.groupby('img_id')
    
    better_weighted = 0
    better_global = 0
    equal = 0
    
    weighted_wins = []
    global_wins = []
    
    for img_id, group in grouped:
        weighted_queries = group[group['strategy'] == 'weighted']
        global_queries = group[group['strategy'] == 'global']
        
        if len(weighted_queries) > 0 and len(global_queries) > 0:
            # 평균 Recall@5 비교
            weighted_recall = weighted_queries['recall@5'].mean()
            global_recall = global_queries['recall@5'].mean()
            
            if weighted_recall > global_recall:
                better_weighted += 1
                weighted_wins.append((img_id, weighted_recall, global_recall, group.iloc[0]['gt_image']))
            elif global_recall > weighted_recall:
                better_global += 1
                global_wins.append((img_id, weighted_recall, global_recall, group.iloc[0]['gt_image']))
            else:
                equal += 1
    
    total = better_weighted + better_global + equal
    
    print(f"\n총 비교 가능한 이미지: {total}개")
    print(f"  Weighted가 더 좋음: {better_weighted}개 ({better_weighted/total*100:.1f}%)")
    print(f"  Global이 더 좋음:   {better_global}개 ({better_global/total*100:.1f}%)")
    print(f"  동일:               {equal}개 ({equal/total*100:.1f}%)")
    
    if len(global_wins) > 0:
        print(f"\nGlobal이 크게 이긴 케이스 (상위 5개):")
        print("-" * 80)
        global_wins.sort(key=lambda x: x[2] - x[1], reverse=True)
        for img_id, w_recall, g_recall, gt_image in global_wins[:5]:
            print(f"  img_id={int(img_id):3d} | Weighted: {w_recall:.0f}% | Global: {g_recall:.0f}% | Diff: +{g_recall-w_recall:.0f}%")
            print(f"    GT: {gt_image.split('/')[-1]}")

def analyze_rind_threshold_impact(df):
    """RIND 임계값의 영향 분석"""
    print("\n" + "="*80)
    print("RIND 임계값 영향 분석")
    print("="*80)
    
    threshold = df['rind_threshold'].iloc[0]
    print(f"\n현재 임계값: {threshold:.6f}")
    
    # Weighted로 선택된 쿼리들의 max RIND 분포
    weighted_df = df[df['strategy'] == 'weighted']
    global_df = df[df['strategy'] == 'global']
    
    print(f"\nWeighted 쿼리 Max RIND 분포:")
    print(f"  최소: {weighted_df['max_rind_score'].min():.6f}")
    print(f"  25%:  {weighted_df['max_rind_score'].quantile(0.25):.6f}")
    print(f"  중앙: {weighted_df['max_rind_score'].median():.6f}")
    print(f"  75%:  {weighted_df['max_rind_score'].quantile(0.75):.6f}")
    print(f"  최대: {weighted_df['max_rind_score'].max():.6f}")
    
    print(f"\nGlobal 쿼리 Max RIND 분포:")
    print(f"  최소: {global_df['max_rind_score'].min():.6f}")
    print(f"  25%:  {global_df['max_rind_score'].quantile(0.25):.6f}")
    print(f"  중앙: {global_df['max_rind_score'].median():.6f}")
    print(f"  75%:  {global_df['max_rind_score'].quantile(0.75):.6f}")
    print(f"  최대: {global_df['max_rind_score'].max():.6f}")
    
    # Weighted의 성능 분석 by RIND score range
    print(f"\nWeighted 전략의 RIND 점수 범위별 성능:")
    print("-" * 80)
    
    rind_bins = [0.0387, 0.05, 0.07, 0.10, 1.0]
    bin_labels = ['0.0387-0.05', '0.05-0.07', '0.07-0.10', '0.10+']
    
    weighted_df['rind_bin'] = pd.cut(weighted_df['max_rind_score'], bins=rind_bins, labels=bin_labels, include_lowest=True)
    
    for label in bin_labels:
        bin_df = weighted_df[weighted_df['rind_bin'] == label]
        if len(bin_df) > 0:
            recall_1 = bin_df['recall@1'].mean()
            recall_5 = bin_df['recall@5'].mean()
            print(f"  {label:12s}: {len(bin_df):2d}개 | R@1={recall_1:.1f}% | R@5={recall_5:.1f}%")

def main():
    if len(sys.argv) < 2:
        print("사용법: python analyze_weighted_performance.py <csv_log_file>")
        print("\n최근 로그 파일을 찾습니다...")
        import glob
        csv_files = glob.glob("query_logs_*.csv")
        if csv_files:
            csv_files.sort(key=lambda x: x, reverse=True)
            csv_path = csv_files[0]
            print(f"자동 선택: {csv_path}")
        else:
            print("로그 파일을 찾을 수 없습니다.")
            sys.exit(1)
    else:
        csv_path = sys.argv[1]
    
    print(f"\n로그 파일 분석: {csv_path}")
    
    df = load_logs(csv_path)
    
    print(f"총 쿼리 개수: {len(df)}")
    
    analyze_strategy_performance(df)
    
    analyze_weighted_failures(df)
    
    compare_same_query(df)
    
    analyze_rind_threshold_impact(df)
    
    print("\n" + "="*80)
    print("분석 완료")
    print("="*80)

if __name__ == "__main__":
    main()

