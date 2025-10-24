"""
개선 사항 테스트:
1. 전치사(ADP) 제거 효과
2. blend_alpha 여러 값 비교
"""

import subprocess
import pandas as pd
import json
import os

def run_test(test_name, blend_alpha, num_queries=100):
    """특정 설정으로 테스트 실행"""
    print(f"\n{'='*80}")
    print(f"Testing: {test_name} (blend_alpha={blend_alpha})")
    print(f"{'='*80}")
    
    cmd = [
        "python3", "main.py",
        "--use_adaptive",
        "--max_queries", str(num_queries),
        "--dataset", "mscoco",
        "--blend_alpha", str(blend_alpha),
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # 마지막 로그 파일 찾기
    import glob
    csv_files = glob.glob("query_logs_*.csv")
    if csv_files:
        csv_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        latest_csv = csv_files[0]
        
        # 이름 변경
        new_csv = f"query_logs_{test_name}.csv"
        os.rename(latest_csv, new_csv)
        
        # JSON도 이름 변경
        json_files = glob.glob("query_logs_*.json")
        if json_files:
            json_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            latest_json = json_files[0]
            new_json = f"query_logs_{test_name}.json"
            os.rename(latest_json, new_json)
        
        return new_csv
    
    return None

def analyze_results(csv_path):
    """결과 분석"""
    df = pd.read_csv(csv_path)
    
    weighted = df[df['strategy'] == 'weighted']
    global_df = df[df['strategy'] == 'global']
    
    results = {
        'total_queries': len(df),
        'weighted_count': len(weighted),
        'weighted_pct': len(weighted) / len(df) * 100 if len(df) > 0 else 0,
    }
    
    if len(weighted) > 0:
        results['weighted_r1'] = weighted['recall@1'].mean()
        results['weighted_r5'] = weighted['recall@5'].mean()
        results['weighted_r10'] = weighted['recall@10'].mean()
        results['weighted_mrr'] = weighted['mrr'].mean()
        results['weighted_failures'] = len(weighted[weighted['recall@5'] == 0])
        results['weighted_failure_rate'] = results['weighted_failures'] / len(weighted) * 100
    else:
        results['weighted_r1'] = 0
        results['weighted_r5'] = 0
        results['weighted_r10'] = 0
        results['weighted_mrr'] = 0
        results['weighted_failures'] = 0
        results['weighted_failure_rate'] = 0
    
    if len(global_df) > 0:
        results['global_r1'] = global_df['recall@1'].mean()
        results['global_r5'] = global_df['recall@5'].mean()
        results['global_r10'] = global_df['recall@10'].mean()
        results['global_mrr'] = global_df['mrr'].mean()
    
    # 전체 성능
    results['overall_r1'] = df['recall@1'].mean()
    results['overall_r5'] = df['recall@5'].mean()
    results['overall_r10'] = df['recall@10'].mean()
    results['overall_mrr'] = df['mrr'].mean()
    
    return results

def print_summary(all_results):
    """결과 요약 출력"""
    print("\n" + "="*100)
    print("전체 결과 비교 (전치사 제거 적용됨)")
    print("="*100)
    
    print(f"\n{'Test':<20} {'W-개수':<10} {'W-R@1':<10} {'W-R@5':<10} {'W-실패율':<12} {'Overall-R@5':<12} {'Overall-MRR':<12}")
    print("-"*100)
    
    for test_name, r in all_results.items():
        print(f"{test_name:<20} {r['weighted_count']:<10d} {r['weighted_r1']:<10.1f} {r['weighted_r5']:<10.1f} {r['weighted_failure_rate']:<12.1f} {r['overall_r5']:<12.1f} {r['overall_mrr']:<12.4f}")
    
    # 베이스라인(blend_alpha=0.2) 대비 개선
    if 'no_adp_blend_0.2' in all_results:
        baseline = all_results['no_adp_blend_0.2']
        
        print("\n" + "="*100)
        print("베이스라인 대비 개선도 (no_adp_blend_0.2 기준)")
        print("="*100)
        
        print(f"\n{'Test':<20} {'W-R@5 변화':<15} {'W-실패율 변화':<18} {'Overall-R@5 변화':<18}")
        print("-"*100)
        
        for test_name, r in all_results.items():
            if test_name == 'no_adp_blend_0.2':
                continue
            
            r5_diff = r['weighted_r5'] - baseline['weighted_r5']
            fail_diff = r['weighted_failure_rate'] - baseline['weighted_failure_rate']
            overall_diff = r['overall_r5'] - baseline['overall_r5']
            
            r5_symbol = "✅" if r5_diff > 0 else "❌" if r5_diff < 0 else "="
            fail_symbol = "✅" if fail_diff < 0 else "❌" if fail_diff > 0 else "="
            overall_symbol = "✅" if overall_diff > 0 else "❌" if overall_diff < 0 else "="
            
            print(f"{test_name:<20} {r5_symbol} {r5_diff:>+6.1f}%        {fail_symbol} {fail_diff:>+6.1f}%           {overall_symbol} {overall_diff:>+6.1f}%")

def main():
    # 테스트 설정
    tests = [
        ('no_adp_blend_0.2', 0.2),  # 전치사 제거 + blend_alpha=0.2 (기본값)
        ('no_adp_blend_0.3', 0.3),  # 전치사 제거 + blend_alpha=0.3
        ('no_adp_blend_0.4', 0.4),  # 전치사 제거 + blend_alpha=0.4
        ('no_adp_blend_0.5', 0.5),  # 전치사 제거 + blend_alpha=0.5
    ]
    
    all_results = {}
    
    for test_name, blend_alpha in tests:
        csv_path = run_test(test_name, blend_alpha, num_queries=100)
        
        if csv_path:
            results = analyze_results(csv_path)
            all_results[test_name] = results
            
            print(f"\n✓ {test_name} 완료")
            print(f"  Weighted: {results['weighted_count']}개 | R@5: {results['weighted_r5']:.1f}% | 실패율: {results['weighted_failure_rate']:.1f}%")
            print(f"  Overall R@5: {results['overall_r5']:.1f}%")
    
    # 결과 요약
    print_summary(all_results)
    
    # 베이스라인(원본 1.5) 결과 추가
    print("\n" + "="*100)
    print("참고: 원본 베이스라인 (전치사 포함 + blend_alpha=0.2)")
    print("="*100)
    
    try:
        baseline_df = pd.read_csv('query_logs_mscoco2014_karpathy_20251024_210942.csv')
        baseline_results = analyze_results('query_logs_mscoco2014_karpathy_20251024_210942.csv')
        print(f"  Weighted: {baseline_results['weighted_count']}개 | R@5: {baseline_results['weighted_r5']:.1f}% | 실패율: {baseline_results['weighted_failure_rate']:.1f}%")
        print(f"  Overall R@5: {baseline_results['overall_r5']:.1f}%")
        
        # 개선도 계산
        if 'no_adp_blend_0.2' in all_results:
            new_result = all_results['no_adp_blend_0.2']
            print(f"\n전치사 제거 효과 (blend_alpha=0.2 고정):")
            print(f"  W-R@5: {baseline_results['weighted_r5']:.1f}% → {new_result['weighted_r5']:.1f}% ({new_result['weighted_r5']-baseline_results['weighted_r5']:+.1f}%)")
            print(f"  W-실패율: {baseline_results['weighted_failure_rate']:.1f}% → {new_result['weighted_failure_rate']:.1f}% ({new_result['weighted_failure_rate']-baseline_results['weighted_failure_rate']:+.1f}%)")
            print(f"  Overall R@5: {baseline_results['overall_r5']:.1f}% → {new_result['overall_r5']:.1f}% ({new_result['overall_r5']-baseline_results['overall_r5']:+.1f}%)")
    except FileNotFoundError:
        print("  원본 베이스라인 파일을 찾을 수 없습니다.")
    
    # 최적 설정 추천
    print("\n" + "="*100)
    print("추천 설정")
    print("="*100)
    
    best_test = None
    best_score = -1
    
    for test_name, r in all_results.items():
        # Overall R@5와 Weighted 실패율을 고려한 점수
        score = r['overall_r5'] - r['weighted_failure_rate'] * 0.3
        
        if score > best_score:
            best_score = score
            best_test = test_name
    
    if best_test:
        r = all_results[best_test]
        blend_val = float(best_test.split('_')[-1])
        print(f"\n✅ 최적 설정: blend_alpha = {blend_val}")
        print(f"   - Overall R@5: {r['overall_r5']:.1f}%")
        print(f"   - Weighted R@5: {r['weighted_r5']:.1f}%")
        print(f"   - Weighted 실패율: {r['weighted_failure_rate']:.1f}%")
    
    # 결과 저장
    with open('improvement_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n상세 결과 저장: improvement_results.json")

if __name__ == "__main__":
    main()

