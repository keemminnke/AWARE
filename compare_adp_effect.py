"""
전치사(ADP) 제거 효과 측정
"""

import subprocess
import pandas as pd
import os
import shutil

def modify_code(include_adp):
    """코드에서 ADP 포함 여부 수정"""
    file_path = 'src/adaptive_retrieval_strategy.py'
    
    # 백업
    shutil.copy(file_path, file_path + '.backup')
    
    with open(file_path, 'r') as f:
        content = f.read()
    
    if include_adp:
        # ADP 포함
        content = content.replace(
            'is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]',
            'is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM", "ADP"]'
        )
    else:
        # ADP 제거
        content = content.replace(
            'is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM", "ADP"]',
            'is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]'
        )
    
    with open(file_path, 'w') as f:
        f.write(content)

def run_test(test_name, num_queries=100):
    """테스트 실행"""
    print(f"\n{'='*80}")
    print(f"Testing: {test_name}")
    print(f"{'='*80}")
    
    cmd = [
        "python3", "main.py",
        "--use_adaptive",
        "--max_queries", str(num_queries),
        "--dataset", "mscoco",
        "--blend_alpha", "0.2",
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
        if os.path.exists(new_csv):
            os.remove(new_csv)
        os.rename(latest_csv, new_csv)
        
        # JSON도 이름 변경
        json_files = glob.glob("query_logs_*.json")
        if json_files:
            json_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            latest_json = json_files[0]
            new_json = f"query_logs_{test_name}.json"
            if os.path.exists(new_json):
                os.remove(new_json)
            os.rename(latest_json, new_json)
        
        return new_csv
    
    return None

def analyze_results(csv_path):
    """결과 분석"""
    df = pd.read_csv(csv_path)
    
    weighted = df[df['strategy'] == 'weighted']
    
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
        
        # Key tokens 분석
        adp_count = 0
        total_tokens = 0
        for tokens_str in weighted['key_tokens']:
            if isinstance(tokens_str, str) and tokens_str.strip():
                # "[token1, token2, ...]" 형식에서 토큰 추출
                tokens = eval(tokens_str) if tokens_str.startswith('[') else []
                total_tokens += len(tokens)
                # 전치사로 보이는 토큰 개수 (간단한 휴리스틱)
                common_adp = ['in', 'on', 'at', 'to', 'of', 'from', 'with', 'by', 'for']
                adp_count += sum(1 for t in tokens if t.lower() in common_adp)
        
        results['avg_key_tokens'] = total_tokens / len(weighted) if len(weighted) > 0 else 0
        results['adp_in_key_tokens'] = adp_count
    else:
        results['weighted_r1'] = 0
        results['weighted_r5'] = 0
        results['weighted_r10'] = 0
        results['weighted_mrr'] = 0
        results['weighted_failures'] = 0
        results['weighted_failure_rate'] = 0
        results['avg_key_tokens'] = 0
        results['adp_in_key_tokens'] = 0
    
    # 전체 성능
    results['overall_r1'] = df['recall@1'].mean()
    results['overall_r5'] = df['recall@5'].mean()
    results['overall_r10'] = df['recall@10'].mean()
    results['overall_mrr'] = df['mrr'].mean()
    
    return results

def main():
    results = {}
    
    # 1. ADP 포함 버전 테스트
    print("\n" + "="*80)
    print("1단계: 전치사(ADP) 포함 버전 테스트")
    print("="*80)
    modify_code(include_adp=True)
    csv_path = run_test('with_adp', num_queries=100)
    if csv_path:
        results['with_adp'] = analyze_results(csv_path)
        print(f"\n✓ with_adp 완료")
        print(f"  Weighted: {results['with_adp']['weighted_count']}개 | R@5: {results['with_adp']['weighted_r5']:.1f}% | 실패율: {results['with_adp']['weighted_failure_rate']:.1f}%")
        print(f"  전치사가 key token으로 선택됨: {results['with_adp']['adp_in_key_tokens']}개")
    
    # 2. ADP 제거 버전 테스트
    print("\n" + "="*80)
    print("2단계: 전치사(ADP) 제거 버전 테스트")
    print("="*80)
    modify_code(include_adp=False)
    csv_path = run_test('without_adp', num_queries=100)
    if csv_path:
        results['without_adp'] = analyze_results(csv_path)
        print(f"\n✓ without_adp 완료")
        print(f"  Weighted: {results['without_adp']['weighted_count']}개 | R@5: {results['without_adp']['weighted_r5']:.1f}% | 실패율: {results['without_adp']['weighted_failure_rate']:.1f}%")
        print(f"  전치사가 key token으로 선택됨: {results['without_adp']['adp_in_key_tokens']}개")
    
    # 코드 원상복구 (ADP 제거 상태로)
    modify_code(include_adp=False)
    
    # 결과 비교
    if 'with_adp' in results and 'without_adp' in results:
        print("\n" + "="*80)
        print("전치사(ADP) 제거 효과 분석")
        print("="*80)
        
        with_adp = results['with_adp']
        without_adp = results['without_adp']
        
        print(f"\n{'Metric':<25} {'포함':<15} {'제거':<15} {'변화':<15}")
        print("-"*80)
        
        metrics = [
            ('Weighted 개수', 'weighted_count', '{:.0f}'),
            ('Weighted R@1', 'weighted_r1', '{:.1f}%'),
            ('Weighted R@5', 'weighted_r5', '{:.1f}%'),
            ('Weighted R@10', 'weighted_r10', '{:.1f}%'),
            ('Weighted 실패율', 'weighted_failure_rate', '{:.1f}%'),
            ('Overall R@5', 'overall_r5', '{:.1f}%'),
            ('Overall MRR', 'overall_mrr', '{:.4f}'),
            ('Key Tokens에 전치사', 'adp_in_key_tokens', '{:.0f}개'),
        ]
        
        for label, key, fmt in metrics:
            val_with = with_adp[key]
            val_without = without_adp[key]
            
            if key == 'weighted_count' or key == 'adp_in_key_tokens':
                diff = val_without - val_with
                symbol = ""
            elif key == 'weighted_failure_rate':
                diff = val_without - val_with
                symbol = "✅" if diff < 0 else "❌" if diff > 0 else "="
            else:
                diff = val_without - val_with
                symbol = "✅" if diff > 0 else "❌" if diff < 0 else "="
            
            print(f"{label:<25} {fmt.format(val_with):<15} {fmt.format(val_without):<15} {symbol} {diff:+.1f}")
        
        print("\n" + "="*80)
        print("결론")
        print("="*80)
        
        if without_adp['weighted_r5'] > with_adp['weighted_r5']:
            print("✅ 전치사 제거가 Weighted 성능을 개선했습니다!")
        elif without_adp['weighted_r5'] < with_adp['weighted_r5']:
            print("❌ 전치사 제거가 Weighted 성능을 악화시켰습니다.")
        else:
            print("= 전치사 제거가 Weighted 성능에 영향을 주지 않았습니다.")
        
        if without_adp['overall_r5'] > with_adp['overall_r5']:
            print("✅ 전치사 제거가 전체 성능을 개선했습니다!")
        elif without_adp['overall_r5'] < with_adp['overall_r5']:
            print("❌ 전치사 제거가 전체 성능을 악화시켰습니다.")
        else:
            print("= 전치사 제거가 전체 성능에 영향을 주지 않았습니다.")

if __name__ == "__main__":
    main()

