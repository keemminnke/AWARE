"""
구체성 점수가 RIND 점수에 미치는 영향 테스트
"""

import sys
import os
sys.path.append('.')
from specificity_scores import get_specificity_score, SPECIFICITY_SCORES

def test_rind_impact():
    """구체성 점수가 RIND 점수에 미치는 영향 테스트"""
    
    print("구체성 점수가 RIND 점수에 미치는 영향")
    print("="*60)
    
    # 가상의 값들 (일반적인 CLIP attention 값들)
    Hi = 0.5  # entropy
    amax = 0.1  # attention weight
    
    test_words = [
        'motorcycle',  # 구체성 2.0
        'bathroom',    # 구체성 0.5  
        'utensils',    # 구체성 2.0
        'toilet',      # 구체성 0.5
        'person',      # 구체성 2.0
        'clean',       # 구체성 0.5
        'table',       # 구체성 2.0
        'sink'         # 구체성 0.5
    ]
    
    print(f"{'단어':<12} {'구체성':<8} {'이전 RIND':<12} {'현재 RIND':<12} {'변화':<10}")
    print("-"*60)
    
    for word in test_words:
        specificity = get_specificity_score(word, SPECIFICITY_SCORES)
        
        # 이전: si = 1.0 (콘텐츠 토큰인 경우)
        old_si = 1.0
        old_rind = Hi * amax * old_si
        
        # 현재: si = 1.0 * 구체성 점수
        new_si = 1.0 * specificity
        new_rind = Hi * amax * new_si
        
        change = new_rind - old_rind
        change_pct = (new_rind / old_rind - 1) * 100 if old_rind > 0 else 0
        
        print(f"{word:<12} {specificity:<8.1f} {old_rind:<12.4f} {new_rind:<12.4f} {change_pct:+.1f}%")
    
    print("\n" + "="*60)
    print("결론:")
    print("="*60)
    print("""
구체성 점수가 높은 단어들(motorcycle, utensils, person, table):
→ RIND 점수가 2배 증가 → 임계값(0.0387) 통과 확률 증가

구체성 점수가 낮은 단어들(bathroom, toilet, clean, sink):  
→ RIND 점수가 0.5배 감소 → 임계값 통과 확률 감소

결과: 구체적인 객체가 있는 쿼리들이 더 많이 Weighted로 분류됨!
""")

if __name__ == "__main__":
    test_rind_impact()
