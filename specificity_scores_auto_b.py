"""
Option B: Brysbaert Concreteness Dataset 기반 구체성 점수 시스템
- 40,000+ 영어 단어의 인간 평가 concreteness 점수 (1~5)
- 4,000+ 참가자의 평가를 평균한 신뢰도 높은 데이터
"""

import pandas as pd
from typing import Dict
from wordfreq import word_frequency
import os


class ConcretenessDatasetScorer:
    """Brysbaert et al. (2014) Concreteness Dataset 기반 구체성 점수"""

    def __init__(self, dataset_path: str = "Concreteness_ratings_Brysbaert_et_al_BRM.txt"):
        """
        Args:
            dataset_path: Concreteness ratings 파일 경로
        """
        self.cache: Dict[str, float] = {}
        self.concreteness: Dict[str, float] = {}
        self.dataset_loaded = False

        # 데이터셋 로드
        if os.path.exists(dataset_path):
            self._load_dataset(dataset_path)
        else:
            print(f"Warning: Concreteness dataset not found at {dataset_path}")
            print("Falling back to word frequency method")

    def _load_dataset(self, path: str):
        """Concreteness dataset 로드"""
        try:
            # TSV 형식으로 로드
            df = pd.read_csv(path, sep='\t', encoding='utf-8')

            # Word와 Conc.M (concreteness mean) 컬럼 사용
            if 'Word' not in df.columns or 'Conc.M' not in df.columns:
                print(f"Warning: Invalid dataset format")
                return

            # 소문자로 변환하여 딕셔너리 생성
            self.concreteness = dict(zip(
                df['Word'].str.lower(),
                df['Conc.M']
            ))

            self.dataset_loaded = True
            print(f"Loaded {len(self.concreteness)} concreteness ratings from dataset")

            # 통계 출력
            conc_values = list(self.concreteness.values())
            print(f"  Mean: {sum(conc_values)/len(conc_values):.2f}")
            print(f"  Min: {min(conc_values):.2f}, Max: {max(conc_values):.2f}")
            print(f"  Median: {sorted(conc_values)[len(conc_values)//2]:.2f}")

        except Exception as e:
            print(f"Error loading concreteness dataset: {e}")
            self.dataset_loaded = False

    def get_concreteness_score(self, word: str) -> float:
        """
        Concreteness dataset에서 점수 조회

        Concreteness 점수 (1~5):
        - 1.0: 매우 추상적 (idea, freedom, love)
        - 2.5: 중간 (situation, problem, time)
        - 4.0: 구체적 (car, house, table)
        - 5.0: 매우 구체적 (motorcycle, banana, helmet)

        Returns:
            None if not found, else concreteness score (1~5)
        """
        if not self.dataset_loaded:
            return None

        word_lower = word.lower()
        return self.concreteness.get(word_lower, None)

    def get_frequency_fallback(self, word: str) -> float:
        """
        Word frequency 기반 fallback (dataset에 없을 때)

        Returns:
            0.5~2.0 범위의 구체성 점수
        """
        word_lower = word.lower()
        freq = word_frequency(word_lower, 'en')

        if freq == 0:
            return 1.0

        import math
        log_freq = math.log10(freq)

        # log_freq를 0.5~2.0으로 매핑
        if log_freq >= -2:
            return 0.5
        elif log_freq >= -6:
            specificity = 0.5 + ((-2 - log_freq) / 4) * 1.0
            return specificity
        else:
            specificity = 1.5 + ((-6 - log_freq) / 4) * 0.5
            return min(2.0, specificity)

    def get_score(self, word: str, pos: str = None) -> float:
        """
        구체성 점수 계산

        Args:
            word: 단어
            pos: POS tag (optional, 현재 미사용)

        Returns:
            0.5~2.0 범위의 구체성 점수
        """
        # 캐시 확인
        if word in self.cache:
            return self.cache[word]

        score = 1.0  # 기본값

        # 1. Concreteness dataset 우선
        conc_score = self.get_concreteness_score(word)

        if conc_score is not None:
            # Concreteness (1~5)를 Specificity (0.5~2.0)로 변환
            # 1.0 -> 0.5 (매우 추상적)
            # 3.0 -> 1.25 (중간)
            # 5.0 -> 2.0 (매우 구체적)
            score = 0.5 + (conc_score - 1.0) * 0.375
        else:
            # 2. Dataset에 없으면 frequency fallback
            score = self.get_frequency_fallback(word)

        # 캐시 저장
        self.cache[word] = score
        return score

    def get_scores_batch(self, words: list) -> Dict[str, float]:
        """배치로 여러 단어의 점수 계산"""
        return {word: self.get_score(word) for word in words}

    def get_stats(self):
        """통계 정보 출력"""
        print(f"Dataset loaded: {self.dataset_loaded}")
        print(f"Total words in dataset: {len(self.concreteness)}")
        print(f"Cache size: {len(self.cache)}")


# 전역 인스턴스
_SCORER_B = ConcretenessDatasetScorer()


def get_specificity_score(word: str, pos: str = None) -> float:
    """
    호환성 함수 (기존 코드와 동일한 인터페이스)

    Args:
        word: 단어
        pos: POS tag (현재 미사용, 호환성 유지용)

    Returns:
        0.5~2.0 범위의 구체성 점수
    """
    return _SCORER_B.get_score(word, pos)


if __name__ == "__main__":
    # 테스트
    test_words = [
        # 구체적 객체
        'motorcycle', 'utensils', 'banana', 'helmet', 'laptop',
        # 일반적 단어
        'thing', 'stuff', 'place', 'red', 'big',
        # 중간
        'person', 'vehicle', 'food', 'bathroom', 'toilet',
        # 동사
        'riding', 'eating', 'doing',
        # 전치사/관사
        'on', 'the', 'in',
        # 추상적 개념
        'idea', 'freedom', 'love', 'time'
    ]

    print("=" * 70)
    print("Option B: Brysbaert Concreteness Dataset 기반 구체성 점수")
    print("=" * 70)

    scorer = ConcretenessDatasetScorer()

    for word in test_words:
        score = scorer.get_score(word)

        # Concreteness 원본 점수와 fallback 확인
        conc_score = scorer.get_concreteness_score(word)
        freq_score = scorer.get_frequency_fallback(word)

        # 어느 방법이 사용되었는지 표시
        method = "Dataset" if conc_score is not None else "Frequency"

        # Concreteness 원본 점수 (1~5)
        conc_str = f"{conc_score:.2f}" if conc_score is not None else "N/A"

        # Word frequency
        freq = word_frequency(word, 'en')
        freq_str = f"{freq:.2e}" if freq > 0 else "N/A"

        print(f"{word:15s}: {score:.3f}  [{method:9s}] "
              f"(Conc: {conc_str:>5s}, "
              f"Fallback: {freq_score:.3f}, "
              f"freq_val: {freq_str})")

    print(f"\n캐시 크기: {len(scorer.cache)} 단어")
    print(f"Dataset 커버리지: {sum(1 for w in test_words if scorer.get_concreteness_score(w) is not None)}/{len(test_words)}")
