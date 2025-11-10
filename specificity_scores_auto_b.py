"""
Option B: Brysbaert Concreteness Dataset-based concreteness score system
- Human-evaluated concreteness scores (1-5) for 40,000+ English words
- High-reliability data averaged from 4,000+ participant ratings
"""

import pandas as pd
from typing import Dict
from wordfreq import word_frequency
import os


class ConcretenessDatasetScorer:
    """Brysbaert et al. (2014) Concreteness Dataset-based concreteness score"""

    def __init__(self, dataset_path: str = "Concreteness_ratings_Brysbaert_et_al_BRM.txt"):
        """
        Args:
            dataset_path: Path to Concreteness ratings file
        """
        self.cache: Dict[str, float] = {}
        self.concreteness: Dict[str, float] = {}
        self.dataset_loaded = False

        # Load dataset
        if os.path.exists(dataset_path):
            self._load_dataset(dataset_path)
        else:
            print(f"Warning: Concreteness dataset not found at {dataset_path}")
            print("Falling back to word frequency method")

    def _load_dataset(self, path: str):
        """Load Concreteness dataset"""
        try:
            # Load as TSV format
            df = pd.read_csv(path, sep='\t', encoding='utf-8')

            # Use Word and Conc.M (concreteness mean) columns
            if 'Word' not in df.columns or 'Conc.M' not in df.columns:
                print(f"Warning: Invalid dataset format")
                return

            # Create dictionary with lowercase conversion
            self.concreteness = dict(zip(
                df['Word'].str.lower(),
                df['Conc.M']
            ))

            self.dataset_loaded = True
            print(f"Loaded {len(self.concreteness)} concreteness ratings from dataset")

            # Display statistics
            conc_values = list(self.concreteness.values())
            print(f"  Mean: {sum(conc_values)/len(conc_values):.2f}")
            print(f"  Min: {min(conc_values):.2f}, Max: {max(conc_values):.2f}")
            print(f"  Median: {sorted(conc_values)[len(conc_values)//2]:.2f}")

        except Exception as e:
            print(f"Error loading concreteness dataset: {e}")
            self.dataset_loaded = False

    def get_concreteness_score(self, word: str) -> float:
        """
        Look up score from Concreteness dataset

        Concreteness score (1-5):
        - 1.0: Very abstract (idea, freedom, love)
        - 2.5: Medium (situation, problem, time)
        - 4.0: Concrete (car, house, table)
        - 5.0: Very concrete (motorcycle, banana, helmet)

        Returns:
            None if not found, else concreteness score (1-5)
        """
        if not self.dataset_loaded:
            return None

        word_lower = word.lower()
        return self.concreteness.get(word_lower, None)

    def get_frequency_fallback(self, word: str) -> float:
        """
        Word frequency-based fallback (when not in dataset)

        Returns:
            Concreteness score in range 0.5-2.0
        """
        word_lower = word.lower()
        freq = word_frequency(word_lower, 'en')

        if freq == 0:
            return 1.0

        import math
        log_freq = math.log10(freq)

        # Map log_freq to 0.5-2.0 range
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
        Calculate concreteness score

        Args:
            word: Word
            pos: POS tag (optional, currently unused)

        Returns:
            Concreteness score in range 0.5-2.0
        """
        # Check cache
        if word in self.cache:
            return self.cache[word]

        score = 1.0  # Default value

        # 1. Concreteness dataset priority
        conc_score = self.get_concreteness_score(word)

        if conc_score is not None:
            # Convert Concreteness (1-5) to Specificity (0.5-2.0)
            # 1.0 -> 0.5 (very abstract)
            # 3.0 -> 1.25 (medium)
            # 5.0 -> 2.0 (very concrete)
            score = 0.5 + (conc_score - 1.0) * 0.375
        else:
            # 2. Frequency fallback if not in dataset
            score = self.get_frequency_fallback(word)

        # Store in cache
        self.cache[word] = score
        return score

    def get_scores_batch(self, words: list) -> Dict[str, float]:
        """Calculate scores for multiple words in batch"""
        return {word: self.get_score(word) for word in words}

    def get_stats(self):
        """Display statistics"""
        print(f"Dataset loaded: {self.dataset_loaded}")
        print(f"Total words in dataset: {len(self.concreteness)}")
        print(f"Cache size: {len(self.cache)}")


# Global instance
_SCORER_B = ConcretenessDatasetScorer()


def get_specificity_score(word: str, pos: str = None) -> float:
    """
    Compatibility function (same interface as existing code)

    Args:
        word: Word
        pos: POS tag (currently unused, for compatibility)

    Returns:
        Concreteness score in range 0.5-2.0
    """
    return _SCORER_B.get_score(word, pos)
