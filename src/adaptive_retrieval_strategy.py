"""
Adaptive Retrieval Strategy with CLIP Attention-based Query Analysis
Dynamically decide between global vs focused search and reconstruct query based on important tokens
"""

import spacy
import torch
import numpy as np
from transformers import CLIPTextModel, CLIPTokenizerFast
from typing import Dict, Tuple, List, Optional
import sys
import os

# Import specificity score system (based on Brysbaert Concreteness Dataset)
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
from specificity_scores_auto_b import get_specificity_score


class CLIPAttentionAnalyzer:
    """Analyze CLIP attention scores to calculate token importance"""
    
    def __init__(
        self, 
        model_name: str = "openai/clip-vit-large-patch14-336",
        top_layers: int = 4,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.top_layers = top_layers
        self.device = device
        
        # Load CLIP text model
        print(f"Loading CLIP text model for attention analysis: {model_name}...")
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(
            model_name
        ).eval().to(device)

        # Load spaCy
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model 'en_core_web_sm'...")
            import subprocess
            subprocess.run(["python3", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")
        
        print("CLIP attention analyzer initialized!")
    
    def clip_token_weights_for_spacy(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> Dict[int, float]:
        """
        Calculate per-token weights for spaCy tokens based on CLIP attention

        Args:
            text: Original text string
            doc: spaCy nlp(text) result (auto-generated if None)

        Returns:
            w = {spaCy_token_index: normalized_weight}
        """
        if doc is None:
            doc = self.nlp(text)
        
        # CLIP tokenization
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            padding=False,
            truncation=True,
        )
        
        input_ids = enc["input_ids"].to(self.device)
        offsets = enc["offset_mapping"][0].tolist()  # [(start, end), ...]
        sp_mask = enc["special_tokens_mask"][0].bool()  # True for [CLS]/[SEP]/PAD

        # Compute CLIP attention
        with torch.no_grad():
            out = self.text_model(
                input_ids=input_ids,
                attention_mask=enc["attention_mask"].to(self.device),
                output_attentions=True,
                return_dict=True,
            )
        
        # Average attention from top layers
        atts = torch.stack(out.attentions)  # [L, B, H, T, T]
        L = atts.shape[0]
        use = atts[max(0, L - self.top_layers):]  # Top top_layers
        attn_mean = use.mean(dim=(0, 2))  # mean over layers & heads → [B, T, T]
        tok_mass = attn_mean.sum(dim=-1)[0]  # sum over dest tokens → [T]

        # Remove special tokens
        tok_mass = tok_mass.masked_fill(sp_mask.to(self.device), 0.0)
        tok_mass = tok_mass.float().cpu().numpy()
        
        # Align subwords → spaCy tokens (weighted sum by character offset overlap)
        w = {t.i: 0.0 for t in doc}
        for sw_idx, (s, e) in enumerate(offsets):
            if sp_mask[sw_idx] or e <= s:  # Skip special tokens/empty offsets
                continue
            sw_len = e - s
            sw_weight = float(tok_mass[sw_idx])
            if sw_weight == 0.0:
                continue

            # Calculate overlap with all spaCy tokens
            for t in doc:
                t_s = t.idx
                t_e = t.idx + len(t.text)
                overlap = max(0, min(t_e, e) - max(t_s, s))
                if overlap > 0:
                    w[t.i] += sw_weight * (overlap / sw_len)  # Distribute proportionally by length

        # Normalize
        total = sum(w.values())
        if total <= 1e-9:
            # Uniform weight for content tokens only
            content_ids = [t.i for t in doc if t.pos_ not in ["PUNCT", "SPACE"]]
            for i in content_ids:
                w[i] = 1.0 / max(1, len(content_ids))
        else:
            for i in w:
                w[i] /= total

        return w
    
    def clip_token_weights_for_spacy_batch(
        self,
        texts: List[str],
        docs: List[spacy.tokens.Doc]
    ) -> List[Dict[int, float]]:
        """
        Calculate CLIP attention-based token weights for multiple texts in batch (GPU efficient!)

        Args:
            texts: List of original text strings
            docs: List of spaCy documents (corresponding to each text)

        Returns:
            List of {spaCy_token_index: normalized_weight} dicts
        """
        if not texts:
            return []
        
        # CLIP tokenization (batch)
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            padding=True,  # Padding required for batch processing
            truncation=True,
        )
        
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        
        # Compute CLIP attention (batch all at once!)
        with torch.no_grad():
            out = self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
            )

        # Average attention from top layers
        atts = torch.stack(out.attentions)  # [L, B, H, T, T]
        L, B = atts.shape[0], atts.shape[1]
        use = atts[max(0, L - self.top_layers):]  # Top top_layers
        attn_mean = use.mean(dim=(0, 2))  # mean over layers & heads → [B, T, T]
        tok_mass = attn_mean.sum(dim=-1)  # sum over dest tokens → [B, T]

        # Process each sample
        results = []
        for batch_idx, (text, doc) in enumerate(zip(texts, docs)):
            offsets = enc["offset_mapping"][batch_idx].tolist()
            sp_mask = enc["special_tokens_mask"][batch_idx].bool()

            # Remove special tokens
            curr_tok_mass = tok_mass[batch_idx].masked_fill(sp_mask.to(self.device), 0.0)
            curr_tok_mass = curr_tok_mass.float().cpu().numpy()

            # Align subwords → spaCy tokens
            w = {t.i: 0.0 for t in doc}
            for sw_idx, (s, e) in enumerate(offsets):
                if sp_mask[sw_idx] or e <= s:
                    continue
                sw_len = e - s
                sw_weight = float(curr_tok_mass[sw_idx])
                if sw_weight == 0.0:
                    continue
                
                # Calculate overlap with all spaCy tokens
                for t in doc:
                    t_s = t.idx
                    t_e = t.idx + len(t.text)
                    overlap = max(0, min(t_e, e) - max(t_s, s))
                    if overlap > 0:
                        w[t.i] += sw_weight * (overlap / sw_len)

            # Normalize
            total = sum(w.values())
            if total <= 1e-9:
                content_ids = [t.i for t in doc if t.pos_ not in ["PUNCT", "SPACE"]]
                for i in content_ids:
                    w[i] = 1.0 / max(1, len(content_ids))
            else:
                for i in w:
                    w[i] /= total
            
            results.append(w)
        
        return results
    
    def analyze_query_complexity(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> Dict[str, float]:
        """
        Analyze query complexity to calculate metrics for determining search strategy

        Returns:
            {
                'attention_entropy': float,  # Entropy of attention distribution (higher = more dispersed)
                'max_attention': float,      # Maximum attention value
                'top3_concentration': float, # Concentration in top 3 tokens
                'content_token_ratio': float # Ratio of content tokens
            }
        """
        if doc is None:
            doc = self.nlp(text)
        
        weights = self.clip_token_weights_for_spacy(text, doc)

        # Extract content tokens only
        content_tokens = [
            (t.i, t) for t in doc
            if t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]
        ]
        
        if not content_tokens:
            return {
                'attention_entropy': 0.0,
                'max_attention': 0.0,
                'top3_concentration': 0.0,
                'content_token_ratio': 0.0
            }
        
        content_weights = [weights[t_i] for t_i, _ in content_tokens]

        # Calculate attention entropy
        entropy = -sum(w * np.log(w + 1e-10) for w in content_weights if w > 1e-10)

        # Top 3 token concentration
        sorted_weights = sorted(content_weights, reverse=True)
        top3_concentration = sum(sorted_weights[:3])
        
        return {
            'attention_entropy': float(entropy),
            'max_attention': float(max(content_weights)),
            'top3_concentration': float(top3_concentration),
            'content_token_ratio': len(content_tokens) / max(1, len(doc))
        }


class AdaptiveRetrievalStrategy:
    """
    ACE-based dynamic search strategy decision and weight application

    ACE (Retrieval-Informed Next-token Detection):
    Evaluate each token with a comprehensive score combining uncertainty, significance, and semantics
    """
    
    def __init__(
        self,
        attention_analyzer: CLIPAttentionAnalyzer,
        # ACE paper-style single parameter
        ace_threshold: float = 0.045,  # θ: ACE threshold (strategy decision + token selection) - Option B + Fine-tuned
        max_key_tokens: int = 5,  # Maximum number of keywords (practical safety limit)
    ):
        self.analyzer = attention_analyzer
        self.ace_threshold = ace_threshold
        self.max_key_tokens = max_key_tokens
    
    def compute_ace_scores(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> Dict[int, Dict[str, float]]:
        """
        Calculate comprehensive score for each token using ACE method (paper-style)

        SACE(ti) = Hi × amax(i) × si

        where:
        - Hi: Token uncertainty (entropy, paper-style)
        - amax(i): Token significance (attention weight)
        - si: Token semantic contribution (0 or 1, stopwords filter)

        Returns:
            {token_idx: {'ace_score', 'entropy', 'attention', 'semantic'}}
        """
        if doc is None:
            doc = self.analyzer.nlp(text)
        
        weights = self.analyzer.clip_token_weights_for_spacy(text, doc)

        # Use spaCy's stopwords
        from spacy.lang.en.stop_words import STOP_WORDS

        token_scores = {}

        for t in doc:
            # Semantic contribution (si) - integrate specificity score
            # Content tokens only (exclude prepositions - too general and interfere)
            is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]
            base_si = 1.0 if is_content else 0.0

            # Apply specificity score (0.5 ~ 2.0, based on Concreteness Dataset)
            specificity_multiplier = get_specificity_score(t.text)
            si = base_si * specificity_multiplier

            # Attention weight (amax(i))
            # Use CLIP attention weight as significance
            amax_i = weights.get(t.i, 0.0)

            # Calculate entropy (uncertainty, Hi)
            w = min(0.9999, max(0.0001, amax_i))  # Numerical stability
            Hi = -(w * np.log(w) + (1-w) * np.log(1-w))

            # ACE comprehensive score (paper-style: Hi × amax × si) - includes specificity score
            ace_score = Hi * amax_i * si
            
            token_scores[t.i] = {
                'ace_score': float(ace_score),
                'entropy': float(Hi),
                'attention': float(amax_i),
                'semantic': float(si),
                'specificity': float(specificity_multiplier),
                'token_text': t.text,
                'pos': t.pos_
            }
        
        return token_scores
    
    def extract_key_tokens(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> List[Tuple[str, float, str, int, Tuple[int, int]]]:
        """
        Extract important tokens with ACE score >= θ (includes spaCy index and char offset)

        Returns:
            [(token_text, ace_score, pos_tag, spacy_idx, (char_start, char_end)), ...]
            sorted by ACE score (descending)
        """
        if doc is None:
            doc = self.analyzer.nlp(text)
        
        # Calculate ACE scores
        token_scores = self.compute_ace_scores(text, doc)

        # Select tokens with ACE score >= θ (paper-style: use same threshold)
        key_tokens = []
        for idx, score_info in token_scores.items():
            if score_info['ace_score'] >= self.ace_threshold:
                # Add spaCy token index and char offset
                token = doc[idx]
                key_tokens.append((
                    score_info['token_text'],
                    score_info['ace_score'],
                    score_info['pos'],
                    idx,  # spaCy token index
                    (token.idx, token.idx + len(token.text))  # char offset (start, end)
                ))

        # Sort by ACE score (descending)
        key_tokens.sort(key=lambda x: x[1], reverse=True)

        # Dynamic limit: half of query length, maximum max_key_tokens
        total_tokens = len(doc)
        dynamic_limit = min(self.max_key_tokens, max(1, total_tokens // 2))
        
        return key_tokens[:dynamic_limit]
    
    def process_query(
        self,
        text: str,
        verbose: bool = False
    ) -> Dict:
        """
        ACE-based query analysis and strategy decision

        1. Calculate ACE score for each token: S(ti) = Hi × amax(i) × si
        2. Use weighted strategy if max ACE score exceeds threshold
        3. Return important tokens (tokens with high ACE scores)

        Returns:
            {
                'original_query': str,
                'strategy': str,  # "weighted" or "global" (determined by ACE score)
                'reconstructed_query': str,  # Original text preserved
                'key_tokens': List[Tuple],  # (token, ace_score, pos)
                'metrics': Dict,
                'max_ace_score': float,  # Maximum ACE score
                'mean_ace_score': float  # Mean ACE score
            }
        """
        doc = self.analyzer.nlp(text)

        # Calculate ACE scores
        token_scores = self.compute_ace_scores(text, doc)

        # Extract important tokens (based on ACE scores)
        key_tokens = self.extract_key_tokens(text, doc)

        # Determine strategy based on ACE scores
        # Use weighted strategy if max ACE score exceeds threshold
        ace_scores = [s['ace_score'] for s in token_scores.values() if s['ace_score'] > 0]
        
        if ace_scores:
            max_ace_score = max(ace_scores)
            mean_ace_score = np.mean(ace_scores)
        else:
            max_ace_score = 0.0
            mean_ace_score = 0.0
        
        # Strategy decision: any-token trigger (paper-style simple gating)
        # If max_ace_score >= threshold, use weighted; otherwise, global
        actual_strategy = "weighted" if (max_ace_score >= self.ace_threshold) else "global"

        # Fallback: if decided as weighted but key_tokens is empty, add 1 token with max ACE score
        if actual_strategy == "weighted" and len(key_tokens) == 0:
            # Find token with max ace_score from token_scores
            max_token_idx = max(token_scores.items(), key=lambda x: x[1]['ace_score'])[0]
            max_token_info = token_scores[max_token_idx]
            token = doc[max_token_idx]
            key_tokens = [(
                max_token_info['token_text'],
                max_token_info['ace_score'],
                max_token_info['pos'],
                max_token_idx,
                (token.idx, token.idx + len(token.text))
            )]
        
        result = {
            'original_query': text,
            'strategy': actual_strategy,
            'reconstructed_query': text,  # Preserve original text
            'key_tokens': key_tokens,
            'max_ace_score': float(max_ace_score),
            'mean_ace_score': float(mean_ace_score),
            'ace_threshold': self.ace_threshold
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Original Query: {text}")
            print(f"\nACE Analysis:")
            print(f"  Max ACE Score:  {max_ace_score:.6f}")
            print(f"  Mean ACE Score: {mean_ace_score:.6f}")
            print(f"  Threshold:       {self.ace_threshold:.6f}")
            print(f"  Strategy: {actual_strategy.upper()} ({'Threshold exceeded' if actual_strategy == 'weighted' else 'Below threshold'})")
            
            if key_tokens:
                print(f"\nKey Tokens ({len(key_tokens)} tokens, by ACE score):")
                for token, ace_score, pos, spacy_idx, (char_start, char_end) in key_tokens:
                    # Find detailed information for this token
                    for idx, score_info in token_scores.items():
                        if score_info['token_text'] == token and idx == spacy_idx:
                            print(f"  - {token:15s} | ACE={ace_score:.6f} | H={score_info['entropy']:.3f} × a={score_info['attention']:.3f} × s={score_info['semantic']:.2f} (spec={score_info['specificity']:.1f}) | {pos} | idx={spacy_idx} | chars=[{char_start}:{char_end}]")
                            break
            else:
                print(f"\nKey Tokens: (none)")
            print(f"{'='*60}\n")
        
        return result
    
    def process_queries_batch(
        self,
        texts: List[str],
        verbose: bool = False
    ) -> List[Dict]:
        """
        ACE-based batch query analysis and strategy decision

        Args:
            texts: List of query texts
            verbose: Whether to output detailed information

        Returns:
            List of analysis results for each query
        """
        results = []

        # Tokenize in batch using SpaCy pipe
        docs = list(self.analyzer.nlp.pipe(texts, batch_size=len(texts)))

        for text, doc in zip(texts, docs):
            # Calculate ACE scores
            token_scores = self.compute_ace_scores(text, doc)

            # Extract important tokens (based on ACE scores)
            key_tokens = self.extract_key_tokens(text, doc)

            # Determine strategy based on ACE scores
            ace_scores = [s['ace_score'] for s in token_scores.values() if s['ace_score'] > 0]
            
            if ace_scores:
                max_ace_score = max(ace_scores)
                mean_ace_score = np.mean(ace_scores)
            else:
                max_ace_score = 0.0
                mean_ace_score = 0.0
            
            # Strategy decision: any-token trigger
            actual_strategy = "weighted" if (max_ace_score >= self.ace_threshold) else "global"

            # Fallback: if decided as weighted but key_tokens is empty, add 1 token with max ACE score
            if actual_strategy == "weighted" and len(key_tokens) == 0:
                max_token_idx = max(token_scores.items(), key=lambda x: x[1]['ace_score'])[0]
                max_token_info = token_scores[max_token_idx]
                token = doc[max_token_idx]
                key_tokens = [(
                    max_token_info['token_text'],
                    max_token_info['ace_score'],
                    max_token_info['pos'],
                    max_token_idx,
                    (token.idx, token.idx + len(token.text))
                )]
            
            result = {
                'original_query': text,
                'strategy': actual_strategy,
                'reconstructed_query': text,
                'key_tokens': key_tokens,
                'max_ace_score': float(max_ace_score),
                'mean_ace_score': float(mean_ace_score),
                'ace_threshold': self.ace_threshold
            }
            
            results.append(result)
        
        return results


def create_adaptive_retrieval_strategy(
    clip_model_name: str = "openai/clip-vit-large-patch14-336",
    device: str = "cuda",
    ace_threshold: float = 0.005,
    max_key_tokens: int = 5,
) -> AdaptiveRetrievalStrategy:
    """
    Create ACE-based Adaptive Retrieval Strategy instance (paper-style)

    Args:
        clip_model_name: CLIP model name
        device: Device
        ace_threshold: θ (ACE threshold, used for strategy decision + token selection)
        max_key_tokens: Maximum number of keywords (practical safety limit)

    Note:
        SACE(ti) = Hi × amax(i) × si (paper-style, fixed)
    """
    analyzer = CLIPAttentionAnalyzer(
        model_name=clip_model_name,
        top_layers=1,  # Use only the last layer
        device=device
    )
    
    strategy = AdaptiveRetrievalStrategy(
        attention_analyzer=analyzer,
        ace_threshold=ace_threshold,
        max_key_tokens=max_key_tokens,
    )

    return strategy
