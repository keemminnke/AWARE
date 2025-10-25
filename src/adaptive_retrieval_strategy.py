"""
Adaptive Retrieval Strategy with CLIP Attention-based Query Analysis
동적으로 전역 vs 집중 검색을 결정하고, 중요 토큰 기반 쿼리 재구성
"""

import spacy
import torch
import numpy as np
from transformers import CLIPTextModel, CLIPTokenizerFast
from typing import Dict, Tuple, List, Optional
import sys
import os

# 구체성 점수 시스템 import (Brysbaert Concreteness Dataset 기반)
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
from specificity_scores_auto_b import get_specificity_score


class CLIPAttentionAnalyzer:
    """CLIP attention score를 분석하여 토큰별 중요도 계산"""
    
    def __init__(
        self, 
        model_name: str = "openai/clip-vit-large-patch14-336",
        top_layers: int = 4,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.top_layers = top_layers
        self.device = device
        
        # CLIP 텍스트 모델 로드
        print(f"Loading CLIP text model for attention analysis: {model_name}...")
        self.tokenizer = CLIPTokenizerFast.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(
            model_name, 
            attn_implementation="eager"  # SDPA는 output_attentions를 지원하지 않음
        ).eval().to(device)
        
        # spaCy 로드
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
        CLIP attention을 기반으로 spaCy 토큰별 가중치 계산
        
        Args:
            text: 원문 문자열
            doc: spaCy nlp(text) 결과 (None이면 자동 생성)
            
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
        
        # CLIP attention 계산
        with torch.no_grad():
            out = self.text_model(
                input_ids=input_ids,
                attention_mask=enc["attention_mask"].to(self.device),
                output_attentions=True,
                return_dict=True,
            )
        
        # 상위 레이어 attention 평균
        atts = torch.stack(out.attentions)  # [L, B, H, T, T]
        L = atts.shape[0]
        use = atts[max(0, L - self.top_layers):]  # 상위 top_layers
        attn_mean = use.mean(dim=(0, 2))  # mean over layers & heads → [B, T, T]
        tok_mass = attn_mean.sum(dim=-1)[0]  # sum over dest tokens → [T]
        
        # 특수토큰 제거
        tok_mass = tok_mass.masked_fill(sp_mask.to(self.device), 0.0)
        tok_mass = tok_mass.float().cpu().numpy()
        
        # subword → spaCy 토큰 정렬 (문자 오프셋 겹침 비율로 가중 합)
        w = {t.i: 0.0 for t in doc}
        for sw_idx, (s, e) in enumerate(offsets):
            if sp_mask[sw_idx] or e <= s:  # 특수토큰/빈 오프셋 스킵
                continue
            sw_len = e - s
            sw_weight = float(tok_mass[sw_idx])
            if sw_weight == 0.0:
                continue
            
            # 모든 spaCy 토큰과 겹침 계산
            for t in doc:
                t_s = t.idx
                t_e = t.idx + len(t.text)
                overlap = max(0, min(t_e, e) - max(t_s, s))
                if overlap > 0:
                    w[t.i] += sw_weight * (overlap / sw_len)  # 길이 비례 분배
        
        # 정규화
        total = sum(w.values())
        if total <= 1e-9:
            # 콘텐츠 토큰만 균등 가중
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
        여러 텍스트의 CLIP attention 기반 토큰 가중치를 배치로 계산 (GPU 효율!)
        
        Args:
            texts: 원문 문자열 리스트
            docs: spaCy 문서 리스트 (각 텍스트에 대응)
            
        Returns:
            List of {spaCy_token_index: normalized_weight} dicts
        """
        if not texts:
            return []
        
        # CLIP tokenization (배치)
        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            padding=True,  # 배치 처리 위해 padding 필요
            truncation=True,
        )
        
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        
        # CLIP attention 계산 (배치로 한번에!)
        with torch.no_grad():
            out = self.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
            )
        
        # 상위 레이어 attention 평균
        atts = torch.stack(out.attentions)  # [L, B, H, T, T]
        L, B = atts.shape[0], atts.shape[1]
        use = atts[max(0, L - self.top_layers):]  # 상위 top_layers
        attn_mean = use.mean(dim=(0, 2))  # mean over layers & heads → [B, T, T]
        tok_mass = attn_mean.sum(dim=-1)  # sum over dest tokens → [B, T]
        
        # 각 샘플별로 처리
        results = []
        for batch_idx, (text, doc) in enumerate(zip(texts, docs)):
            offsets = enc["offset_mapping"][batch_idx].tolist()
            sp_mask = enc["special_tokens_mask"][batch_idx].bool()
            
            # 특수토큰 제거
            curr_tok_mass = tok_mass[batch_idx].masked_fill(sp_mask.to(self.device), 0.0)
            curr_tok_mass = curr_tok_mass.float().cpu().numpy()
            
            # subword → spaCy 토큰 정렬
            w = {t.i: 0.0 for t in doc}
            for sw_idx, (s, e) in enumerate(offsets):
                if sp_mask[sw_idx] or e <= s:
                    continue
                sw_len = e - s
                sw_weight = float(curr_tok_mass[sw_idx])
                if sw_weight == 0.0:
                    continue
                
                # 모든 spaCy 토큰과 겹침 계산
                for t in doc:
                    t_s = t.idx
                    t_e = t.idx + len(t.text)
                    overlap = max(0, min(t_e, e) - max(t_s, s))
                    if overlap > 0:
                        w[t.i] += sw_weight * (overlap / sw_len)
            
            # 정규화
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
        쿼리의 복잡도를 분석하여 검색 전략 결정을 위한 지표 계산
        
        Returns:
            {
                'attention_entropy': float,  # attention 분포의 엔트로피 (높을수록 분산됨)
                'max_attention': float,      # 최대 attention 값
                'top3_concentration': float, # 상위 3개 토큰 집중도
                'content_token_ratio': float # 콘텐츠 토큰 비율
            }
        """
        if doc is None:
            doc = self.nlp(text)
        
        weights = self.clip_token_weights_for_spacy(text, doc)
        
        # 콘텐츠 토큰만 추출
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
        
        # Attention entropy 계산
        entropy = -sum(w * np.log(w + 1e-10) for w in content_weights if w > 1e-10)
        
        # 상위 3개 토큰 집중도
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
    RIND 기반 동적 검색 전략 결정 및 가중치 적용
    
    RIND (Retrieval-Informed Next-token Detection):
    각 토큰에 대해 uncertainty, significance, semantics를 결합한 종합 점수로 평가
    """
    
    def __init__(
        self,
        attention_analyzer: CLIPAttentionAnalyzer,
        # RIND 논문식 단일 파라미터
        rind_threshold: float = 0.045,  # θ: RIND 임계값 (전략 결정 + 토큰 선택) - Option B + Fine-tuned
        max_key_tokens: int = 5,  # 최대 키워드 개수 (실용적 안전장치)
    ):
        self.analyzer = attention_analyzer
        self.rind_threshold = rind_threshold
        self.max_key_tokens = max_key_tokens
    
    def compute_rind_scores(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> Dict[int, Dict[str, float]]:
        """
        RIND 방식으로 각 토큰의 종합 점수 계산 (논문식)
        
        SRIND(ti) = Hi × amax(i) × si
        
        where:
        - Hi: 토큰의 uncertainty (entropy, 논문식)
        - amax(i): 토큰의 significance (attention weight)
        - si: 토큰의 semantic contribution (0 or 1, stopwords 필터)
        
        Returns:
            {token_idx: {'rind_score', 'entropy', 'attention', 'semantic'}}
        """
        if doc is None:
            doc = self.analyzer.nlp(text)
        
        weights = self.analyzer.clip_token_weights_for_spacy(text, doc)
        
        # spaCy의 stopwords 사용
        from spacy.lang.en.stop_words import STOP_WORDS
        
        token_scores = {}
        
        for t in doc:
            # Semantic contribution (si) - 구체성 점수 통합
            # 콘텐츠 토큰만 (전치사 제거 - 너무 일반적이어서 방해됨)
            is_content = t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]
            base_si = 1.0 if is_content else 0.0
            
            # 구체성 점수 적용 (0.5 ~ 2.0, Concreteness Dataset 기반)
            specificity_multiplier = get_specificity_score(t.text)
            si = base_si * specificity_multiplier
            
            # Attention weight (amax(i))
            # CLIP attention weight를 significance로 사용
            amax_i = weights.get(t.i, 0.0)
            
            # Entropy 계산 (uncertainty, Hi)
            w = min(0.9999, max(0.0001, amax_i))  # 수치 안정성
            Hi = -(w * np.log(w) + (1-w) * np.log(1-w))
            
            # RIND 종합 점수 (논문식: Hi × amax × si) - 구체성 점수 포함
            rind_score = Hi * amax_i * si
            
            token_scores[t.i] = {
                'rind_score': float(rind_score),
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
        RIND 점수가 θ 이상인 중요 토큰 추출 (spaCy 인덱스 및 char offset 포함)
        
        Returns:
            [(token_text, rind_score, pos_tag, spacy_idx, (char_start, char_end)), ...] 
            sorted by RIND score (descending)
        """
        if doc is None:
            doc = self.analyzer.nlp(text)
        
        # RIND 점수 계산
        token_scores = self.compute_rind_scores(text, doc)
        
        # θ 이상인 토큰만 선택 (논문식: 동일한 임계값 사용)
        key_tokens = []
        for idx, score_info in token_scores.items():
            if score_info['rind_score'] >= self.rind_threshold:
                # spaCy 토큰 인덱스와 char offset 추가
                token = doc[idx]
                key_tokens.append((
                    score_info['token_text'],
                    score_info['rind_score'],
                    score_info['pos'],
                    idx,  # spaCy 토큰 인덱스
                    (token.idx, token.idx + len(token.text))  # char offset (start, end)
                ))
        
        # RIND 점수 내림차순 정렬
        key_tokens.sort(key=lambda x: x[1], reverse=True)
        
        # 동적 제한: 쿼리 길이의 절반, 최대 max_key_tokens
        total_tokens = len(doc)
        dynamic_limit = min(self.max_key_tokens, max(1, total_tokens // 2))
        
        return key_tokens[:dynamic_limit]
    
    def process_query(
        self,
        text: str,
        verbose: bool = False
    ) -> Dict:
        """
        RIND 기반 쿼리 분석 및 전략 결정
        
        1. 각 토큰의 RIND 점수 계산: S(ti) = Hi × amax(i) × si
        2. 최대 RIND 점수가 임계값을 넘으면 weighted 전략 사용
        3. 중요 토큰(RIND 점수 높은 토큰) 반환
        
        Returns:
            {
                'original_query': str,
                'strategy': str,  # "weighted" or "global" (RIND 점수로 결정)
                'reconstructed_query': str,  # 원문 유지
                'key_tokens': List[Tuple],  # (token, rind_score, pos)
                'metrics': Dict,
                'max_rind_score': float,  # 최대 RIND 점수
                'mean_rind_score': float  # 평균 RIND 점수
            }
        """
        doc = self.analyzer.nlp(text)
        
        # RIND 점수 계산
        token_scores = self.compute_rind_scores(text, doc)
        
        # 중요 토큰 추출 (RIND 점수 기반)
        key_tokens = self.extract_key_tokens(text, doc)
        
        # RIND 점수로 전략 결정
        # 최대 RIND 점수가 임계값을 넘으면 weighted 전략 사용
        rind_scores = [s['rind_score'] for s in token_scores.values() if s['rind_score'] > 0]
        
        if rind_scores:
            max_rind_score = max(rind_scores)
            mean_rind_score = np.mean(rind_scores)
        else:
            max_rind_score = 0.0
            mean_rind_score = 0.0
        
        # 전략 결정: any-token trigger (논문식 단순 게이팅)
        # max_rind_score >= threshold이면 weighted, 아니면 global
        actual_strategy = "weighted" if (max_rind_score >= self.rind_threshold) else "global"
        
        # 폴백: weighted로 결정됐는데 key_tokens가 비어있으면 최대 RIND 점수 토큰 1개 추가
        if actual_strategy == "weighted" and len(key_tokens) == 0:
            # token_scores에서 rind_score 최대 토큰 찾기
            max_token_idx = max(token_scores.items(), key=lambda x: x[1]['rind_score'])[0]
            max_token_info = token_scores[max_token_idx]
            token = doc[max_token_idx]
            key_tokens = [(
                max_token_info['token_text'],
                max_token_info['rind_score'],
                max_token_info['pos'],
                max_token_idx,
                (token.idx, token.idx + len(token.text))
            )]
        
        result = {
            'original_query': text,
            'strategy': actual_strategy,
            'reconstructed_query': text,  # 원문 유지
            'key_tokens': key_tokens,
            'max_rind_score': float(max_rind_score),
            'mean_rind_score': float(mean_rind_score),
            'rind_threshold': self.rind_threshold
        }
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Original Query: {text}")
            print(f"\nRIND Analysis:")
            print(f"  Max RIND Score:  {max_rind_score:.6f}")
            print(f"  Mean RIND Score: {mean_rind_score:.6f}")
            print(f"  Threshold:       {self.rind_threshold:.6f}")
            print(f"  Strategy: {actual_strategy.upper()} ({'Threshold exceeded' if actual_strategy == 'weighted' else 'Below threshold'})")
            
            if key_tokens:
                print(f"\nKey Tokens ({len(key_tokens)}개, by RIND score):")
                for token, rind_score, pos, spacy_idx, (char_start, char_end) in key_tokens:
                    # 해당 토큰의 상세 정보 찾기
                    for idx, score_info in token_scores.items():
                        if score_info['token_text'] == token and idx == spacy_idx:
                            print(f"  - {token:15s} | RIND={rind_score:.6f} | H={score_info['entropy']:.3f} × a={score_info['attention']:.3f} × s={score_info['semantic']:.2f} (spec={score_info['specificity']:.1f}) | {pos} | idx={spacy_idx} | chars=[{char_start}:{char_end}]")
                            break
            else:
                print(f"\nKey Tokens: (없음)")
            print(f"{'='*60}\n")
        
        return result
    
    def process_queries_batch(
        self,
        texts: List[str],
        verbose: bool = False
    ) -> List[Dict]:
        """
        RIND 기반 쿼리 배치 분석 및 전략 결정
        
        Args:
            texts: 쿼리 텍스트 리스트
            verbose: 상세 출력 여부
            
        Returns:
            각 쿼리의 분석 결과 리스트
        """
        results = []
        
        # SpaCy pipe를 사용해 배치로 토큰화
        docs = list(self.analyzer.nlp.pipe(texts, batch_size=len(texts)))
        
        for text, doc in zip(texts, docs):
            # RIND 점수 계산
            token_scores = self.compute_rind_scores(text, doc)
            
            # 중요 토큰 추출 (RIND 점수 기반)
            key_tokens = self.extract_key_tokens(text, doc)
            
            # RIND 점수로 전략 결정
            rind_scores = [s['rind_score'] for s in token_scores.values() if s['rind_score'] > 0]
            
            if rind_scores:
                max_rind_score = max(rind_scores)
                mean_rind_score = np.mean(rind_scores)
            else:
                max_rind_score = 0.0
                mean_rind_score = 0.0
            
            # 전략 결정: any-token trigger
            actual_strategy = "weighted" if (max_rind_score >= self.rind_threshold) else "global"
            
            # 폴백: weighted로 결정됐는데 key_tokens가 비어있으면 최대 RIND 점수 토큰 1개 추가
            if actual_strategy == "weighted" and len(key_tokens) == 0:
                max_token_idx = max(token_scores.items(), key=lambda x: x[1]['rind_score'])[0]
                max_token_info = token_scores[max_token_idx]
                token = doc[max_token_idx]
                key_tokens = [(
                    max_token_info['token_text'],
                    max_token_info['rind_score'],
                    max_token_info['pos'],
                    max_token_idx,
                    (token.idx, token.idx + len(token.text))
                )]
            
            result = {
                'original_query': text,
                'strategy': actual_strategy,
                'reconstructed_query': text,
                'key_tokens': key_tokens,
                'max_rind_score': float(max_rind_score),
                'mean_rind_score': float(mean_rind_score),
                'rind_threshold': self.rind_threshold
            }
            
            results.append(result)
        
        return results


def create_adaptive_retrieval_strategy(
    clip_model_name: str = "openai/clip-vit-large-patch14-336",
    device: str = "cuda",
    rind_threshold: float = 0.005,
    max_key_tokens: int = 5,
) -> AdaptiveRetrievalStrategy:
    """
    RIND 기반 Adaptive Retrieval Strategy 인스턴스 생성 (논문식)
    
    Args:
        clip_model_name: CLIP 모델명
        device: 디바이스
        rind_threshold: θ (RIND 임계값, 전략 결정 + 토큰 선택)
        max_key_tokens: 최대 키워드 개수 (실용적 안전장치)
    
    Note:
        SRIND(ti) = Hi × amax(i) × si (논문식, 고정)
    """
    analyzer = CLIPAttentionAnalyzer(
        model_name=clip_model_name,
        top_layers=1,  # 마지막 레이어만 사용
        device=device
    )
    
    strategy = AdaptiveRetrievalStrategy(
        attention_analyzer=analyzer,
        rind_threshold=rind_threshold,
        max_key_tokens=max_key_tokens,
    )
    
    return strategy


# Example usage
if __name__ == "__main__":
    # 테스트
    strategy = create_adaptive_retrieval_strategy(device="cuda")
    
    # 예시 쿼리들
    test_queries = [
        "What is the color of the flower in the image?",  # focused → focused
        "Describe the overall scene including weather, background, and all visible objects",  # broad → global
        "Is this a red rose?",  # very focused → focused
    ]
    
    for query in test_queries:
        result = strategy.process_query(query, verbose=True)
