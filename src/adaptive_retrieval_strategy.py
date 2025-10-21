"""
Adaptive Retrieval Strategy with CLIP Attention-based Query Analysis
동적으로 전역 vs 집중 검색을 결정하고, 중요 토큰 기반 쿼리 재구성
"""

import spacy
import torch
import numpy as np
from transformers import CLIPTextModel, CLIPTokenizerFast
from typing import Dict, Tuple, List, Optional


class CLIPAttentionAnalyzer:
    """CLIP attention score를 분석하여 토큰별 중요도 계산"""
    
    def __init__(
        self, 
        model_name: str = "openai/clip-vit-large-patch14",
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
    Attention 기반 동적 검색 전략 결정 및 쿼리 재구성
    """
    
    def __init__(
        self,
        attention_analyzer: CLIPAttentionAnalyzer,
        # 전역 vs 영역 검색 결정 임계값
        entropy_threshold: float = 2.0,  # 엔트로피 낮으면 focused query → 영역 검색
        concentration_threshold: float = 0.5,  # 상위 3개 집중도 높으면 → 영역 검색
        # 쿼리 재구성 파라미터
        top_k_tokens: int = 3,  # 상위 k개 토큰 사용
        min_token_weight: float = 0.05,  # 최소 토큰 가중치
    ):
        self.analyzer = attention_analyzer
        self.entropy_threshold = entropy_threshold
        self.concentration_threshold = concentration_threshold
        self.top_k_tokens = top_k_tokens
        self.min_token_weight = min_token_weight
    
    def decide_retrieval_strategy(
        self, 
        text: str,
        verbose: bool = False
    ) -> Tuple[str, Dict]:
        """
        쿼리 분석 후 전역 vs 집중 검색 결정
        
        Returns:
            strategy: "global" or "focused"
            metrics: 분석 지표들
        """
        doc = self.analyzer.nlp(text)
        metrics = self.analyzer.analyze_query_complexity(text, doc)
        
        # 결정 로직: 
        # 1. 엔트로피가 낮고 (focused query)
        # 2. 상위 토큰 집중도가 높으면 → 집중 검색
        use_focused_search = (
            metrics['attention_entropy'] < self.entropy_threshold and
            metrics['top3_concentration'] > self.concentration_threshold
        )
        
        strategy = "focused" if use_focused_search else "global"
        
        if verbose:
            print(f"\n=== Query Analysis ===")
            print(f"Query: {text[:80]}...")
            print(f"Metrics:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
            print(f"Strategy: {strategy.upper()}")
            print("=" * 50)
        
        return strategy, metrics
    
    def extract_key_tokens(
        self,
        text: str,
        doc: Optional[spacy.tokens.Doc] = None
    ) -> List[Tuple[str, float, str]]:
        """
        Attention score가 높은 중요 토큰 추출
        
        Returns:
            [(token_text, weight, pos_tag), ...] sorted by weight (descending)
        """
        if doc is None:
            doc = self.analyzer.nlp(text)
        
        weights = self.analyzer.clip_token_weights_for_spacy(text, doc)
        
        # 콘텐츠 토큰만 추출 (NOUN, VERB, ADJ, PROPN, NUM)
        key_tokens = []
        for t in doc:
            if t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]:
                if weights[t.i] >= self.min_token_weight:
                    key_tokens.append((t.text, weights[t.i], t.pos_))
        
        # 가중치 내림차순 정렬
        key_tokens.sort(key=lambda x: x[1], reverse=True)
        
        return key_tokens[:self.top_k_tokens]
    
    def reconstruct_query(
        self,
        text: str,
        preserve_order: bool = True
    ) -> str:
        """
        Attention score 높은 토큰으로 쿼리 재구성
        
        Args:
            text: 원본 쿼리
            preserve_order: True이면 원문 순서 유지, False이면 중요도 순
            
        Returns:
            재구성된 쿼리 문자열
        """
        doc = self.analyzer.nlp(text)
        weights = self.analyzer.clip_token_weights_for_spacy(text, doc)
        
        # 중요 토큰 선택
        selected_tokens = []
        for t in doc:
            if t.pos_ in ["NOUN", "VERB", "ADJ", "PROPN", "NUM"]:
                if weights[t.i] >= self.min_token_weight:
                    selected_tokens.append((t.i, t.text, weights[t.i]))
        
        # 상위 k개만
        selected_tokens.sort(key=lambda x: x[2], reverse=True)
        selected_tokens = selected_tokens[:self.top_k_tokens]
        
        if preserve_order:
            # 원문 순서 유지
            selected_tokens.sort(key=lambda x: x[0])
            return " ".join([text for _, text, _ in selected_tokens])
        else:
            # 중요도 순
            return " ".join([text for _, text, _ in selected_tokens])
    
    def process_query(
        self,
        text: str,
        verbose: bool = False
    ) -> Dict:
        """
        쿼리 전체 처리: 전략 결정 + 쿼리 재구성
        
        Returns:
            {
                'original_query': str,
                'strategy': str,  # "global" or "focused"
                'reconstructed_query': str,  # 집중 검색 시 사용할 쿼리
                'key_tokens': List[Tuple],
                'metrics': Dict
            }
        """
        strategy, metrics = self.decide_retrieval_strategy(text, verbose=False)
        
        result = {
            'original_query': text,
            'strategy': strategy,
            'reconstructed_query': text,  # 기본값
            'key_tokens': [],
            'metrics': metrics
        }
        
        if strategy == "focused":
            # 집중 검색 시 쿼리 재구성
            key_tokens = self.extract_key_tokens(text)
            reconstructed = self.reconstruct_query(text, preserve_order=True)
            
            result['reconstructed_query'] = reconstructed
            result['key_tokens'] = key_tokens
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Original Query: {text}")
            print(f"Strategy: {strategy.upper()}")
            print(f"\nMetrics:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
            
            if strategy == "focused":
                print(f"\nKey Tokens (top {self.top_k_tokens}):")
                for token, weight, pos in result['key_tokens']:
                    print(f"  - {token:15s} (weight={weight:.4f}, pos={pos})")
                print(f"\nReconstructed Query: {result['reconstructed_query']}")
            print(f"{'='*60}\n")
        
        return result
    
    def process_query_batch(
        self,
        texts: List[str],
        verbose: bool = False
    ) -> List[Dict]:
        """
        여러 쿼리를 배치로 처리 (GPU 효율성 향상!)
        
        Args:
            texts: 쿼리 문자열 리스트
            verbose: 상세 출력 여부
            
        Returns:
            List of result dicts (same format as process_query)
        """
        if not texts:
            return []
        
        # 1. SpaCy 문서 배치 처리 (CPU 병렬화)
        docs = list(self.analyzer.nlp.pipe(texts))
        
        # 2. CLIP attention 배치 계산 (GPU로 한번에!)
        batch_weights = self.analyzer.clip_token_weights_for_spacy_batch(texts, docs)
        
        # 3. 각 쿼리별로 메트릭 계산 및 전략 결정
        results = []
        for text, doc, weights in zip(texts, docs, batch_weights):
            # analyze_query_complexity 대신 직접 계산 (weights를 재사용)
            content_tokens = [
                (t.i, t.text, t.pos_) 
                for t in doc 
                if t.pos_ not in ["PUNCT", "SPACE", "DET", "ADP"] and t.text.strip()
            ]
            
            if content_tokens:
                content_weights = [weights.get(i, 0.0) for i, _, _ in content_tokens]
                
                # Entropy 계산
                probs = np.array(content_weights) + 1e-9
                probs = probs / probs.sum()
                attention_entropy = -np.sum(probs * np.log(probs))
                
                # Top-3 concentration
                sorted_weights = sorted(content_weights, reverse=True)
                top3_concentration = sum(sorted_weights[:3]) if len(sorted_weights) >= 3 else sum(sorted_weights)
                
                metrics = {
                    'attention_entropy': attention_entropy,
                    'max_attention': max(content_weights),
                    'top3_concentration': top3_concentration,
                    'content_token_ratio': len(content_tokens) / len(doc) if len(doc) > 0 else 0.0
                }
            else:
                metrics = {
                    'attention_entropy': 0.0,
                    'max_attention': 0.0,
                    'top3_concentration': 0.0,
                    'content_token_ratio': 0.0
                }
            
            # 전략 결정
            if (metrics['attention_entropy'] < self.entropy_threshold and 
                metrics['top3_concentration'] >= self.concentration_threshold):
                strategy = "focused"
            else:
                strategy = "global"
            
            result = {
                'original_query': text,
                'strategy': strategy,
                'reconstructed_query': text,
                'key_tokens': [],
                'metrics': metrics
            }
            
            if strategy == "focused":
                # 집중 검색 시 쿼리 재구성 (weights 재사용)
                key_tokens = self._extract_key_tokens_with_weights(doc, weights)
                reconstructed = self.reconstruct_query(text, preserve_order=True)
                
                result['reconstructed_query'] = reconstructed
                result['key_tokens'] = key_tokens
            
            results.append(result)
        
        return results
    
    def _extract_key_tokens_with_weights(
        self,
        doc: spacy.tokens.Doc,
        weights: Dict[int, float]
    ) -> List[Tuple[str, float, str]]:
        """weights를 재사용하여 키 토큰 추출 (중복 계산 방지)"""
        content_tokens = [
            (t.i, t.text, t.pos_, weights.get(t.i, 0.0))
            for t in doc
            if t.pos_ not in ["PUNCT", "SPACE", "DET", "ADP"] and t.text.strip()
        ]
        
        # 가중치로 정렬 후 상위 k개 선택
        filtered = [(text, w, pos) for _, text, pos, w in content_tokens if w >= self.min_token_weight]
        filtered.sort(key=lambda x: x[1], reverse=True)
        
        return filtered[:self.top_k_tokens]


def create_adaptive_retrieval_strategy(
    clip_model_name: str = "openai/clip-vit-large-patch14",
    device: str = "cuda",
    entropy_threshold: float = 2.0,
    concentration_threshold: float = 0.5,
    top_k_tokens: int = 3,
    min_token_weight: float = 0.05,
) -> AdaptiveRetrievalStrategy:
    """
    Adaptive Retrieval Strategy 인스턴스 생성 헬퍼 함수
    """
    analyzer = CLIPAttentionAnalyzer(
        model_name=clip_model_name,
        top_layers=4,
        device=device
    )
    
    strategy = AdaptiveRetrievalStrategy(
        attention_analyzer=analyzer,
        entropy_threshold=entropy_threshold,
        concentration_threshold=concentration_threshold,
        top_k_tokens=top_k_tokens,
        min_token_weight=min_token_weight,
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

