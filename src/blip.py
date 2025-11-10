"""
BLIP-based Re-ranking (ITM + ITC)
- Model: Salesforce/blip-itm-base-coco
- Score = alpha * ITM_prob + (1 - alpha) * ITC_similarity   (default alpha=0.7)
"""

import os
import json
import faiss
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
from PIL import Image

from transformers import BlipProcessor, BlipForImageTextRetrieval
from concurrent.futures import ThreadPoolExecutor
from torch.cuda.amp import autocast

# 1) Load BLIP ITM model (frozen)
device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "Salesforce/blip-itm-base-coco"

print(f"[BLIP] Loading model: {MODEL_NAME}")
processor = BlipProcessor.from_pretrained(MODEL_NAME)
model = BlipForImageTextRetrieval.from_pretrained(MODEL_NAME).to(device)
model.eval()
for p in model.parameters():
    p.requires_grad = False
model.half()


# 2) Utilities to read outputs robustly across HF versions
@torch.no_grad()
def _extract_itm_prob(outputs: torch.Tensor) -> float:
    """
    Try to extract ITM probability (match) from model outputs.
    Returns a Python float.
    """
    # Common attribute names observed in HF versions
    candidates = ["itm_score", "itm_logits", "logits", "logits_itm"]
    logits = None
    for key in candidates:
        if hasattr(outputs, key):
            logits = getattr(outputs, key)
            break

    if logits is None:
        # As a last resort, see if outputs is dict-like
        if isinstance(outputs, dict):
            for key in candidates:
                if key in outputs:
                    logits = outputs[key]
                    break

    if logits is None:
        # Fallback: if no ITM head exposed, return neutral 0.5
        return 0.5

    # Shape handling:
    # - binary logits: [B, 2] → softmax and take prob of "match" class (index 1)
    # - single logit:  [B]   → sigmoid
    if logits.ndim == 2 and logits.size(-1) == 2:
        prob = F.softmax(logits, dim=-1)[0, 1]
        return float(prob.item())
    elif logits.ndim == 1:
        prob = torch.sigmoid(logits[0])
        return float(prob.item())
    else:
        # Unexpected shape → mean after sigmoid/softmax as a safe default
        if logits.size(-1) > 1:
            prob = F.softmax(logits, dim=-1)[0].mean()
        else:
            prob = torch.sigmoid(logits).mean()
        return float(prob.item())


@torch.no_grad()
def _extract_itc_sim(outputs: torch.Tensor) -> float:
    """
    Try to extract ITC (contrastive) similarity from outputs if available.
    Returns a Python float normalized into [0,1]-ish range (heuristic).
    """
    # BLIP ITC heads often expose logits_per_image / logits_per_text like CLIP
    itc_candidates = ["logits_per_image", "logits_per_text"]
    logits = None
    for key in itc_candidates:
        if hasattr(outputs, key):
            logits = getattr(outputs, key)
            break

    if logits is None and isinstance(outputs, dict):
        for key in itc_candidates:
            if key in outputs:
                logits = outputs[key]
                break

    if logits is None:
        # If ITC head missing, fall back to 0.5
        return 0.5

    # logits_per_image: shape [B, 1] when passing one text-image pair
    score = logits.squeeze()
    score = torch.tanh(score)  # squash to ~[-1,1]
    score = (score + 1.0) / 2.0  # map to [0,1]
    return float(score.item())


def extract_logits(outputs):
    """Support multiple key names for HF version compatibility"""
    for key in ["itm_logits", "itm_score", "logits"]:
        if hasattr(outputs, key):
            return getattr(outputs, key)
    raise AttributeError("No logits field found in BLIP output.")


def extract_itc(outputs):
    for key in ["logits_per_image", "logits_per_text"]:
        if hasattr(outputs, key):
            return getattr(outputs, key)
    return None


@torch.no_grad()
def re_rank_blip_ultrafast(
    text_query: str,
    image_paths: List[str],
    alpha: float = 0.7,
    batch_size: int = 64,
    num_workers: int = 8,
    top_k: int = 100,
) -> List[Tuple[str, float]]:
    """
    Ultra-fast BLIP re-ranking:
    - Threaded image loading
    - FP16 autocast
    - Batched ITM/ITC inference
    """
    image_paths = image_paths[:top_k]

    # 1) Pre-load images in parallel
    def load_image(p):
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            return Image.new("RGB", (224, 224), (255, 255, 255))

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        batch_images = list(ex.map(load_image, image_paths))

    scores, paths = [], []

    # 2) Batch inference
    for i in range(0, len(batch_images), batch_size):
        imgs = batch_images[i : i + batch_size]
        batch_paths = image_paths[i : i + batch_size]

        inputs = processor(
            text=[text_query] * len(imgs),
            images=imgs,
            return_tensors="pt",
            padding=True,
        ).to(device)

        inputs = {
            k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()
        }

        with autocast():
            outputs = model(**inputs, return_dict=True)

        # ITM (match) probability
        logits = extract_logits(outputs)
        if logits.ndim == 2 and logits.size(-1) == 2:
            probs = F.softmax(logits, dim=-1)[:, 1]
            # probs = F.softmax(logits / 0.8, dim=-1)[:, 1]  # Temperature scaling

        else:
            probs = torch.sigmoid(logits.squeeze())
        itm_probs = probs.detach().cpu().numpy()

        # ITC (contrastive) similarity
        itc_logits = extract_itc(outputs)
        if itc_logits is not None:
            sims = torch.tanh(itc_logits.squeeze()).add(1).div(2)
            # sims = torch.tanh(itc_logits.squeeze() / 1.2).add(1).div(2)

            itc_sims = sims.detach().cpu().numpy()
        else:
            itc_sims = [0.5] * len(imgs)

        for itm, itc, p in zip(itm_probs, itc_sims, batch_paths):
            alpha = 0.7 if len(text_query.split()) < 8 else 0.5
            final = alpha * itm + (1 - alpha) * itc
            scores.append(final)
            paths.append(p)

        del inputs, outputs
        torch.cuda.empty_cache() if device == "cuda" else None

    return sorted(zip(paths, scores), key=lambda x: x[1], reverse=True)


def re_rank_blip_ultrafast_batch(
    text_queries: List[str],
    candidate_paths_list: List[List[str]],
    alpha: float = 0.7,
    batch_size: int = 64,
    num_workers: int = 8,
) -> List[List[Tuple[str, float]]]:
    """
    Batch BLIP re-ranking for multiple queries:
    - Load all unique images once
    - Batch encode all text queries
    - Process all (query, image) pairs in batches

    Args:
        text_queries: List of text queries
        candidate_paths_list: List of candidate image paths for each query
        alpha: ITM weight (default 0.7)
        batch_size: Batch size for inference
        num_workers: Number of workers for image loading

    Returns:
        List of [(path, score), ...] for each query
    """
    if not text_queries or not candidate_paths_list:
        return [[] for _ in text_queries]

    # 1) Collect all unique image paths and load once
    all_paths_set = set()
    for paths in candidate_paths_list:
        all_paths_set.update(paths)

    unique_paths = list(all_paths_set)

    # Load all unique images in parallel
    def load_image(p):
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            return Image.new("RGB", (224, 224), (255, 255, 255))

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        unique_images = list(ex.map(load_image, unique_paths))

    path_to_image = {p: img for p, img in zip(unique_paths, unique_images)}

    # 2) Build (query_idx, image_path) pairs
    pairs = []
    for q_idx, paths in enumerate(candidate_paths_list):
        for path in paths:
            pairs.append((q_idx, path))

    if not pairs:
        return [[] for _ in text_queries]

    # 3) Batch inference on all pairs
    all_scores = {}  # (query_idx, path) -> score

    for batch_start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[batch_start : batch_start + batch_size]

        # Prepare batch
        batch_queries = [text_queries[q_idx] for q_idx, _ in batch_pairs]
        batch_images = [path_to_image[path] for _, path in batch_pairs]

        inputs = processor(
            text=batch_queries,
            images=batch_images,
            return_tensors="pt",
            padding=True,
        ).to(device)

        inputs = {
            k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()
        }

        with autocast():
            outputs = model(**inputs, return_dict=True)

        # ITM probability
        logits = extract_logits(outputs)
        if logits.ndim == 2 and logits.size(-1) == 2:
            probs = F.softmax(logits, dim=-1)[:, 1]
        else:
            probs = torch.sigmoid(logits.squeeze())
        itm_probs = probs.detach().cpu().numpy()

        # ITC similarity
        itc_logits = extract_itc(outputs)
        if itc_logits is not None:
            sims = torch.tanh(itc_logits.squeeze()).add(1).div(2)
            itc_sims = sims.detach().cpu().numpy()
        else:
            itc_sims = [0.5] * len(batch_pairs)

        # Combine scores
        for idx, (q_idx, path) in enumerate(batch_pairs):
            query_len = len(text_queries[q_idx].split())
            alpha_adj = 0.7 if query_len < 8 else 0.5
            final_score = alpha_adj * itm_probs[idx] + (1 - alpha_adj) * itc_sims[idx]
            all_scores[(q_idx, path)] = final_score

        del inputs, outputs
        torch.cuda.empty_cache() if device == "cuda" else None

    # 4) Group results by query
    results = []
    for q_idx, paths in enumerate(candidate_paths_list):
        query_results = []
        for path in paths:
            score = all_scores.get((q_idx, path), 0.0)
            query_results.append((path, score))

        # Sort by score
        query_results.sort(key=lambda x: x[1], reverse=True)
        results.append(query_results)

    return results


# ------------------------------------------------------------
# Fast BLIP Retriever (using precomputed embeddings)
# ------------------------------------------------------------

class BLIPFastRetriever:
    """
    Fast BLIP retrieval using precomputed image embeddings.

    Image embeddings are pre-computed and only text is encoded in real-time.
    Ultra-fast search with FAISS!
    """

    def __init__(
        self,
        data_dir: str = "data",
        model_name: str = "Salesforce/blip-itm-base-coco",
        device: str = "cuda",
        use_gpu_faiss: bool = True,
    ):
        self.data_dir = data_dir
        self.device = device
        self.use_gpu_faiss = use_gpu_faiss

        # Load precomputed embeddings and paths
        print(f"[BLIP Fast] Loading precomputed embeddings from {data_dir}...")

        embeddings_file = os.path.join(data_dir, "blip_global_image_embeddings.npy")
        paths_file = os.path.join(data_dir, "blip_global_image_paths.json")
        index_file = os.path.join(data_dir, "blip_faiss_index.bin")

        if not os.path.exists(embeddings_file):
            raise FileNotFoundError(
                f"BLIP embeddings not found at {embeddings_file}. "
                f"Please run: python3 src/blip_embedding.py"
            )

        self.embeddings = np.load(embeddings_file)
        with open(paths_file, "r") as f:
            self.image_paths = json.load(f)

        # Build path-to-index mapping (for fast lookup!)
        self.path_to_idx = {path: idx for idx, path in enumerate(self.image_paths)}

        # Load FAISS index
        if os.path.exists(index_file):
            print(f"[BLIP Fast] Loading FAISS index from {index_file}...")
            self.index = faiss.read_index(index_file)

            # Move to GPU if requested
            if use_gpu_faiss and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                print("[BLIP Fast] FAISS index moved to GPU")
        else:
            print("[BLIP Fast] Building FAISS index...")
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)

        # Load text model (only for encoding queries)
        print(f"[BLIP Fast] Loading text model: {model_name}...")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(device)
        self.model.eval()
        self.model.half()

        for p in self.model.parameters():
            p.requires_grad = False

        print(f"[BLIP Fast] Ready! {len(self.image_paths)} images indexed.")

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """Encode text query to BLIP embedding"""
        inputs = self.processor(
            text=text,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        inputs = {
            k: v.half() if v.dtype == torch.float32 else v
            for k, v in inputs.items()
        }

        with autocast():
            # Get text features using text_encoder (not text_model!)
            text_outputs = self.model.text_encoder(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                return_dict=True
            )

            # Use [CLS] token (first token)
            text_embeds = text_outputs.last_hidden_state[:, 0, :]

            # Optional: project through text projection layer if exists
            if hasattr(self.model, 'text_proj'):
                text_embeds = self.model.text_proj(text_embeds)

        # Normalize for cosine similarity
        text_embeds = torch.nn.functional.normalize(text_embeds, dim=-1)

        return text_embeds.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_text_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode multiple text queries to BLIP embeddings (batched for efficiency)"""
        all_embeds = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            inputs = self.processor(
                text=batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)

            inputs = {
                k: v.half() if v.dtype == torch.float32 else v
                for k, v in inputs.items()
            }

            with autocast():
                # Get text features using text_encoder
                text_outputs = self.model.text_encoder(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    return_dict=True
                )

                # Use [CLS] token (first token)
                text_embeds = text_outputs.last_hidden_state[:, 0, :]

                # Optional: project through text projection layer if exists
                if hasattr(self.model, 'text_proj'):
                    text_embeds = self.model.text_proj(text_embeds)

            # Normalize for cosine similarity
            text_embeds = torch.nn.functional.normalize(text_embeds, dim=-1)
            all_embeds.append(text_embeds.cpu().numpy().astype(np.float32))

        return np.vstack(all_embeds)

    def search(
        self,
        text_query: str,
        k: int = 100,
        candidate_paths: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Fast BLIP search using precomputed embeddings.

        Args:
            text_query: Text query
            k: Number of images to search
            candidate_paths: List of target paths (None for full search)

        Returns:
            List of (image_path, score) sorted by score
        """
        # Encode text query
        text_emb = self.encode_text(text_query)

        if candidate_paths is None:
            # Global search
            distances, indices = self.index.search(text_emb, k)

            results = []
            for idx, score in zip(indices[0], distances[0]):
                if idx < len(self.image_paths):
                    results.append((self.image_paths[idx], float(score)))

            return results

        else:
            # Filtered search (only among candidate_paths)
            # Find indices of candidate paths (using pre-built mapping!)
            candidate_indices = []
            for path in candidate_paths:
                if path in self.path_to_idx:
                    candidate_indices.append(self.path_to_idx[path])

            if not candidate_indices:
                return []

            # Get embeddings for candidates
            candidate_indices = np.array(candidate_indices)
            candidate_embeddings = self.embeddings[candidate_indices]

            # Compute similarities
            similarities = np.dot(candidate_embeddings, text_emb.T).flatten()

            # Sort by similarity
            sorted_idx = np.argsort(similarities)[::-1][:k]

            results = []
            for idx in sorted_idx:
                orig_idx = candidate_indices[idx]
                path = self.image_paths[orig_idx]
                score = float(similarities[idx])
                results.append((path, score))

            return results

    def search_batch(
        self,
        text_queries: List[str],
        candidate_paths_list: List[List[str]],
        k: int = 100,
        text_batch_size: int = 32,
    ) -> List[List[Tuple[str, float]]]:
        """
        Batch BLIP search for multiple queries (much faster!)

        Args:
            text_queries: List of text queries
            candidate_paths_list: List of candidate path lists (one per query)
            k: Number of results per query
            text_batch_size: Batch size for text encoding

        Returns:
            List of search results, one per query
        """
        # Encode all text queries in batches (GPU efficient!)
        text_embeds = self.encode_text_batch(text_queries, batch_size=text_batch_size)

        # Process each query with its candidates
        all_results = []
        for i, (text_emb, candidate_paths) in enumerate(zip(text_embeds, candidate_paths_list)):
            # Find indices of candidate paths (using pre-built mapping!)
            candidate_indices = []
            for path in candidate_paths:
                if path in self.path_to_idx:
                    candidate_indices.append(self.path_to_idx[path])

            if not candidate_indices:
                all_results.append([])
                continue

            # Get embeddings for candidates
            candidate_indices = np.array(candidate_indices)
            candidate_embeddings = self.embeddings[candidate_indices]

            # Compute similarities (text_emb is already 1D)
            similarities = np.dot(candidate_embeddings, text_emb)

            # Sort by similarity
            sorted_idx = np.argsort(similarities)[::-1][:k]

            results = []
            for idx in sorted_idx:
                orig_idx = candidate_indices[idx]
                path = self.image_paths[orig_idx]
                score = float(similarities[idx])
                results.append((path, score))

            all_results.append(results)

        return all_results


# Global instance (lazy initialization)
_blip_fast_retriever: Optional[BLIPFastRetriever] = None


def get_blip_fast_retriever(data_dir: str = "data") -> BLIPFastRetriever:
    """Get or create global BLIP fast retriever instance"""
    global _blip_fast_retriever
    if _blip_fast_retriever is None:
        _blip_fast_retriever = BLIPFastRetriever(data_dir=data_dir)
    return _blip_fast_retriever


def re_rank_blip_fast(
    text_query: str,
    image_paths: List[str],
    top_k: int = 100,
    data_dir: str = "data",
) -> List[Tuple[str, float]]:
    """
    Fast BLIP re-ranking using precomputed embeddings.

    This function has the same interface as re_rank_blip_ultrafast() but
    is 10-20x faster by using pre-computed embeddings!

    Args:
        text_query: Text query
        image_paths: List of image paths to re-rank
        top_k: Number of top results to return
        data_dir: Directory containing embedding files

    Returns:
        List of (image_path, score) sorted by score descending
    """
    retriever = get_blip_fast_retriever(data_dir=data_dir)
    return retriever.search(text_query, k=top_k, candidate_paths=image_paths)
