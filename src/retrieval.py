"""T2IR Implementation (with CLIP)"""

import os
import json
import torch
import faiss
import warnings
import numpy as np
import torch.nn.functional as F
from contextlib import nullcontext

warnings.filterwarnings("ignore")

from PIL import Image
from tqdm import tqdm
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Set
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast


class BaseRetriever:
    """Base class for all retriever models"""

    def __init__(
        self,
        model_name: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.processor = None
        self.embedding_dim = None

    def load_model(self):
        """Load the model and tokenizer/processor"""
        raise NotImplementedError

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text to embedding"""
        raise NotImplementedError

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image to embedding"""
        raise NotImplementedError

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Encode multiple images in batches"""
        raise NotImplementedError


def safe_numpy_load(path):
    try:
        return np.load(path)
    except Exception as e:
        raise FileNotFoundError(f"Failed to load numpy file {path}: {e}")


class CLIPRetriever(BaseRetriever):
    """CLIP retriever using Hugging Face Transformers (openai/clip-vit-large-patch14-336)."""

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        gpu_memory_fraction: float = 1.0,
        use_fp16: bool = False,
    ):
        super().__init__("openai/clip-vit-large-patch14-336", device)
        self.model_name = "openai/clip-vit-large-patch14-336"
        self.gpu_memory_fraction = gpu_memory_fraction
        self.use_fp16 = use_fp16
        self.processor: Optional[CLIPProcessor] = None
        self.tokenizer: Optional[CLIPTokenizerFast] = None
        self.load_model()
        self.embedding_dim = self.model.config.projection_dim

    def load_model(self):
        """Load CLIP model via Hugging Face transformers."""
        print(f"Loading CLIP model ({self.model_name})...")

        if self.device == "cuda" and self.gpu_memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction, 0)
            print(f"  → GPU memory limit: {self.gpu_memory_fraction*100:.0f}%")

        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.tokenizer = CLIPTokenizerFast.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name)

        if self.use_fp16 and self.device == "cuda":
            self.model = self.model.half()
            print("  → FP16 (Mixed Precision) enabled - memory reduced")

        self.model.to(self.device)
        self.model.eval()
        print("CLIP model loaded successfully!")

    def _autocast_ctx(self):
        return torch.cuda.amp.autocast if (self.use_fp16 and self.device == "cuda") else nullcontext

    def get_token_embeddings(self, text: str) -> Tuple[torch.Tensor, List[str]]:
        """
        Return per-token embeddings and token strings for a given text.
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            return_attention_mask=True,
        ).to(self.device)

        ctx = self._autocast_ctx()
        with torch.no_grad():
            with ctx():
                outputs = self.model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )

        attention_mask = inputs["attention_mask"][0]
        valid_len = int(attention_mask.sum().item())
        if valid_len == 0:
            return torch.empty(0, self.model.config.hidden_size), []

        token_embeddings = outputs.last_hidden_state[0, :valid_len, :].float()
        token_ids = inputs["input_ids"][0, :valid_len].tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        return token_embeddings, tokens

    def encode_text_weighted(
        self,
        text: str,
        token_weights: Optional[np.ndarray] = None,
        important_token_indices: Optional[List[int]] = None,
        boost_factor: float = 2.0,
        blend_alpha: float = 0.3,
    ) -> np.ndarray:
        """
        Generate a weighted text embedding while preserving the standard CLIP representation.

        Strategy:
            1. Compute the base EOS embedding (standard CLIP behaviour).
            2. Aggregate token embeddings with the provided weights / indices.
            3. Blend the base embedding with the weighted residual.

        Args:
            boost_factor: Weight ratio (capped at maximum 3.0)
        """
        # Apply boost_factor cap (prevent excessive weighting)
        boost_factor = min(boost_factor, 3.0)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            return_attention_mask=True,
        ).to(self.device)

        attention_mask = inputs["attention_mask"][0]
        valid_len = int(attention_mask.sum().item())

        if valid_len == 0:
            return self.encode_text(text)

        no_custom_weights = token_weights is None and (
            important_token_indices is None or len(important_token_indices) == 0
        )
        if no_custom_weights:
            return self.encode_text(text)

        ctx = self._autocast_ctx()
        with torch.no_grad():
            with ctx():
                outputs = self.model.text_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )

        hidden_states = outputs.last_hidden_state[0, :valid_len, :].float()

        # Base embedding (EOS position) - use standard CLIP pipeline
        last_token_index = int(torch.nonzero(attention_mask, as_tuple=False)[-1].item())
        base_hidden = outputs.last_hidden_state[0, last_token_index, :].float()
        
        # Apply text projection
        if hasattr(self.model, 'text_projection') and self.model.text_projection is not None:
            if isinstance(self.model.text_projection, torch.nn.Linear):
                base_emb = self.model.text_projection(base_hidden)
            else:  # Parameter/Tensor
                base_emb = base_hidden @ self.model.text_projection
        else:
            base_emb = base_hidden
            
        base_emb = F.normalize(base_emb, dim=0)

        # Prepare weights (set non-selected tokens to 0 to emphasize important tokens only)
        if token_weights is not None:
            weights = torch.tensor(token_weights, dtype=torch.float32, device=self.device)
            if weights.numel() < valid_len:
                # Pad non-selected tokens with 0 (not 1!)
                pad = torch.zeros(valid_len - weights.numel(), dtype=torch.float32, device=self.device)
                weights = torch.cat([weights, pad], dim=0)
            weights = weights[:valid_len]
        else:
            # Start with default 0 (apply boost_factor only to selected tokens)
            weights = torch.zeros(valid_len, dtype=torch.float32, device=self.device)
            for idx in important_token_indices or []:
                if 0 <= idx < valid_len:
                    weights[idx] = boost_factor

        # If weight sum is 0, return base embedding
        weight_sum = weights.sum()
        if weight_sum <= 1e-6:
            return base_emb.unsqueeze(0).detach().cpu().numpy().astype(np.float32)

        weights = weights / weight_sum
        weighted_hidden = (weights.unsqueeze(1) * hidden_states).sum(dim=0)

        # Apply text projection to weighted hidden state
        if hasattr(self.model, 'text_projection') and self.model.text_projection is not None:
            if isinstance(self.model.text_projection, torch.nn.Linear):
                weighted_emb = self.model.text_projection(weighted_hidden)
            else:  # Parameter/Tensor
                weighted_emb = weighted_hidden @ self.model.text_projection
        else:
            weighted_emb = weighted_hidden

        weighted_emb = F.normalize(weighted_emb, dim=0)

        # Use blend_alpha directly (0=base only, 1=weighted only)
        combined = (1.0 - blend_alpha) * base_emb + blend_alpha * weighted_emb
        combined = F.normalize(combined, dim=0)

        return combined.unsqueeze(0).detach().cpu().numpy().astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            return_attention_mask=True,
        ).to(self.device)

        ctx = self._autocast_ctx()
        with torch.no_grad():
            with ctx():
                text_features = self.model.get_text_features(**inputs)

        text_features = F.normalize(text_features.float(), p=2, dim=1)
        return text_features.cpu().numpy().astype(np.float32)

    def encode_text_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode multiple texts in batches for efficiency."""
        all_features: List[np.ndarray] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                return_attention_mask=True,
            ).to(self.device)

            ctx = self._autocast_ctx()
            with torch.no_grad():
                with ctx():
                    text_features = self.model.get_text_features(**inputs)

            text_features = F.normalize(text_features.float(), p=2, dim=1)
            all_features.append(text_features.cpu().numpy().astype(np.float32))

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return np.vstack(all_features) if all_features else np.array([], dtype=np.float32)

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode a single image."""
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error opening image {image_path}: {e}")
            return np.zeros((1, self.embedding_dim), dtype=np.float32)

        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        ctx = self._autocast_ctx()
        with torch.no_grad():
            with ctx():
                image_features = self.model.get_image_features(**inputs)

        image_features = F.normalize(image_features.float(), p=2, dim=1)
        return image_features.cpu().numpy().astype(np.float32)

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Encode multiple images in batches."""
        embeddings: List[np.ndarray] = []

        for i in tqdm(
            range(0, len(image_paths), batch_size), desc="Encoding images with CLIP"
        ):
            batch_paths = image_paths[i : i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    batch_images.append(image)
                except Exception as e:
                    print(f"Error processing image {path}: {e}")
                    batch_images.append(Image.new("RGB", (336, 336)))

            inputs = self.processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            ctx = self._autocast_ctx()
            with torch.no_grad():
                with ctx():
                    batch_features = self.model.get_image_features(**inputs)

            batch_features = F.normalize(batch_features.float(), p=2, dim=1)
            embeddings.extend(batch_features.cpu().numpy())

        return np.array(embeddings, dtype=np.float32)


class RetrievalSystem:
    """Main retrieval system that coordinates all components"""

    def __init__(
        self,
        data_path: str = "data",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_gpu_faiss: bool = False,
        gpu_memory_fraction: float = 1.0,
        use_fp16: bool = False
    ):
        self.data_path = data_path
        self.device = device
        self.use_gpu_faiss = use_gpu_faiss
        self.gpu_memory_fraction = gpu_memory_fraction
        self.use_fp16 = use_fp16
        self.retrievers: Dict[str, BaseRetriever] = {}
        self.queries: List[Dict] = []
        self.image_embeddings: Dict[str, Dict[int | str, np.ndarray]] = defaultdict(
            dict
        )
        self.image_paths: Dict[str, Dict[int | str, List[str]]] = defaultdict(dict)
        self.faiss_indices: Dict[str, faiss.Index] = {}
        
        # Per-dataset sub-index cache (key: retriever_name + dataset_name + split_hash)
        self._dataset_index_cache: Dict[str, Tuple[faiss.Index, List[int], List[str]]] = {}

    def load_data(self) -> List[Dict]:
        """Load the image-caption dataset"""
        print("Loading image-caption dataset...")
        self.queries = []

        anno_path = os.path.join(self.data_path, "anno.json")
        with open(anno_path, "r", encoding="utf-8") as f:
            anno_data = json.load(f)

        for data in anno_data:
            self.queries.append(data)

        print(f"Loaded {len(self.queries)} queries")
        return self.queries

    def initialize_retrievers(self):
        """Initialize all three retriever models"""
        print("Initializing retriever models...")
        self.retrievers["CLIP"] = CLIPRetriever(
            device=self.device,
            gpu_memory_fraction=self.gpu_memory_fraction,
            use_fp16=self.use_fp16
        )
        print("All retriever models initialized!")

    def extract_image_embeddings(self, retriever_name: str, batch_size: int = 32):
        """
        Extract embeddings for all images in the dataset, storing both:
        1. Per-query (species-specific) embeddings keyed by query_idx.
        2. A global array of all embeddings keyed by 'global'.
        """
        print(f"Extracting image embeddings using {retriever_name}...")

        retriever = self.retrievers[retriever_name]

        if retriever_name not in self.image_embeddings:
            self.image_embeddings[retriever_name] = {}
        if retriever_name not in self.image_paths:
            self.image_paths[retriever_name] = {}

        global_all_embeddings_list = []
        global_all_paths_list = []

        all_unique_image_paths_in_dataset = set()
        for query_data in self.queries:
            all_unique_image_paths_in_dataset.add(query_data["img_path"])

        all_unique_image_paths_list = sorted(list(all_unique_image_paths_in_dataset))

        unique_embeddings = retriever.encode_images_batch(
            all_unique_image_paths_list, batch_size=batch_size
        )

        self.image_embeddings[retriever_name]["global"] = unique_embeddings
        self.image_paths[retriever_name]["global"] = all_unique_image_paths_list

        print(
            f"Extracted {len(unique_embeddings)} unique image embeddings using {retriever_name}"
        )

    def load_embeddings_and_paths(self, retriever_name):
        """Precomputed embeddings and paths from numpy/json files."""
        if retriever_name not in self.image_embeddings:
            self.image_embeddings[retriever_name] = {}
        if retriever_name not in self.image_paths:
            self.image_paths[retriever_name] = {}

        global_embeddings_file = os.path.join(
            self.data_path, f"{retriever_name.lower()}_global_image_embeddings.npy"
        )
        global_paths_file = os.path.join(
            self.data_path, f"{retriever_name.lower()}_global_image_paths.json"
        )

        if not os.path.exists(global_embeddings_file) or not os.path.exists(
            global_paths_file
        ):
            raise FileNotFoundError(
                f"Global embedding or paths file not found for {retriever_name}. Please run precomputation script first or ensure files exist."
            )

        self.image_embeddings[retriever_name]["global"] = safe_numpy_load(
            global_embeddings_file
        )
        with open(global_paths_file, "r", encoding="utf-8") as f:
            self.image_paths[retriever_name]["global"] = json.load(f)

        print(
            f"Loaded {len(self.image_paths[retriever_name]['global'])} global embeddings for {retriever_name}."
        )

    def build_faiss_index(self, retriever_name: str):
        """Build FAISS index for a specific retriever using global embeddings."""
        print(f"Building FAISS index for {retriever_name} (Global Index)...")

        embeddings = self.image_embeddings[retriever_name]["global"]
        if embeddings.size == 0:
            print(
                f"Warning: No global embeddings found for {retriever_name}. Skipping FAISS index build."
            )
            self.faiss_indices[retriever_name] = None
            return

        embeddings = embeddings.astype(np.float32)
        dimension = embeddings.shape[1]

        index_cpu = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(embeddings)

        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            res.setTempMemory(512 * 1024 * 1024)
            gpu_index = faiss.index_cpu_to_gpu(res, 0, index_cpu)
            gpu_index.add(embeddings)
            self.faiss_indices[retriever_name] = gpu_index
        else:
            index_cpu.add(embeddings)
            self.faiss_indices[retriever_name] = index_cpu

        print(
            f"FAISS index built for {retriever_name} with {self.faiss_indices[retriever_name].ntotal} vectors."
        )

    def save_faiss_index(self, retriever_name: str, output_dir: str):
        """Save the built FAISS index to a file."""
        if (
            retriever_name not in self.faiss_indices
            or self.faiss_indices[retriever_name] is None
        ):
            print(f"Warning: No FAISS index found for {retriever_name}. Skipping save.")
            return

        index_file_path = os.path.join(
            output_dir, f"{retriever_name.lower()}_faiss_index.bin"
        )
        print(f"Saving FAISS index for {retriever_name} to {index_file_path}...")

        if isinstance(self.faiss_indices[retriever_name], faiss.GpuIndex):
            cpu_index = faiss.index_gpu_to_cpu(self.faiss_indices[retriever_name])
            faiss.write_index(cpu_index, index_file_path)
        else:
            faiss.write_index(self.faiss_indices[retriever_name], index_file_path)

        print(f"FAISS index for {retriever_name} saved.")

    def load_faiss_index(self, retriever_name: str, input_dir: str):
        """Load a FAISS index from a file."""
        index_file_path = os.path.join(
            input_dir, f"{retriever_name.lower()}_faiss_index.bin"
        )
        if not os.path.exists(index_file_path):
            raise FileNotFoundError(
                f"FAISS index file not found for {retriever_name} at {index_file_path}. Please run precomputation first."
            )

        print(f"Loading FAISS index for {retriever_name} from {index_file_path}...")
        index = faiss.read_index(index_file_path)

        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            res.setTempMemory(512 * 1024 * 1024)
            self.faiss_indices[retriever_name] = faiss.index_cpu_to_gpu(res, 0, index)
        else:
            self.faiss_indices[retriever_name] = index

        print(
            f"FAISS index for {retriever_name} loaded with {self.faiss_indices[retriever_name].ntotal} vectors."
        )

    def search_global(
        self,
        retriever_name: str,
        text_query: str,
        k: int = 5,
        split_image_paths: Optional[Set[str]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """
        Search for top-k images from the global FAISS index given a text query.
        """
        if (
            retriever_name not in self.faiss_indices
            or self.faiss_indices[retriever_name] is None
        ):
            raise ValueError(
                f"FAISS index for {retriever_name} is not built or is None."
            )

        query_emb = self.retrievers[retriever_name].encode_text(text_query) 
        faiss.normalize_L2(query_emb)

        all_paths = self.image_paths[retriever_name]["global"]

        # If split filter is provided, restrict candidates before search
        if split_image_paths is not None:
            candidate_idx = [i for i, p in enumerate(all_paths) if p in split_image_paths]
            if not candidate_idx:
                return [], np.array([])

            candidate_embs = self.image_embeddings[retriever_name]["global"][candidate_idx]
            dimension = candidate_embs.shape[1]
            tmp_index = faiss.IndexFlatIP(dimension)
            faiss.normalize_L2(candidate_embs)
            tmp_index.add(candidate_embs)

            scores, indices = tmp_index.search(query_emb, k)
            retrieved_paths = [all_paths[candidate_idx[i]] for i in indices[0]]
            return retrieved_paths, scores[0]
        else:
            index = self.faiss_indices[retriever_name]
            scores, indices = index.search(query_emb, k)
            retrieved_paths = [all_paths[idx] for idx in indices[0]]
            return retrieved_paths, scores[0]
    
    def search_global_weighted(
        self,
        retriever_name: str,
        text_query: str,
        token_weights: Optional[np.ndarray] = None,
        important_token_indices: Optional[List[int]] = None,
        boost_factor: float = 2.0,
        blend_alpha: float = 0.3,
        k: int = 5,
        dataset_name: Optional[str] = None,
        split_image_paths: Optional[Set[str]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """
        Search with weighted query on global/per-dataset basis

        Args:
            retriever_name: Name of retriever to use
            text_query: Original query text (not truncated!)
            token_weights: Explicit weights for each token
            important_token_indices: List of token indices to emphasize
            boost_factor: Weight ratio to apply to important tokens
            k: Number of results to retrieve
            dataset_name: Dataset name (None for global search)

        Returns:
            (retrieved_paths, scores)
        """
        if (
            retriever_name not in self.faiss_indices
            or self.faiss_indices[retriever_name] is None
        ):
            raise ValueError(
                f"FAISS index for {retriever_name} is not built or is None."
            )

        # Generate weighted query embedding
        query_emb = self.retrievers[retriever_name].encode_text_weighted(
            text_query,
            token_weights=token_weights,
            important_token_indices=important_token_indices,
            boost_factor=boost_factor,
            blend_alpha=blend_alpha
        )
        faiss.normalize_L2(query_emb)

        all_paths = self.image_paths[retriever_name]["global"]

        # Build candidate list by dataset and/or split filter
        if dataset_name or split_image_paths is not None:
            # Generate cache key
            split_hash = ""
            if split_image_paths is not None:
                split_hash = f"_split_{hash(frozenset(split_image_paths))}"
            cache_key = f"{retriever_name}_{dataset_name or 'all'}{split_hash}"

            # Check cache
            if cache_key in self._dataset_index_cache:
                index, candidate_idx, candidate_paths = self._dataset_index_cache[cache_key]
            else:
                # Cache miss: create new index
                candidate_idx = []
                for i, path in enumerate(all_paths):
                    if dataset_name and dataset_name not in path:
                        continue
                    if split_image_paths is not None and path not in split_image_paths:
                        continue
                    candidate_idx.append(i)

                if not candidate_idx:
                    return [], np.array([])

                candidate_embs = self.image_embeddings[retriever_name]["global"][candidate_idx]
                candidate_paths = [all_paths[i] for i in candidate_idx]

                dimension = candidate_embs.shape[1]
                index = faiss.IndexFlatIP(dimension)
                faiss.normalize_L2(candidate_embs)
                index.add(candidate_embs)

                # Store in cache
                self._dataset_index_cache[cache_key] = (index, candidate_idx, candidate_paths)

            scores, indices = index.search(query_emb, k)
            retrieved_paths = [candidate_paths[i] for i in indices[0]]
            return retrieved_paths, scores[0]
        else:
            # Global search
            index = self.faiss_indices[retriever_name]
            scores, indices = index.search(query_emb, k)
            retrieved_paths = [all_paths[idx] for idx in indices[0]]
            return retrieved_paths, scores[0]

    def search_by_dataset(
        self,
        retriever_name: str,
        text_query: str,
        dataset_name: str,
        k: int = 5,
        split_image_paths: Optional[Set[str]] = None,
    ) -> Tuple[List[str], np.ndarray]:
        """Search only among images belonging to a specific dataset (and optional split) by building/caching a sub-index."""
        if (
            retriever_name not in self.faiss_indices
            or self.faiss_indices[retriever_name] is None
        ):
            raise ValueError(
                f"FAISS index for {retriever_name} is not built or is None."
            )

        query_emb = self.retrievers[retriever_name].encode_text(text_query)
        faiss.normalize_L2(query_emb)

        all_paths = self.image_paths[retriever_name]["global"]

        # Generate cache key (dataset_name + split hash)
        split_hash = ""
        if split_image_paths is not None:
            # Use split_image_paths hash as cache key
            split_hash = f"_split_{hash(frozenset(split_image_paths))}"
        cache_key = f"{retriever_name}_{dataset_name}{split_hash}"

        # Check cache
        if cache_key in self._dataset_index_cache:
            index, candidate_idx, candidate_paths = self._dataset_index_cache[cache_key]
        else:
            # Cache miss: create new index
            candidate_idx = []
            for i, path in enumerate(all_paths):
                if dataset_name not in path:
                    continue
                if split_image_paths is not None and path not in split_image_paths:
                    continue
                candidate_idx.append(i)

            if not candidate_idx:
                return [], np.array([])

            candidate_embs = self.image_embeddings[retriever_name]["global"][candidate_idx]
            candidate_paths = [all_paths[i] for i in candidate_idx]

            dimension = candidate_embs.shape[1]
            index = faiss.IndexFlatIP(dimension)
            faiss.normalize_L2(candidate_embs)
            index.add(candidate_embs)

            # Store in cache
            self._dataset_index_cache[cache_key] = (index, candidate_idx, candidate_paths)

        scores, indices = index.search(query_emb, k)

        retrieved_paths = [candidate_paths[i] for i in indices[0]]
        retrieved_scores = np.array([scores[0][i] for i in range(len(indices[0]))])

        return retrieved_paths, retrieved_scores
