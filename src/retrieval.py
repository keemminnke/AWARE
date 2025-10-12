"""
Visual-RAG Retrieval System Implementation
세 가지 Dense Retriever 모델 (CLIP, BGE, VLM2Vec)을 구현하고 평가
"""

import os
import json
import torch
import clip
import faiss
import warnings
import jsonlines
import numpy as np
import torch.nn.functional as F

warnings.filterwarnings("ignore")

from tqdm import tqdm
from PIL import Image
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
from transformers import AutoModel, AutoTokenizer, AutoProcessor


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
    """CLIP (clip-vit-large-patch14-336) Retriever"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__("clip-vit-large-patch14-336", device)
        self.load_model()
        self.embedding_dim = (
            self.model.text_projection.shape[1]
            if self.model.text_projection is not None
            else 768
        )  # CLIP default

    def load_model(self):
        """Load CLIP model"""
        print("Loading CLIP model (ViT-L/14@336px)...")
        self.model, self.preprocess = clip.load("ViT-L/14@336px", device=self.device)
        self.model.eval()
        self.tokenizer = clip.tokenize
        print("CLIP model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP text encoder"""
        with torch.no_grad():
            text_tokens = self.tokenizer([text], truncate=True).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, p=2, dim=1)
            return text_features.cpu().numpy().astype(np.float32)

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image using CLIP vision encoder"""
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                image_features = self.model.encode_image(image_tensor)
                image_features = F.normalize(image_features, p=2, dim=1)
                return image_features.cpu().numpy().astype(np.float32)
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return np.zeros((1, self.embedding_dim), dtype=np.float32)

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Encode multiple images in batches"""
        embeddings = []
        for i in tqdm(
            range(0, len(image_paths), batch_size), desc="Encoding images with CLIP"
        ):
            batch_paths = image_paths[i : i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    image_tensor = self.preprocess(image)
                    batch_images.append(image_tensor)
                except Exception as e:
                    print(f"Error processing image {path}: {e}")
                    batch_images.append(
                        torch.zeros(3, 336, 336)
                    )  # Default tensor for CLIP input size

            if batch_images:
                batch_tensor = torch.stack(batch_images).to(self.device)
                with torch.no_grad():
                    batch_features = self.model.encode_image(batch_tensor)
                    batch_features = F.normalize(batch_features, p=2, dim=1)
                    embeddings.extend(batch_features.cpu().numpy())

        return np.array(embeddings, dtype=np.float32)


class RetrievalSystem:
    """Main retrieval system that coordinates all components"""

    def __init__(
        self,
        data_path: str = "data",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_gpu_faiss: bool = False,
    ):
        self.data_path = data_path
        self.device = device
        self.use_gpu_faiss = use_gpu_faiss
        self.retrievers: Dict[str, BaseRetriever] = {}
        self.queries: List[Dict] = []
        self.image_embeddings: Dict[str, Dict[int | str, np.ndarray]] = defaultdict(
            dict
        )
        self.image_paths: Dict[str, Dict[int | str, List[str]]] = defaultdict(dict)
        self.faiss_indices: Dict[str, faiss.Index] = {}

    def load_data(self) -> List[Dict]:
        """Load the Visual-RAG dataset"""
        print("Loading Visual-RAG dataset...")
        self.queries = []

        with jsonlines.open(
            os.path.join(self.data_path, "v2_anno.jsonl"), "r"
        ) as reader:
            for item in reader:
                self.queries.append(item)

        print(f"Loaded {len(self.queries)} queries")
        return self.queries

    def initialize_retrievers(self):
        """Initialize all three retriever models"""
        print("Initializing retriever models...")
        self.retrievers["CLIP"] = CLIPRetriever(self.device)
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
            for image_path_relative, _ in query_data["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path_relative)
                all_unique_image_paths_in_dataset.add(full_path)

        all_unique_image_paths_list = sorted(list(all_unique_image_paths_in_dataset))

        unique_embeddings = retriever.encode_images_batch(
            all_unique_image_paths_list, batch_size=batch_size
        )

        path_to_embedding_map = {
            path: unique_embeddings[i]
            for i, path in enumerate(all_unique_image_paths_list)
        }

        for query_idx, query_data in enumerate(
            tqdm(self.queries, desc=f"Processing queries with {retriever_name}")
        ):
            query_specific_embeddings_list = []
            query_specific_paths_list = []

            for image_path_relative, _ in query_data["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path_relative)
                if full_path in path_to_embedding_map:
                    query_specific_embeddings_list.append(
                        path_to_embedding_map[full_path]
                    )
                    query_specific_paths_list.append(full_path)

            if query_specific_embeddings_list:
                self.image_embeddings[retriever_name][query_idx] = np.vstack(
                    query_specific_embeddings_list
                ).astype(np.float32)
                self.image_paths[retriever_name][query_idx] = query_specific_paths_list

        # 글로벌 임베딩
        self.image_embeddings[retriever_name]["global"] = unique_embeddings
        self.image_paths[retriever_name]["global"] = all_unique_image_paths_list

        print(
            f"Extracted {len(unique_embeddings)} unique image embeddings using {retriever_name}"
        )

    def load_embeddings_and_paths(self, retriever_name):
        """
        Precomputed embeddings and paths from numpy/json files.
        """
        if retriever_name not in self.image_embeddings:
            self.image_embeddings[retriever_name] = {}
        if retriever_name not in self.image_paths:
            self.image_paths[retriever_name] = {}

        # --- 글로벌 임베딩 로드 ---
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

        # --- 종별 임베딩 로드 ---
        for q_idx in tqdm(
            range(len(self.queries)),
            desc=f"Loading species-specific embeddings for {retriever_name}",
        ):
            species_embeddings_file = os.path.join(
                self.data_path,
                f"{retriever_name.lower()}_species_{q_idx}_embeddings.npy",
            )
            species_paths_file = os.path.join(
                self.data_path, f"{retriever_name.lower()}_species_{q_idx}_paths.json"
            )

            if os.path.exists(species_embeddings_file) and os.path.exists(
                species_paths_file
            ):
                self.image_embeddings[retriever_name][q_idx] = safe_numpy_load(
                    species_embeddings_file
                )
                with open(species_paths_file, "r", encoding="utf-8") as f:
                    self.image_paths[retriever_name][q_idx] = json.load(f)
            else:
                # species-specific 파일이 없으면 오류 메시지를 출력하고, 기본 임베딩 (글로벌 또는 더미)으로 폴백
                print(
                    f"Warning: Species-specific embeddings for query_idx {q_idx} not found. Falling back to global embeddings for this query."
                )
                self.image_embeddings[retriever_name][q_idx] = self.image_embeddings[
                    retriever_name
                ]["global"]
                self.image_paths[retriever_name][q_idx] = self.image_paths[
                    retriever_name
                ]["global"]

        print(
            f"Loaded species-specific embeddings for {len(self.queries)} queries for {retriever_name}."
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

        # Inner product for cosine similarity with L2-normalized vectors
        index_cpu = faiss.IndexFlatIP(dimension)

        # Normalize embeddings *before* adding to index
        faiss.normalize_L2(embeddings)

        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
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
            self.faiss_indices[retriever_name] = faiss.index_cpu_to_gpu(res, 0, index)
        else:
            self.faiss_indices[retriever_name] = index

        print(
            f"FAISS index for {retriever_name} loaded with {self.faiss_indices[retriever_name].ntotal} vectors."
        )

    def search_global(
        self, retriever_name: str, text_query: str, k: int = 5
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

        query_embedding_2d = self.retrievers[retriever_name].encode_text(text_query)
        faiss.normalize_L2(query_embedding_2d)

        index = self.faiss_indices[retriever_name]
        scores, indices = index.search(query_embedding_2d, k)

        all_paths = self.image_paths[retriever_name]["global"]
        retrieved_paths = [all_paths[idx] for idx in indices[0]]

        return retrieved_paths, scores[0]

    def search_within_species(
        self, retriever_name: str, text_query: str, query_idx: int, k: int = 10
    ) -> Tuple[List[str], np.ndarray]:
        """
        Search within a specific species corpus D_s(q) using dynamic FAISS index.
        """
        retriever = self.retrievers[retriever_name]

        species_embeddings = self.image_embeddings[retriever_name].get(query_idx)
        species_paths = self.image_paths[retriever_name].get(query_idx)

        if species_embeddings is None or len(species_embeddings) == 0:
            print(
                f"No species embeddings found for query_idx {query_idx} with {retriever_name}. Returning empty results."
            )
            return [], np.array([])

        if species_embeddings.dtype != np.float32:
            species_embeddings = species_embeddings.astype(np.float32)

        query_embedding_2d = retriever.encode_text(text_query)
        faiss.normalize_L2(query_embedding_2d)

        dimension = species_embeddings.shape[1]
        temp_faiss_index_cpu = faiss.IndexFlatIP(dimension)

        species_embeddings_normalized = np.copy(species_embeddings)
        faiss.normalize_L2(species_embeddings_normalized)

        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            temp_faiss_index = faiss.index_cpu_to_gpu(res, 0, temp_faiss_index_cpu)
        else:
            temp_faiss_index = temp_faiss_index_cpu

        temp_faiss_index.add(species_embeddings_normalized)
        distances, indices = temp_faiss_index.search(query_embedding_2d, k)

        top_k_indices_in_species_embeddings = indices[0]
        actual_scores = distances[0]
        retrieved_paths = [
            species_paths[idx] for idx in top_k_indices_in_species_embeddings
        ]

        return retrieved_paths, actual_scores


if __name__ == "__main__":
    from src.mllm import MLLM

    # Example usage
    retrieval_name = "CLIP"
    retrieval_system = RetrievalSystem()

    # Load data
    queries = retrieval_system.load_data()

    # Initialize retrievers
    retrieval_system.initialize_retrievers()

    # Extract embeddings for CLIP (as example)
    retrieval_system.load_embeddings_and_paths(retrieval_name)
    retrieval_system.load_faiss_index(retrieval_name, "data")

    # mllm
    mllm_models = MLLM("Qwen2.5-VL-7B-Instruct", retrieval_system.device)

    # Example search (쿼리 하나로만 추론 테스트)
    if queries:
        first_query = queries[0]
        print(f"Query: {first_query['question']}")

        # Search within species
        retrieved_paths, scores = retrieval_system.search_within_species(
            "CLIP", first_query["question"], 0, k=5
        )

        print(f"Retrieved {len(retrieved_paths)} images")
        for i, (path, score) in enumerate(zip(retrieved_paths, scores)):
            print(f"{i+1}. {path} (score: {score:.4f})")

        for mode in ["zero_shot", "single_gt_clue", "multi-image"]:
            rag_out = mllm_models.generate_answer(
                first_query["question"], retrieved_paths, mode
            )
            print(f"{mode} -> {rag_out}")
