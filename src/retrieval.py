"""T2IR Implementation (with CLIP)"""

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

from PIL import Image
from tqdm import tqdm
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

    def __init__(
        self, 
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        gpu_memory_fraction: float = 1.0,
        use_fp16: bool = False
    ):
        super().__init__("clip-vit-large-patch14-336", device)
        self.gpu_memory_fraction = gpu_memory_fraction
        self.use_fp16 = use_fp16
        self.load_model()
        self.embedding_dim = (
            self.model.text_projection.shape[1]
            if self.model.text_projection is not None
            else 768
        )  # CLIP default

    def load_model(self):
        """Load CLIP model"""
        print("Loading CLIP model (ViT-L/14@336px)...")
        
        # GPU 메모리 제한 설정
        if self.device == "cuda" and self.gpu_memory_fraction < 1.0:
            torch.cuda.set_per_process_memory_fraction(self.gpu_memory_fraction, 0)
            print(f"  → GPU 메모리 제한: {self.gpu_memory_fraction*100:.0f}%")
        
        self.model, self.preprocess = clip.load("ViT-L/14@336px", device=self.device)
        self.model.eval()
        
        # Mixed precision (FP16) 활성화
        if self.use_fp16 and self.device == "cuda":
            self.model = self.model.half()
            print("  → FP16 (Mixed Precision) 활성화 - 메모리 50% 절감")
        
        self.tokenizer = clip.tokenize
        print("CLIP model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP text encoder"""
        with torch.no_grad():
            text_tokens = self.tokenizer([text], truncate=True).to(self.device)
            
            # FP16 사용 시 autocast
            if self.use_fp16 and self.device == "cuda":
                with torch.cuda.amp.autocast():
                    text_features = self.model.encode_text(text_tokens)
            else:
                text_features = self.model.encode_text(text_tokens)
            
            text_features = F.normalize(text_features.float(), p=2, dim=1)
            return text_features.cpu().numpy().astype(np.float32)
    
    def encode_text_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode multiple texts in batches for GPU efficiency"""
        all_features = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            with torch.no_grad():
                text_tokens = self.tokenizer(batch_texts, truncate=True).to(self.device)
                
                # FP16 사용 시 autocast
                if self.use_fp16 and self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        text_features = self.model.encode_text(text_tokens)
                else:
                    text_features = self.model.encode_text(text_tokens)
                
                text_features = F.normalize(text_features.float(), p=2, dim=1)
                all_features.append(text_features.cpu().numpy().astype(np.float32))
            
            # GPU 메모리 정리
            if self.device == "cuda":
                torch.cuda.empty_cache()
        
        return np.vstack(all_features) if all_features else np.array([], dtype=np.float32)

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

    def search_focused(
        self, retriever_name: str, text_query: str, query_idx: int, k: int = 5
    ) -> Tuple[List[str], np.ndarray]:
        """
        집중된/정제된 쿼리로 검색 (Focused search with refined query).
        
        이 메서드는 재구성되거나 집중된 쿼리를 사용한 검색에 사용됩니다.
        현재는 global search와 동일하게 동작하지만, 향후 데이터셋이나
        메타데이터 기반 필터링을 추가할 수 있습니다.
        
        Args:
            retriever_name: Name of the retriever to use
            text_query: Refined/focused text query for searching
            query_idx: Index of the query in the dataset
            k: Number of results to retrieve
            
        Returns:
            (retrieved_paths, scores)
        """
        # For now, delegate to global search
        # In future, this can filter by dataset or other metadata
        return self.search_global(retriever_name, text_query, k)
    
    def search_by_dataset(
        self, retriever_name: str, text_query: str, dataset_name: str, k: int = 5
    ) -> Tuple[List[str], np.ndarray]:
        """
        특정 데이터셋 내에서만 검색
        
        Args:
            retriever_name: Name of the retriever to use
            text_query: Text query for searching
            dataset_name: Dataset to search in ('mscoco' or 'flickr')
            k: Number of results to retrieve
            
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
        
        # 1. 텍스트 임베딩
        query_embedding = self.retrievers[retriever_name].encode_text(text_query)
        faiss.normalize_L2(query_embedding)
        
        # 2. 전체 경로 및 임베딩 가져오기
        all_paths = self.image_paths[retriever_name]["global"]
        all_embeddings = self.image_embeddings[retriever_name]["global"]
        
        # 3. 데이터셋 필터링
        dataset_indices = [
            i for i, path in enumerate(all_paths) 
            if dataset_name.lower() in path.lower()
        ]
        
        if not dataset_indices:
            print(f"Warning: No images found for dataset '{dataset_name}'")
            return [], np.array([])
        
        # 4. 필터링된 임베딩으로 FAISS 인덱스 생성
        filtered_embeddings = all_embeddings[dataset_indices]
        filtered_embeddings = filtered_embeddings.astype(np.float32)
        
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        faiss.normalize_L2(filtered_embeddings)
        temp_index.add(filtered_embeddings)
        
        # 5. 검색
        scores, indices = temp_index.search(query_embedding, min(k, len(dataset_indices)))
        
        # 6. 원본 인덱스로 매핑
        retrieved_paths = [all_paths[dataset_indices[idx]] for idx in indices[0]]
        
        return retrieved_paths, scores[0]

    # # 검색 시 dataset 필터링 예시
    # def search_by_dataset(
    #     self, retriever_name: str, text_query: str, dataset_name: str, k: int = 5
    # ):
    #     query_emb = self.retrievers[retriever_name].encode_text(text_query)
    #     faiss.normalize_L2(query_emb)

    #     all_paths = self.image_paths[retriever_name]["global"]
    #     all_embs = self.image_embeddings[retriever_name]["global"]

    #     candidate_idx = [i for i, path in enumerate(all_paths) if dataset_name in path]
    #     candidate_embs = all_embs[candidate_idx]

    #     index = faiss.IndexFlatIP(candidate_embs.shape[1])
    #     faiss.normalize_L2(candidate_embs)
    #     index.add(candidate_embs)
    #     scores, indices = index.search(query_emb, k)
    #     retrieved_paths = [all_paths[candidate_idx[i]] for i in indices[0]]

    #     return retrieved_paths, scores[0]
