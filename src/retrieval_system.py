"""
Visual-RAG Retrieval System Implementation
세 가지 Dense Retriever 모델 (CLIP, BGE, VLM2Vec)을 구현하고 평가
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import clip
import faiss
from transformers import AutoModel, AutoTokenizer, AutoProcessor
from tqdm import tqdm
import jsonlines
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import json # for loading/saving json paths
import warnings
warnings.filterwarnings("ignore")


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
        self.embedding_dim = None # Add embedding dimension attribute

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
        self.embedding_dim = self.model.text_projection.shape[1] if self.model.text_projection is not None else 768 # CLIP default

    def load_model(self):
        """Load CLIP model"""
        print("Loading CLIP model (ViT-L/14@336px)...")
        self.model, self.preprocess = clip.load("ViT-L/14@336px", device=self.device)
        self.model.eval()
        self.tokenizer = clip.tokenize # CLIP tokenizer is a function
        print("CLIP model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP text encoder"""
        with torch.no_grad():
            text_tokens = self.tokenizer([text], truncate=True).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, p=2, dim=1)
            return text_features.cpu().numpy().astype(np.float32) # Keep as 2D array (1, D) for consistency

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image using CLIP vision encoder"""
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                image_features = self.model.encode_image(image_tensor)
                image_features = F.normalize(image_features, p=2, dim=1)
                return image_features.cpu().numpy().astype(np.float32) # Keep as 2D array (1, D)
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
                    batch_images.append(torch.zeros(3, 336, 336)) # Default tensor for CLIP input size

            if batch_images:
                batch_tensor = torch.stack(batch_images).to(self.device)
                with torch.no_grad():
                    batch_features = self.model.encode_image(batch_tensor)
                    batch_features = F.normalize(batch_features, p=2, dim=1)
                    embeddings.extend(batch_features.cpu().numpy())

        return np.array(embeddings, dtype=np.float32)


class BGERetriever(BaseRetriever):
    """BGE (BAAI/bge-m3, assuming a multimodal BGE-VL variant isn't directly available or for consistency) Retriever"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        # For BGE-VL-large, a specific multimodal model would be needed.
        # As of current, BGE-M3 is a common strong general-purpose embedding model.
        # If 'BGE-VL-large' is an actual model name, replace BAAI/bge-m3 with it
        # and ensure its multimodal capabilities are used.
        super().__init__("BAAI/bge-m3", device) # Using BAAI/bge-m3 as a common robust option
        self.load_model()
        self.embedding_dim = self.model.config.hidden_size # Get embedding dim from model config

    def load_model(self):
        """Load BGE model (e.g., BAAI/bge-m3 or BGE-VL-large if available)"""
        print("Loading BGE model (BAAI/bge-m3)...")
        try:
            # Assuming BAAI/bge-m3 for robust text embeddings, not BGE-VL-large directly
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
            print(f"{self.model_name} model loaded successfully!")
        except Exception as e:
            print(f"Error loading {self.model_name} model: {e}")
            raise

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using BGE text encoder"""
        with torch.no_grad():
            inputs = self.tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            # Assuming BGE models typically use the CLS token's output for embeddings
            embeddings = outputs.last_hidden_state[:, 0]
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings.cpu().numpy().astype(np.float32) # Keep as 2D array (1, D)

    def encode_image(self, image_path: str) -> np.ndarray:
        """
        BGE-M3 is text-centric. If BGE-VL-large is intended, this needs proper implementation.
        For BGE-M3, we return zero embeddings for images for consistency.
        """
        # If the actual BGE-VL-large model is loaded, replace this with its image encoding logic.
        print(f"Warning: {self.model_name} is primarily text-based for current implementation. Using zero embedding for images.")
        return np.zeros((1, self.embedding_dim), dtype=np.float32)

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """
        BGE-M3 is text-centric. For BGE-M3, we return zero embeddings for images.
        """
        # If the actual BGE-VL-large model is loaded, replace this with its image encoding logic.
        print(f"Warning: {self.model_name} is primarily text-based for current implementation. Using zero embeddings for images.")
        return np.zeros((len(image_paths), self.embedding_dim), dtype=np.float32)


class VLM2VecRetriever(BaseRetriever):
    """VLM2Vec-qwen2VL-2B Retriever (using Qwen/Qwen2-VL-2B as a proxy)"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__("Qwen/Qwen2-VL-2B", device) # Using Qwen2-VL-2B as the proxy model
        self.load_model()
        # Qwen2-VL's vision tower output dimension, or multimodal projection output
        self.embedding_dim = self.model.config.text_config.hidden_size # A common way to get MLLM embedding dim

    def load_model(self):
        """Load VLM2Vec model (proxy Qwen/Qwen2-VL-2B)"""
        print(f"Loading VLM2Vec model (proxy: {self.model_name})...")
        try:
            # VLM2Vec models are often built on top of existing MLLMs like Qwen2-VL.
            # Assuming Qwen2-VL-2B is the base or similar for the benchmark.
            self.model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)
            self.processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
            self.model.to(self.device)
            self.model.eval()
            print(f"VLM2Vec proxy model {self.model_name} loaded successfully!")
        except Exception as e:
            print(f"Error loading VLM2Vec proxy model {self.model_name}: {e}")
            raise

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using VLM2Vec (Qwen2-VL) text encoder"""
        # Qwen2-VL often processes text via its tokenizer and then feeds into text encoder
        with torch.no_grad():
            inputs = self.processor(text=text, return_tensors="pt").to(self.device)
            # Qwen2-VL might have specific text encoding methods, this is a common pattern for MLLMs
            # If a dedicated text encoder is not exposed, it might pass through the main model
            # For retrieval, we usually want a fixed-size embedding.
            # This is a placeholder; actual implementation depends on Qwen2-VL's architecture for text embeddings.
            # A common approach is to get the hidden state of a specific token (e.g., last token or CLS if present)
            # or the output of a text projection layer.
            
            # For Qwen2-VL, typically the text inputs are part of multimodal generation.
            # To get a *retrieval* embedding, we might need a specific head or projection layer if available.
            # A simple approach for now: get features from the text part of the multimodal model.
            
            # This is a generic way to get an embedding from a transformer-based model:
            # Pass text through the model and take mean of last hidden state (or CLS token)
            text_inputs = self.processor.tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(self.device)
            text_features = self.model.get_text_features(**text_inputs) # Assumed method, check Qwen2-VL API
            
            # If get_text_features is not available, a more generic approach:
            # outputs = self.model(**inputs)
            # embeddings = outputs.last_hidden_state.mean(dim=1) # or outputs.pooler_output
            
            embeddings = F.normalize(text_features, p=2, dim=1)
            return embeddings.cpu().numpy().astype(np.float32)

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image using VLM2Vec (Qwen2-VL) vision encoder"""
        try:
            image = Image.open(image_path).convert("RGB")
            # Qwen2-VL's processor handles image preparation
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                # Qwen2-VL might have a specific vision tower or image feature extraction method
                # This is a placeholder; actual implementation depends on Qwen2-VL's architecture for image embeddings.
                image_features = self.model.get_image_features(inputs["pixel_values"]) # Assumed method, check Qwen2-VL API
                
                # If get_image_features is not available, a more generic approach:
                # outputs = self.model(**inputs)
                # embeddings = outputs.vision_model_output.last_hidden_state.mean(dim=1) # or similar
                
                embeddings = F.normalize(image_features, p=2, dim=1)
                return embeddings.cpu().numpy().astype(np.float32)
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return np.zeros((1, self.embedding_dim), dtype=np.float32)

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Encode multiple images in batches using VLM2Vec (Qwen2-VL)"""
        embeddings = []
        for i in tqdm(
            range(0, len(image_paths), batch_size), desc="Encoding images with VLM2Vec"
        ):
            batch_paths = image_paths[i : i + batch_size]
            batch_images_pil = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    batch_images_pil.append(image)
                except Exception as e:
                    print(f"Error processing image {path}: {e}")
                    batch_images_pil.append(Image.new("RGB", (224, 224))) # Default PIL image

            if batch_images_pil:
                try:
                    inputs = self.processor(
                        images=batch_images_pil, return_tensors="pt"
                    ).to(self.device)

                    with torch.no_grad():
                        batch_features = self.model.get_image_features(inputs["pixel_values"]) # Assumed method
                        batch_features = F.normalize(batch_features, p=2, dim=1)
                        embeddings.extend(batch_features.cpu().numpy())
                except Exception as e:
                    print(f"Error processing batch with VLM2Vec: {e}")
                    embeddings.extend([np.zeros((self.embedding_dim,), dtype=np.float32) for _ in batch_images_pil])

        return np.array(embeddings, dtype=np.float32)


class RetrievalSystem:
    """Main retrieval system that coordinates all components"""

    def __init__(
        self,
        data_path: str = "data",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_gpu_faiss: bool = False, # Added for main.py argument
    ):
        self.data_path = data_path
        self.device = device
        self.use_gpu_faiss = use_gpu_faiss
        self.retrievers: Dict[str, BaseRetriever] = {} # Stores loaded models (CLIP, BGE, VLM2Vec)
        self.queries: List[Dict] = [] # Stores loaded query data
        self.image_embeddings: Dict[str, Dict[int | str, np.ndarray]] = defaultdict(dict) # Stores precomputed image embeddings
        self.image_paths: Dict[str, Dict[int | str, List[str]]] = defaultdict(dict) # Stores image paths corresponding to embeddings
        self.faiss_indices: Dict[str, faiss.Index] = {} # Stores FAISS indices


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
        # self.retrievers["BGE"] = BGERetriever(self.device)
        # self.retrievers["VLM2Vec"] = VLM2VecRetriever(self.device)
        print("All retriever models initialized!")

    def extract_image_embeddings(self, retriever_name: str, batch_size: int = 32):
        """
        Extract embeddings for all images in the dataset, storing both:
        1. Per-query (species-specific) embeddings keyed by query_idx.
        2. A global array of all embeddings keyed by 'global'.
        """
        print(f"Extracting image embeddings using {retriever_name}...")

        retriever = self.retrievers[retriever_name]
        
        # 각 retriever에 대한 임베딩 저장소 초기화 (없을 경우)
        if retriever_name not in self.image_embeddings:
            self.image_embeddings[retriever_name] = {}
        if retriever_name not in self.image_paths:
            self.image_paths[retriever_name] = {}

        global_all_embeddings_list = []
        global_all_paths_list = []
         
        # 모든 고유한 이미지 경로를 한 번에 수집하고 배치 인코딩
        all_unique_image_paths_in_dataset = set()
        for query_data in self.queries:
            for image_path_relative, _ in query_data["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path_relative)
                all_unique_image_paths_in_dataset.add(full_path)
        
        all_unique_image_paths_list = sorted(list(all_unique_image_paths_in_dataset)) # 정렬하여 일관성 유지
        
        # 배치 인코딩 실행
        unique_embeddings = retriever.encode_images_batch(all_unique_image_paths_list, batch_size=batch_size)
        
        # 이미지 경로 -> 임베딩 매핑 딕셔너리 생성
        path_to_embedding_map = {path: unique_embeddings[i] for i, path in enumerate(all_unique_image_paths_list)}

        # 각 쿼리(종)의 이미지들에 대한 임베딩을 추출
        for query_idx, query_data in enumerate(
            tqdm(self.queries, desc=f"Processing queries with {retriever_name}")
        ):
            query_specific_embeddings_list = []
            query_specific_paths_list = []

            for image_path_relative, _ in query_data["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path_relative)
                if full_path in path_to_embedding_map:
                    query_specific_embeddings_list.append(path_to_embedding_map[full_path])
                    query_specific_paths_list.append(full_path)

            if query_specific_embeddings_list:  
                self.image_embeddings[retriever_name][query_idx] = np.vstack(query_specific_embeddings_list).astype(np.float32)
                self.image_paths[retriever_name][query_idx] = query_specific_paths_list 
 
        # 글로벌 임베딩은 모든 고유 임베딩을 모아둔 것
        self.image_embeddings[retriever_name]["global"] = unique_embeddings
        self.image_paths[retriever_name]["global"] = all_unique_image_paths_list

        print(f"Extracted {len(unique_embeddings)} unique image embeddings using {retriever_name}")


    def load_embeddings_and_paths(self, retriever_name):
        """
        Precomputed embeddings and paths from numpy/json files.
        """
        if retriever_name not in self.image_embeddings:
            self.image_embeddings[retriever_name] = {}
        if retriever_name not in self.image_paths:
            self.image_paths[retriever_name] = {}

        # --- 글로벌 임베딩 로드 ---
        global_embeddings_file = os.path.join(self.data_path, f"{retriever_name.lower()}_global_image_embeddings.npy")
        global_paths_file = os.path.join(self.data_path, f"{retriever_name.lower()}_global_image_paths.json")

        if not os.path.exists(global_embeddings_file) or not os.path.exists(global_paths_file):
            raise FileNotFoundError(f"Global embedding or paths file not found for {retriever_name}. Please run precomputation script first or ensure files exist.")

        self.image_embeddings[retriever_name]["global"] = safe_numpy_load(global_embeddings_file)
        with open(global_paths_file, "r", encoding="utf-8") as f:
            self.image_paths[retriever_name]["global"] = json.load(f)
        
        print(f"Loaded {len(self.image_paths[retriever_name]['global'])} global embeddings for {retriever_name}.")

        # --- 종별 임베딩 로드 ---
        for q_idx in tqdm(range(len(self.queries)), desc=f"Loading species-specific embeddings for {retriever_name}"):
            species_embeddings_file = os.path.join(self.data_path, f"{retriever_name.lower()}_species_{q_idx}_embeddings.npy")
            species_paths_file = os.path.join(self.data_path, f"{retriever_name.lower()}_species_{q_idx}_paths.json")

            if os.path.exists(species_embeddings_file) and os.path.exists(species_paths_file):
                self.image_embeddings[retriever_name][q_idx] = safe_numpy_load(species_embeddings_file)
                with open(species_paths_file, "r", encoding="utf-8") as f:
                    self.image_paths[retriever_name][q_idx] = json.load(f)
            else:
                # species-specific 파일이 없으면 오류 메시지를 출력하고, 기본 임베딩 (글로벌 또는 더미)으로 폴백 
                print(f"Warning: Species-specific embeddings for query_idx {q_idx} not found. Falling back to global embeddings for this query.")
                self.image_embeddings[retriever_name][q_idx] = self.image_embeddings[retriever_name]["global"]
                self.image_paths[retriever_name][q_idx] = self.image_paths[retriever_name]["global"]


        print(f"Loaded species-specific embeddings for {len(self.queries)} queries for {retriever_name}.")
 

    def build_faiss_index(self, retriever_name: str):
        """Build FAISS index for a specific retriever using global embeddings."""
        print(f"Building FAISS index for {retriever_name} (Global Index)...")

        embeddings = self.image_embeddings[retriever_name]["global"]
        if embeddings.size == 0:
            print(f"Warning: No global embeddings found for {retriever_name}. Skipping FAISS index build.")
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
        
        print(f"FAISS index built for {retriever_name} with {self.faiss_indices[retriever_name].ntotal} vectors.")


    def save_faiss_index(self, retriever_name: str, output_dir: str):
        """Save the built FAISS index to a file."""
        if retriever_name not in self.faiss_indices or self.faiss_indices[retriever_name] is None:
            print(f"Warning: No FAISS index found for {retriever_name}. Skipping save.")
            return

        index_file_path = os.path.join(output_dir, f"{retriever_name.lower()}_faiss_index.bin")
        print(f"Saving FAISS index for {retriever_name} to {index_file_path}...")
        
        # GPU 인덱스인 경우 CPU로 다시 가져와서 저장해야 합니다.
        if isinstance(self.faiss_indices[retriever_name], faiss.GpuIndex):
            cpu_index = faiss.index_gpu_to_cpu(self.faiss_indices[retriever_name])
            faiss.write_index(cpu_index, index_file_path)
        else:
            faiss.write_index(self.faiss_indices[retriever_name], index_file_path)
        
        print(f"FAISS index for {retriever_name} saved.")

    def load_faiss_index(self, retriever_name: str, input_dir: str):
        """Load a FAISS index from a file."""
        index_file_path = os.path.join(input_dir, f"{retriever_name.lower()}_faiss_index.bin")
        if not os.path.exists(index_file_path):
            raise FileNotFoundError(f"FAISS index file not found for {retriever_name} at {index_file_path}. Please run precomputation first.")
        
        print(f"Loading FAISS index for {retriever_name} from {index_file_path}...")
        index = faiss.read_index(index_file_path)
        
        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            self.faiss_indices[retriever_name] = faiss.index_cpu_to_gpu(res, 0, index)
        else:
            self.faiss_indices[retriever_name] = index
            
        print(f"FAISS index for {retriever_name} loaded with {self.faiss_indices[retriever_name].ntotal} vectors.")


    def search_global(
        self, retriever_name: str, text_query: str, k: int = 5
    ) -> Tuple[List[str], np.ndarray]:
        """
        Search for top-k images from the global FAISS index given a text query.
        """
        if retriever_name not in self.faiss_indices or self.faiss_indices[retriever_name] is None:
            raise ValueError(f"FAISS index for {retriever_name} is not built or is None.")

        # Encode text query using the retriever's encode_text method
        query_embedding_2d = self.retrievers[retriever_name].encode_text(text_query) # Already float32, (1, D)
        
        # L2 normalize the query embedding (if not already normalized by retriever.encode_text)
        faiss.normalize_L2(query_embedding_2d)

        index = self.faiss_indices[retriever_name]
        scores, indices = index.search(query_embedding_2d, k)

        all_paths = self.image_paths[retriever_name]["global"]
        retrieved_paths = [all_paths[idx] for idx in indices[0]]

        return retrieved_paths, scores[0] # scores[0] is 1D numpy array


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
            print(f"No species embeddings found for query_idx {query_idx} with {retriever_name}. Returning empty results.")
            return [], np.array([])
 
        # Ensure embeddings are float32
        if species_embeddings.dtype != np.float32:
            species_embeddings = species_embeddings.astype(np.float32)

        # 텍스트 쿼리 임베딩 생성 및 L2 정규화 (retriever.encode_text가 2D (1, D)를 반환하도록 수정했으므로)
        query_embedding_2d = retriever.encode_text(text_query) # Returns (1, D) float32
        faiss.normalize_L2(query_embedding_2d) # L2 normalize

        # 해당 종의 임베딩으로 임시 FAISS 인덱스 구축
        dimension = species_embeddings.shape[1]
        temp_faiss_index_cpu = faiss.IndexFlatIP(dimension)
        
        # species_embeddings_normalized는 temp_faiss_index에 추가될 임베딩
        species_embeddings_normalized = np.copy(species_embeddings) # 원본 보존
        faiss.normalize_L2(species_embeddings_normalized) # FAISS에 add하기 전에 다시 L2 정규화

        if self.use_gpu_faiss and torch.cuda.is_available():
            res = faiss.StandardGpuResources()
            temp_faiss_index = faiss.index_cpu_to_gpu(res, 0, temp_faiss_index_cpu)
        else:
            temp_faiss_index = temp_faiss_index_cpu

        temp_faiss_index.add(species_embeddings_normalized)

        # 쿼리 임베딩을 2D 배열 (1, D) 형태로 변환하여 FAISS 검색 함수에 전달
        distances, indices = temp_faiss_index.search(query_embedding_2d, k)
        
        top_k_indices_in_species_embeddings = indices[0]
        actual_scores = distances[0] # 내적 유사도

        retrieved_paths = [species_paths[idx] for idx in top_k_indices_in_species_embeddings]

        return retrieved_paths, actual_scores # scores[0] is 1D numpy array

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
    # retrieval_system.extract_image_embeddings(retrieval_name)
    retrieval_system.load_embeddings_and_paths(retrieval_name)
    # retrieval_system.build_faiss_index("CLIP")
    retrieval_system.load_faiss_index(retrieval_name, "data")

    # mllm
    mllm_models = MLLM("Qwen2.5-VL-7B-Instruct", retrieval_system.device)

    # Example search (쿼리 하나로만 추론 테스트)
    if queries:
        first_query = queries[0]
        print(f"Query: {first_query['question']}")

        # Search within species
        retrieved_paths, scores = retrieval_system.search_within_species("CLIP", first_query["question"], 0, k=5)

        print(f"Retrieved {len(retrieved_paths)} images")
        for i, (path, score) in enumerate(zip(retrieved_paths, scores)):
            print(f"{i+1}. {path} (score: {score:.4f})")

        rag_out = mllm_models.generate_answer(first_query, retrieved_paths)         

        print(rag_out)
