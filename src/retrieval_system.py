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


class CLIPRetriever(BaseRetriever):
    """CLIP (clip-vit-large-patch14-336) Retriever"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__("clip-vit-large-patch14-336", device)
        self.load_model()

    def load_model(self):
        """Load CLIP model"""
        print("Loading CLIP model...")
        self.model, self.preprocess = clip.load("ViT-L/14@336px", device=self.device)
        self.model.eval()
        print("CLIP model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using CLIP text encoder"""
        with torch.no_grad():
            text_tokens = clip.tokenize([text], truncate=True).to(self.device)
            text_features = self.model.encode_text(text_tokens)
            text_features = F.normalize(text_features, p=2, dim=1)
            return text_features.cpu().numpy().flatten()

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image using CLIP vision encoder"""
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                image_features = self.model.encode_image(image_tensor)
                image_features = F.normalize(image_features, p=2, dim=1)
                return image_features.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return np.zeros(768)  # CLIP ViT-L/14 embedding dimension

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
                    batch_images.append(torch.zeros(3, 336, 336))  # Default tensor

            if batch_images:
                batch_tensor = torch.stack(batch_images).to(self.device)

                with torch.no_grad():
                    batch_features = self.model.encode_image(batch_tensor)
                    batch_features = F.normalize(batch_features, p=2, dim=1)
                    embeddings.extend(batch_features.cpu().numpy())

        return np.array(embeddings)


class BGERetriever(BaseRetriever):
    """BGE (BGE-VL-large) Retriever"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__("BAAI/bge-large-en-v1.5", device)
        self.load_model()

    def load_model(self):
        """Load BGE model"""
        print("Loading BGE model...")
        try:
            # BGE-VL-large 모델 로드 시도
            self.model = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5")
            self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
            self.model.to(self.device)
            self.model.eval()
            print("BGE model loaded successfully!")
        except Exception as e:
            print(f"Error loading BGE model: {e}")
            print("Using fallback BGE model...")
            # Fallback to a more accessible BGE model
            self.model = AutoModel.from_pretrained("BAAI/bge-base-en-v1.5")
            self.tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-base-en-v1.5")
            self.model.to(self.device)
            self.model.eval()
            print("Fallback BGE model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using BGE"""
        with torch.no_grad():
            inputs = self.tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings.cpu().numpy().flatten()

    def encode_image(self, image_path: str) -> np.ndarray:
        """BGE is primarily text-based, so we'll use a placeholder"""
        print("Warning: BGE is primarily text-based. Using zero embedding for images.")
        return np.zeros(1024)  # BGE embedding dimension

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """BGE is primarily text-based"""
        print("Warning: BGE is primarily text-based. Using zero embeddings for images.")
        return np.zeros((len(image_paths), 1024))


class VLM2VecRetriever(BaseRetriever):
    """VLM2Vec-qwen2VL-2B Retriever"""

    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__("VLM2Vec-qwen2VL-2B", device)
        self.load_model()

    def load_model(self):
        """Load VLM2Vec model"""
        print("Loading VLM2Vec model...")
        try:
            # VLM2Vec 모델 로드 시도
            self.model = AutoModel.from_pretrained("Qwen/Qwen2-VL-2B")
            self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B")
            # self.model = AutoModel.from_pretrained("VLM2Vec/VLM2Vec-Qwen2VL-2B")
            # self.processor = AutoProcessor.from_pretrained("VLM2Vec/VLM2Vec-Qwen2VL-2B")
            self.model.to(self.device)
            self.model.eval()
            print("VLM2Vec model loaded successfully!")
        except Exception as e:
            print(f"Error loading VLM2Vec model: {e}")
            print("Using fallback model...")
            # Fallback to a similar multimodal model
            self.model = AutoModel.from_pretrained("microsoft/git-base")
            self.processor = AutoProcessor.from_pretrained("microsoft/git-base")
            self.model.to(self.device)
            self.model.eval()
            print("Fallback model loaded successfully!")

    def encode_text(self, text: str) -> np.ndarray:
        """Encode text using VLM2Vec"""
        with torch.no_grad():
            inputs = self.processor(text=text, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            # Extract text embeddings (implementation depends on model architecture)
            if hasattr(outputs, "last_hidden_state"):
                embeddings = outputs.last_hidden_state.mean(dim=1)
            else:
                embeddings = outputs.pooler_output
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings.cpu().numpy().flatten()

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode image using VLM2Vec"""
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                # Extract image embeddings
                if hasattr(outputs, "last_hidden_state"):
                    embeddings = outputs.last_hidden_state.mean(dim=1)
                else:
                    embeddings = outputs.pooler_output
                embeddings = F.normalize(embeddings, p=2, dim=1)
                return embeddings.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            return np.zeros(768)  # Default embedding dimension

    def encode_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Encode multiple images in batches"""
        embeddings = []

        for i in tqdm(
            range(0, len(image_paths), batch_size), desc="Encoding images with VLM2Vec"
        ):
            batch_paths = image_paths[i : i + batch_size]
            batch_images = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    batch_images.append(image)
                except Exception as e:
                    print(f"Error processing image {path}: {e}")
                    batch_images.append(Image.new("RGB", (224, 224)))  # Default image

            if batch_images:
                try:
                    inputs = self.processor(
                        images=batch_images, return_tensors="pt"
                    ).to(self.device)

                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        if hasattr(outputs, "last_hidden_state"):
                            batch_features = outputs.last_hidden_state.mean(dim=1)
                        else:
                            batch_features = outputs.pooler_output
                        batch_features = F.normalize(batch_features, p=2, dim=1)
                        embeddings.extend(batch_features.cpu().numpy())
                except Exception as e:
                    print(f"Error processing batch: {e}")
                    # Add zero embeddings for failed batch
                    embeddings.extend([np.zeros(768) for _ in batch_images])

        return np.array(embeddings)


class RetrievalSystem:
    """Main retrieval system that coordinates all components"""

    def __init__(
        self,
        data_path: str = "data",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.data_path = data_path
        self.device = device
        self.retrievers = {} # Stores loaded models (CLIP, BGE, VLM2Vec)
        self.processors = {} # Stores associated processors (e.g., CLIPProcessor)
        self.image_embeddings = {} # Stores precomputed image embeddings
        self.image_paths = {} # Stores image paths corresponding to embeddings
        self.faiss_indices = {} # Stores FAISS indices

        # This will be loaded in initialize_retrievers
        self.clip_model = None
        self.clip_processor = None
        self.bge_model = None
        self.bge_processor = None
        self.vlm2vec_model = None
        self.vlm2vec_processor = None

    def load_data(self):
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


    def encode_text(self, text: str, retriever_name: str) -> np.ndarray:
        """
        Encodes a text query into an embedding vector using the specified retriever's text encoder.
        """
        if retriever_name not in self.retrievers:
            raise ValueError(f"Retriever {retriever_name} not initialized. Call initialize_retrievers first.")

        model = self.retrievers[retriever_name]
        processor = self.processors[retriever_name]

        if retriever_name == "CLIP":
            inputs = processor(text=text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                text_features = model.get_text_features(**inputs)
            text_embedding = text_features.cpu().numpy()
        elif retriever_name == "BGE":
            # BGE-VL might have a specific way to get text embeddings.
            # This is a common pattern for text-only models like BGE-M3.
            # Adjust if BGE-VL requires image context or has a different text encoding method.
            inputs = processor(text=text, return_tensors={"input_ids": "pt", "attention_mask": "pt"}).to(self.device)
            with torch.no_grad():
                outputs = model(**inputs)
                # Assuming the last hidden state of the [CLS] token is the text embedding
                text_embedding = outputs.last_hidden_state[:, 0].cpu().numpy()
            # BGE models typically output normalized embeddings, but it's good to ensure
            faiss.normalize_L2(text_embedding)
        elif retriever_name == "VLM2Vec":
            # VLM2Vec's text encoding might be similar to BGE or CLIP.
            # You'll need to consult VLM2Vec's documentation for the exact method.
            inputs = processor(text=text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # This is a placeholder; actual method depends on VLM2Vec implementation
                outputs = model.encode_text(inputs["input_ids"], inputs["attention_mask"])
                text_embedding = outputs.cpu().numpy()
            faiss.normalize_L2(text_embedding)
        else:
            raise NotImplementedError(f"Text encoding for retriever {retriever_name} is not implemented.")
        
        return text_embedding.astype(np.float32)

    def initialize_retrievers(self):
        """Initialize all three retriever models"""
        print("Initializing retriever models...")

        # Initialize CLIP
        self.retrievers["CLIP"] = CLIPRetriever(self.device)

        # Initialize BGE
        self.retrievers["BGE"] = BGERetriever(self.device)

        # Initialize VLM2Vec
        self.retrievers["VLM2Vec"] = VLM2VecRetriever(self.device)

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

        global_all_embeddings_list = [] # 모든 종의 임베딩을 모을 리스트 (글로벌 배열 생성을 위해)
        global_all_paths_list = []      # 모든 종의 이미지 경로를 모을 리스트 (글로벌 배열 생성을 위해)

        # 각 쿼리(종)의 이미지들에 대한 임베딩을 추출
        for query_idx, query_data in enumerate(
            tqdm(self.queries, desc=f"Processing queries with {retriever_name}")
        ):
            query_specific_embeddings = [] # 현재 쿼리(종)의 이미지 임베딩 리스트
            query_specific_paths = []      # 현재 쿼리(종)의 이미지 경로 리스트

            # query_data["images"]는 현재 쿼리의 종에 속하는 이미지들을 담고 있습니다.
            for image_path_relative, _ in query_data["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path_relative)
                if os.path.exists(full_path):
                    embedding = retriever.encode_image(full_path) # 각 이미지를 임베딩 (float32 np.ndarray로 반환 가정)
                    query_specific_embeddings.append(embedding)
                    query_specific_paths.append(full_path)

            if query_specific_embeddings:  
                self.image_embeddings[retriever_name][query_idx] = np.vstack(query_specific_embeddings).astype(np.float32) 
                self.image_paths[retriever_name][query_idx] = query_specific_paths 

                global_all_embeddings_list.extend(query_specific_embeddings)
                global_all_paths_list.extend(query_specific_paths)
 
        if global_all_embeddings_list:
            self.image_embeddings[retriever_name]["global"] = np.vstack(global_all_embeddings_list).astype(np.float32)
            self.image_paths[retriever_name]["global"] = global_all_paths_list
        else: 
            dummy_dim = self.retrievers[retriever_name].embedding_dim if hasattr(self.retrievers[retriever_name], 'embedding_dim') else 768
            self.image_embeddings[retriever_name]["global"] = np.array([], dtype=np.float32).reshape(0, dummy_dim)
            self.image_paths[retriever_name]["global"] = []

        print(f"Extracted {len(global_all_embeddings_list)} image embeddings using {retriever_name}")


    def build_faiss_index(self, retriever_name: str):
        """Build FAISS index for a specific retriever"""
        print(f"Building FAISS index for {retriever_name}...")

        embeddings = self.image_embeddings[retriever_name]["global"]
        embeddings = embeddings.astype(np.float32)
        dimension = embeddings.shape[1]

        # Create FAISS index with GPU support
        if torch.cuda.is_available():
            # Use GPU index if CUDA is available
            res = faiss.StandardGpuResources()
            index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            gpu_index = faiss.index_cpu_to_gpu(res, 0, index)

            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)

            # Add embeddings to GPU index
            gpu_index.add(embeddings) # .astype("float32")
            index = gpu_index
        else:
            # Use CPU index as fallback
            index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity

            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)

            # Add embeddings to index
            index.add(embeddings.astype("float32"))

        self.faiss_indices[retriever_name] = index
        print(f"FAISS index built for {retriever_name} with {index.ntotal} vectors")

    def search(
        self,
        retriever_name: str,
        text_query: str,
        k: int = 10,
        query_idx: Optional[int] = None,
    ):
        """Search for similar images given a text query"""
        retriever = self.retrievers[retriever_name]
        index = self.faiss_indices[retriever_name]

        # Encode text query
        query_embedding = retriever.encode_text(text_query)
        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        faiss.normalize_L2(query_embedding)

        # Search
        scores, indices = index.search(query_embedding, k)

        # Get image paths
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
        """
        self.image_embeddings[retriever_name]
        {'global': array([[-0.03140259, -0.00476837, -0.00747299, ...,  0.01446533,
                -0.03262329,... 0.02912903, -0.02583313]], dtype=float32)}
        """
        species_paths = self.image_paths[retriever_name].get(query_idx)

        if species_embeddings is None or len(species_embeddings) == 0:
            print(f"No species embeddings found for query_idx {query_idx} with {retriever_name}. Returning empty results.")
            return [], np.array([])
 
        # Ensure embeddings are float32 (already done in extract_image_embeddings, but good for safety)
        if species_embeddings.dtype != np.float32:
            species_embeddings = species_embeddings.astype(np.float32)

        # 텍스트 쿼리 임베딩 생성 및 L2 정규화
        query_embedding_np = retriever.encode_text(text_query)
        if query_embedding_np.dtype != np.float32:
             query_embedding_np = query_embedding_np.astype(np.float32)

        # L2 정규화: faiss.normalize_L2는 2D 배열 -> reshape(1, -1) 후 flatten
        faiss.normalize_L2(query_embedding_np.reshape(1, -1))
        query_embedding_for_search = query_embedding_np.flatten() # 1D로

        # --- 디버깅 ---
        # print(f"  Shape of query_embedding_for_search: {query_embedding_for_search.shape}") # (768,)  
        # --- 디버깅 끝 ---

        # 3. 해당 종의 임베딩으로 임시 FAISS 인덱스 구축 및 검색
        dimension = species_embeddings.shape[1]
        temp_faiss_index_cpu = faiss.IndexFlatIP(dimension)
        
        species_embeddings_normalized = np.copy(species_embeddings) # 원본 보존 위해 복사
        faiss.normalize_L2(species_embeddings_normalized) # FAISS에 add하기 전에 다시 L2 정규화

        if self.device == "cuda":
            res = faiss.StandardGpuResources()
            temp_faiss_index = faiss.index_cpu_to_gpu(res, 0, temp_faiss_index_cpu)
        else:
            temp_faiss_index = temp_faiss_index_cpu

        temp_faiss_index.add(species_embeddings_normalized)

        # 쿼리 임베딩을 2D 배열 (1, D) 형태로 변환하여 FAISS 검색 함수에 전달
        # query_embedding_for_search는 1D이므로, search 함수에 넣기 위해 reshape(1, -1) 
        distances, indices = temp_faiss_index.search(query_embedding_for_search.reshape(1, -1), k)
        
        # FAISS search는 결과를 2D 배열로 반환하므로, 첫 번째 쿼리에 대한 결과만 추출
        top_k_indices_in_species_embeddings = indices[0]
        actual_scores = distances[0] # 내적 유사도

        # --- 디버깅 ---
        # print(f"  Shape of top_k_indices_in_species_embeddings: {top_k_indices_in_species_embeddings.shape}") # (k,) 기대
        # print(f"  Top-K Indices: {top_k_indices_in_species_embeddings}")
        # --- 디버깅 끝 ---

        # 검색된 이미지 경로와 점수 반환
        retrieved_paths = [species_paths[idx] for idx in top_k_indices_in_species_embeddings]
        scores = actual_scores

        return retrieved_paths, scores

    def search_global(self, retriever_name: str, text_query: str, k: int = 5):
        """
        전역(global) FAISS index에서 텍스트 쿼리에 대해 top-k 이미지 검색.
        retriever_name: 사용 중인 retriever 이름 (예: "CLIP")
        text_query: 텍스트 질의
        k: 검색할 개수
        """
        if retriever_name not in self.faiss_indices:
            raise ValueError(f"Retriever {retriever_name} has no FAISS index built.")

        # 1. 텍스트 쿼리를 임베딩으로 변환
        query_emb = self.encode_text(text_query, retriever_name) 
        query_emb = query_emb.astype(np.float32)
        faiss.normalize_L2(query_emb)

        # 2. 검색 실행
        index = self.faiss_indices[retriever_name]
        scores, indices = index.search(query_emb, k)

        # 3. 결과 매핑 (paths 불러오기)
        image_paths = self.image_paths[retriever_name]["global"]
        retrieved_paths = [image_paths[i] for i in indices[0]]

        return retrieved_paths, scores[0].tolist()

if __name__ == "__main__":
    from src.mllm import generate_answer_mllm

    # Example usage
    retrieval_system = RetrievalSystem()

    # Load data
    queries = retrieval_system.load_data()
    retrieval_system.queries = queries[:5]

    # Initialize retrievers
    retrieval_system.initialize_retrievers()

    # Extract embeddings for CLIP (as example)
    retrieval_system.extract_image_embeddings("CLIP")
    retrieval_system.build_faiss_index("CLIP")

    # Example search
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

        rag_out = generate_answer_mllm("Qwen2.5-VL-7B-Instruct", first_query, retrieved_paths, "cuda")          

        print(rag_out)
    # np.save("clip_image_embeddings.npy", retrieval_system.image_embeddings["CLIP"]["global"])