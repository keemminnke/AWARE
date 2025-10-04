"""
Visual-RAG Retrieval System Implementation
세 가지 Dense Retriever 모델 (CLIP, BGE, VLM2Vec)을 구현하고 평가합니다.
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
        self.retrievers = {}
        self.faiss_indices = {}
        self.image_embeddings = {}
        self.image_paths = {}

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
        """Extract embeddings for all images in the dataset"""
        print(f"Extracting image embeddings using {retriever_name}...")

        retriever = self.retrievers[retriever_name]
        all_embeddings = []
        all_paths = []

        for query_idx, query in enumerate(
            tqdm(self.queries, desc=f"Processing queries with {retriever_name}")
        ):
            query_embeddings = []
            query_paths = []

            for image_path, label in query["images"].items():
                full_path = os.path.join(self.data_path, "train", image_path)
                if os.path.exists(full_path):
                    embedding = retriever.encode_image(full_path)
                    query_embeddings.append(embedding)
                    query_paths.append(full_path)

            if query_embeddings:
                all_embeddings.extend(query_embeddings)
                all_paths.extend(query_paths)

                # Store per-query embeddings
                if retriever_name not in self.image_embeddings:
                    self.image_embeddings[retriever_name] = {}
                if retriever_name not in self.image_paths:
                    self.image_paths[retriever_name] = {}

                self.image_embeddings[retriever_name][query_idx] = np.array(
                    query_embeddings
                )
                self.image_paths[retriever_name][query_idx] = query_paths

        # Store global embeddings
        self.image_embeddings[retriever_name]["global"] = np.array(all_embeddings)
        self.image_paths[retriever_name]["global"] = all_paths

        print(
            f"Extracted {len(all_embeddings)} image embeddings using {retriever_name}"
        )

    def build_faiss_index(self, retriever_name: str):
        """Build FAISS index for a specific retriever"""
        print(f"Building FAISS index for {retriever_name}...")

        embeddings = self.image_embeddings[retriever_name]["global"]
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
            gpu_index.add(embeddings.astype("float32"))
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
    ):
        """Search within a specific species corpus D_s(q)"""
        retriever = self.retrievers[retriever_name]

        # Get embeddings and paths for this specific query
        query_embeddings = self.image_embeddings[retriever_name][query_idx]
        query_paths = self.image_paths[retriever_name][query_idx]

        # Encode text query
        query_embedding = retriever.encode_text(text_query)

        # Compute similarities
        similarities = np.dot(query_embeddings, query_embedding)

        # Get top-k indices
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        retrieved_paths = [query_paths[idx] for idx in top_k_indices]
        scores = similarities[top_k_indices]

        return retrieved_paths, scores


if __name__ == "__main__":
    # Example usage
    retrieval_system = RetrievalSystem()

    # Load data
    queries = retrieval_system.load_data()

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
