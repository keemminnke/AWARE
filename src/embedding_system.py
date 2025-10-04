#!/usr/bin/env python
"""
Visual-RAG 임베딩 시스템 모듈
CLIP 기반 텍스트-이미지 임베딩 및 검색 시스템
"""
import os
import logging
import numpy as np
import torch
import faiss
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor
import json

from .utils import save_numpy, load_numpy, save_json, load_json, get_device

logger = logging.getLogger(__name__)


class CLIPEmbeddingSystem:
    """
    CLIP 기반 임베딩 시스템
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14-336",
        device: str = "auto",
        batch_size: int = 32,
    ):
        """
        Args:
            model_name: CLIP 모델 이름
            device: 디바이스
            batch_size: 배치 크기
        """
        self.model_name = model_name
        self.device = get_device(device)
        self.batch_size = batch_size

        # 모델 로드
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # GPU 최적화 설정
        if self.device == "mps" and torch.backends.mps.is_available():
            self.model = self.model.half()  # FP16으로 메모리 절약 및 속도 향상
            torch.backends.cudnn.benchmark = True  # cuDNN 최적화

        logger.info(f"CLIP 모델 로드 완료: {model_name} on {self.device}")

    def encode_text(self, texts: List[str]) -> np.ndarray:
        """
        텍스트 임베딩 생성

        Args:
            texts: 텍스트 리스트

        Returns:
            텍스트 임베딩 배열 (n_texts, embedding_dim)
        """
        embeddings = []

        with torch.no_grad():
            for i in tqdm(
                range(0, len(texts), self.batch_size), desc="텍스트 임베딩 생성"
            ):
                batch_texts = texts[i : i + self.batch_size]

                # 텍스트 토큰화
                inputs = self.processor(
                    text=batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=77,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # 임베딩 생성
                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                embeddings.append(text_features.cpu().numpy())

        return np.vstack(embeddings)

    def encode_images(self, image_paths: List[str]) -> np.ndarray:
        """
        이미지 임베딩 생성

        Args:
            image_paths: 이미지 경로 리스트

        Returns:
            이미지 임베딩 배열 (n_images, embedding_dim)
        """
        embeddings = []

        with torch.no_grad():
            for i in tqdm(
                range(0, len(image_paths), self.batch_size), desc="이미지 임베딩 생성"
            ):
                batch_paths = image_paths[i : i + self.batch_size]
                batch_images = []

                # 이미지 로드 및 전처리
                for img_path in batch_paths:
                    try:
                        from PIL import Image

                        image = Image.open(img_path).convert("RGB")
                        batch_images.append(image)
                    except Exception as e:
                        logger.warning(f"이미지 로드 실패 {img_path}: {e}")
                        # 더미 이미지 사용
                        dummy_image = Image.new("RGB", (224, 224), color="black")
                        batch_images.append(dummy_image)

                # 이미지 전처리
                inputs = self.processor(
                    images=batch_images, return_tensors="pt", padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # 임베딩 생성
                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )

                embeddings.append(image_features.cpu().numpy())

        return np.vstack(embeddings)

    def compute_similarity(
        self, query_embedding: np.ndarray, image_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        쿼리와 이미지 간 유사도 계산

        Args:
            query_embedding: 쿼리 임베딩 (1, embedding_dim)
            image_embeddings: 이미지 임베딩 (n_images, embedding_dim)

        Returns:
            유사도 점수 (n_images,)
        """
        # 코사인 유사도 계산
        similarity = np.dot(image_embeddings, query_embedding.T).flatten()
        return similarity


class FAISSIndex:
    """
    FAISS 기반 검색 인덱스
    """

    def __init__(self, embedding_dim: int, index_type: str = "IndexFlatIP"):
        """
        Args:
            embedding_dim: 임베딩 차원
            index_type: FAISS 인덱스 타입
        """
        self.embedding_dim = embedding_dim
        self.index_type = index_type

        # FAISS 인덱스 생성
        if index_type == "IndexFlatIP":
            self.index = faiss.IndexFlatIP(embedding_dim)
        elif index_type == "IndexFlatL2":
            self.index = faiss.IndexFlatL2(embedding_dim)
        else:
            raise ValueError(f"지원하지 않는 인덱스 타입: {index_type}")

        self.image_metadata = []
        logger.info(f"FAISS 인덱스 생성: {index_type}, 차원: {embedding_dim}")

    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """
        임베딩을 인덱스에 추가

        Args:
            embeddings: 임베딩 배열 (n_embeddings, embedding_dim)
            metadata: 메타데이터 리스트
        """
        # L2 정규화 (코사인 유사도를 위해)
        # float32 타입으로 변환 후 정규화
        embeddings_float32 = embeddings.astype(np.float32)
        faiss.normalize_L2(embeddings_float32)

        # 인덱스에 추가 (정규화된 float32 배열 사용)
        self.index.add(embeddings_float32)

        # 메타데이터 저장
        self.image_metadata.extend(metadata)

        logger.info(f"임베딩 추가 완료: {len(embeddings)}개")

    def search(
        self, query_embedding: np.ndarray, k: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        검색 수행

        Args:
            query_embedding: 쿼리 임베딩 (1, embedding_dim)
            k: 반환할 상위 k개

        Returns:
            (유사도 점수, 인덱스)
        """
        # L2 정규화 (float32 타입으로 변환 후 정규화)
        query_float32 = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_float32)

        # 검색 수행
        scores, indices = self.index.search(query_float32, k)

        return scores[0], indices[0]

    def get_metadata(self, indices: np.ndarray) -> List[Dict[str, Any]]:
        """
        인덱스에 해당하는 메타데이터 반환

        Args:
            indices: 인덱스 배열

        Returns:
            메타데이터 리스트
        """
        return [self.image_metadata[i] for i in indices if i < len(self.image_metadata)]

    def save(self, index_path: str, metadata_path: str):
        """
        인덱스와 메타데이터 저장

        Args:
            index_path: 인덱스 파일 경로
            metadata_path: 메타데이터 파일 경로
        """
        # FAISS 인덱스 저장
        faiss.write_index(self.index, index_path)

        # 메타데이터 저장
        save_json(self.image_metadata, metadata_path)

        logger.info(f"인덱스 저장 완료: {index_path}, {metadata_path}")

    def load(self, index_path: str, metadata_path: str):
        """
        인덱스와 메타데이터 로드

        Args:
            index_path: 인덱스 파일 경로
            metadata_path: 메타데이터 파일 경로
        """
        # FAISS 인덱스 로드
        self.index = faiss.read_index(index_path)

        # 메타데이터 로드
        self.image_metadata = load_json(metadata_path)

        logger.info(f"인덱스 로드 완료: {index_path}, {metadata_path}")


class VisualRAGRetriever:
    """
    Visual-RAG 검색 시스템
    """

    def __init__(self, embedding_system: CLIPEmbeddingSystem, faiss_index: FAISSIndex):
        self.embedding_system = embedding_system
        self.faiss_index = faiss_index

    def retrieve(
        self, query: str, k: int = 10, species_filter: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        텍스트 쿼리에 대한 이미지 검색

        Args:
            query: 텍스트 쿼리
            k: 반환할 상위 k개
            species_filter: 종 필터 (선택사항)

        Returns:
            검색 결과 리스트
        """
        # 쿼리 임베딩 생성
        query_embedding = self.embedding_system.encode_text([query])

        # 검색 수행
        scores, indices = self.faiss_index.search(query_embedding, k)

        # 메타데이터 가져오기
        metadata = self.faiss_index.get_metadata(indices)

        # 종 필터 적용
        if species_filter:
            filtered_results = []
            for i, meta in enumerate(metadata):
                if meta.get("species", "") in species_filter:
                    filtered_results.append(
                        {
                            "image_path": meta.get("path", ""),
                            "species": meta.get("species", ""),
                            "label": meta.get("label", 0),
                            "score": float(scores[i]),
                            "index": int(indices[i]),
                        }
                    )
            return filtered_results

        # 결과 구성
        results = []
        for i, meta in enumerate(metadata):
            results.append(
                {
                    "image_path": meta.get("path", ""),
                    "species": meta.get("species", ""),
                    "label": meta.get("label", 0),
                    "score": float(scores[i]),
                    "index": int(indices[i]),
                }
            )

        return results


def build_visual_rag_index(
    image_paths: List[str],
    species_info: List[Dict[str, Any]],
    embedding_system: CLIPEmbeddingSystem,
    index_path: str,
    metadata_path: str,
    batch_size: int = 32,
):
    """
    Visual-RAG 인덱스 구축

    Args:
        image_paths: 이미지 경로 리스트
        species_info: 종 정보 리스트
        embedding_system: 임베딩 시스템
        index_path: 인덱스 저장 경로
        metadata_path: 메타데이터 저장 경로
        batch_size: 배치 크기
    """
    logger.info(f"인덱스 구축 시작: {len(image_paths)}개 이미지")

    # 이미지 임베딩 생성
    image_embeddings = embedding_system.encode_images(image_paths)

    # 메타데이터 구성
    metadata = []
    for i, (img_path, species) in enumerate(zip(image_paths, species_info)):
        metadata.append(
            {
                "path": img_path,
                "species": species.get("species", ""),
                "label": species.get("label", 0),
                "index": i,
            }
        )

    # FAISS 인덱스 생성
    embedding_dim = image_embeddings.shape[1]
    faiss_index = FAISSIndex(embedding_dim, "IndexFlatIP")
    faiss_index.add_embeddings(image_embeddings, metadata)

    # 인덱스 저장
    faiss_index.save(index_path, metadata_path)

    logger.info("인덱스 구축 완료")


def load_visual_rag_retriever(
    model_name: str, index_path: str, metadata_path: str, device: str = "auto"
) -> VisualRAGRetriever:
    """
    Visual-RAG 검색기 로드

    Args:
        model_name: CLIP 모델 이름
        index_path: 인덱스 파일 경로
        metadata_path: 메타데이터 파일 경로
        device: 디바이스

    Returns:
        VisualRAGRetriever 인스턴스
    """
    # 임베딩 시스템 로드
    embedding_system = CLIPEmbeddingSystem(model_name, device)

    # FAISS 인덱스 로드
    faiss_index = FAISSIndex(embedding_dim=512)  # CLIP 임베딩 차원
    faiss_index.load(index_path, metadata_path)

    # 검색기 생성
    retriever = VisualRAGRetriever(embedding_system, faiss_index)

    logger.info("Visual-RAG 검색기 로드 완료")
    return retriever


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # 임베딩 시스템 테스트
    embedding_system = CLIPEmbeddingSystem()

    # 텍스트 임베딩 테스트
    texts = ["a red bird", "a blue fish", "a green tree"]
    text_embeddings = embedding_system.encode_text(texts)
    print(f"텍스트 임베딩 형태: {text_embeddings.shape}")

    # 유사도 계산 테스트
    similarity = embedding_system.compute_similarity(
        text_embeddings[0:1], text_embeddings
    )
    print(f"유사도 점수: {similarity}")
