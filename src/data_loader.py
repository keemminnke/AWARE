#!/usr/bin/env python
"""
Visual-RAG 데이터 로딩 및 전처리 모듈
"""
import json
import os
import logging
from typing import List, Dict, Any, Iterator, Tuple, Optional
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel

from .utils import (
    read_jsonl,
    load_json,
    save_json,
    resolve_path,
    validate_file_exists,
    validate_dir_exists,
)

logger = logging.getLogger(__name__)


class VisualRAGDataset(Dataset):
    """
    Visual-RAG 벤치마크 데이터셋 클래스
    """

    def __init__(
        self,
        jsonl_path: str,
        img_root: str = None,
        transform=None,
        max_images_per_species: int = 300,
    ):
        """
        Args:
            jsonl_path: JSONL 파일 경로
            img_root: 이미지 루트 디렉토리
            transform: 이미지 변환 함수
            max_images_per_species: 종별 최대 이미지 수
        """
        self.jsonl_path = jsonl_path
        self.img_root = img_root
        self.transform = transform
        self.max_images_per_species = max_images_per_species

        # 데이터 로드
        self.queries = list(self._load_queries())
        self.species_corpus = self._build_species_corpus()

        logger.info(f"로드된 쿼리 수: {len(self.queries)}")
        logger.info(f"종별 코퍼스 수: {len(self.species_corpus)}")

    def _load_queries(self) -> Iterator[Dict[str, Any]]:
        """JSONL 파일에서 쿼리 로드"""
        for query in read_jsonl(self.jsonl_path):
            yield query

    def _build_species_corpus(self) -> Dict[str, List[Dict[str, Any]]]:
        """종별 이미지 코퍼스 구축"""
        species_corpus = {}

        for query in self.queries:
            # 실제 데이터에서는 'sn' 필드가 종명
            species = query.get("sn", "")
            if not species:
                continue

            if species not in species_corpus:
                species_corpus[species] = []

            # 이미지 정보 추가 (실제 데이터 구조에 맞게 수정)
            images_dict = query.get("images", {})
            for img_path, label in images_dict.items():
                full_img_path = resolve_path(img_path, self.img_root)
                if os.path.exists(full_img_path):
                    species_corpus[species].append(
                        {
                            "path": full_img_path,
                            "label": label,
                            "query_id": query.get("id", ""),
                        }
                    )

        # 종별 이미지 수 제한
        for species in species_corpus:
            if len(species_corpus[species]) > self.max_images_per_species:
                species_corpus[species] = species_corpus[species][
                    : self.max_images_per_species
                ]

        return species_corpus

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        query = self.queries[idx]
        species = query.get("species", "")

        # 종별 이미지 코퍼스 가져오기
        species_images = self.species_corpus.get(species, [])

        return {
            "query_id": query.get("id", ""),
            "question": query.get("question", ""),
            "answers": query.get("answers", []),
            "species": species,
            "species_images": species_images,
            "clue_images": [
                img for img in query.get("images", []) if img.get("label", 0) == 1
            ],
            "non_clue_images": [
                img for img in query.get("images", []) if img.get("label", 0) == 0
            ],
        }

    def get_species_images(self, species: str) -> List[Dict[str, Any]]:
        """특정 종의 이미지 목록 반환"""
        return self.species_corpus.get(species, [])

    def get_clue_images(self, query_id: str) -> List[Dict[str, Any]]:
        """특정 쿼리의 단서 이미지 반환"""
        for query in self.queries:
            if query.get("id", "") == query_id:
                return [
                    img for img in query.get("images", []) if img.get("label", 0) == 1
                ]
        return []

    def get_non_clue_images(self, query_id: str) -> List[Dict[str, Any]]:
        """특정 쿼리의 방해 이미지 반환"""
        for query in self.queries:
            if query.get("id", "") == query_id:
                return [
                    img for img in query.get("images", []) if img.get("label", 0) == 0
                ]
        return []


class ImageEmbeddingDataset(Dataset):
    """
    이미지 임베딩 생성을 위한 데이터셋
    """

    def __init__(
        self, image_paths: List[str], processor: CLIPProcessor, transform=None
    ):
        self.image_paths = image_paths
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        try:
            # 이미지 로드
            image = Image.open(img_path).convert("RGB")

            if self.transform:
                image = self.transform(image)

            # CLIP 프로세서로 전처리
            inputs = self.processor(images=image, return_tensors="pt")

            return {"image": inputs["pixel_values"].squeeze(0), "path": img_path}
        except Exception as e:
            logger.error(f"이미지 로드 실패 {img_path}: {e}")
            # 더미 이미지 반환
            dummy_image = Image.new("RGB", (224, 224), color="black")
            inputs = self.processor(images=dummy_image, return_tensors="pt")
            return {"image": inputs["pixel_values"].squeeze(0), "path": img_path}


class DataLoader:
    """
    Visual-RAG 데이터 로더 클래스
    """

    def __init__(
        self,
        jsonl_path: str,
        img_root: str = None,
        batch_size: int = 32,
        num_workers: int = 4,
        max_images_per_species: int = 300,
    ):
        self.jsonl_path = jsonl_path
        self.img_root = img_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_images_per_species = max_images_per_species

        # 데이터셋 초기화
        self.dataset = VisualRAGDataset(
            jsonl_path=jsonl_path,
            img_root=img_root,
            max_images_per_species=max_images_per_species,
        )

    def get_query_dataloader(self) -> DataLoader:
        """쿼리 데이터로더 반환"""
        return DataLoader(
            self.dataset,
            batch_size=1,  # 쿼리는 하나씩 처리
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_queries,
        )

    def get_image_dataloader(
        self, image_paths: List[str], processor: CLIPProcessor
    ) -> DataLoader:
        """이미지 임베딩용 데이터로더 반환"""
        image_dataset = ImageEmbeddingDataset(
            image_paths=image_paths, processor=processor
        )

        return DataLoader(
            image_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=self._collate_images,
        )

    def _collate_queries(self, batch):
        """쿼리 배치 처리"""
        return batch[0]  # 배치 크기가 1이므로 첫 번째 요소 반환

    def _collate_images(self, batch):
        """이미지 배치 처리"""
        images = torch.stack([item["image"] for item in batch])
        paths = [item["path"] for item in batch]

        return {"images": images, "paths": paths}

    def get_species_corpus(self) -> Dict[str, List[Dict[str, Any]]]:
        """종별 코퍼스 반환"""
        return self.dataset.species_corpus

    def get_all_image_paths(self) -> List[str]:
        """모든 이미지 경로 반환"""
        all_paths = []
        for species_images in self.dataset.species_corpus.values():
            for img_info in species_images:
                all_paths.append(img_info["path"])
        return all_paths if all_paths else []


def load_visual_rag_data(
    jsonl_path: str,
    img_root: str = None,
    batch_size: int = 32,
    num_workers: int = 4,
    max_images_per_species: int = 300,
) -> DataLoader:
    """
    Visual-RAG 데이터 로드 함수

    Args:
        jsonl_path: JSONL 파일 경로
        img_root: 이미지 루트 디렉토리
        batch_size: 배치 크기
        num_workers: 워커 수
        max_images_per_species: 종별 최대 이미지 수

    Returns:
        DataLoader 인스턴스
    """
    validate_file_exists(jsonl_path, "JSONL 파일")

    if img_root:
        validate_dir_exists(img_root, "이미지 루트 디렉토리")

    return DataLoader(
        jsonl_path=jsonl_path,
        img_root=img_root,
        batch_size=batch_size,
        num_workers=num_workers,
        max_images_per_species=max_images_per_species,
    )


def create_sample_data(jsonl_path: str, num_samples: int = 10):
    """
    샘플 데이터 생성 (테스트용)

    Args:
        jsonl_path: 출력할 JSONL 파일 경로
        num_samples: 생성할 샘플 수
    """
    sample_data = []

    for i in range(num_samples):
        sample = {
            "id": f"sample_{i:03d}",
            "question": f"Does species_{i} have distinctive features?",
            "answers": ["yes", "distinctive features present"],
            "species": f"species_{i}",
            "images": [
                {"path": f"train/species_{i}/image_001.jpg", "label": 1},
                {"path": f"train/species_{i}/image_002.jpg", "label": 0},
            ],
        }
        sample_data.append(sample)

    # JSONL 파일로 저장
    if os.path.dirname(jsonl_path):
        os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for sample in sample_data:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    logger.info(f"샘플 데이터 생성 완료: {jsonl_path} ({num_samples}개 샘플)")


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # 샘플 데이터 생성
    create_sample_data("data/sample_visual_rag.jsonl", num_samples=5)

    # 데이터 로더 테스트
    data_loader = load_visual_rag_data("data/sample_visual_rag.jsonl")

    print(f"종별 코퍼스 수: {len(data_loader.get_species_corpus())}")
    print(f"전체 이미지 수: {len(data_loader.get_all_image_paths())}")
