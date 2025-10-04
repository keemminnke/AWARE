#!/usr/bin/env python3
"""
사전 임베딩 생성 스크립트
- build_visual_rag_index 함수 활용
- 모든 이미지 임베딩을 미리 계산하여 저장
- 실험 시 즉시 로드 가능
"""

import os
import json
import numpy as np
import time
from pathlib import Path
from typing import List, Dict, Any

from src.data_loader import load_visual_rag_data
from src.embedding_system import CLIPEmbeddingSystem, build_visual_rag_index
from src.utils import get_device, setup_logging


def precompute_all_embeddings(
    jsonl_path: str,
    img_root: str,
    output_dir: str = "precomputed_embeddings",
    clip_model: str = "openai/clip-vit-large-patch14-336",
    device: str = "auto",
    batch_size: int = 128,
    num_images_limit: int = None,
):
    """모든 이미지 임베딩을 사전 계산하여 저장"""

    setup_logging("INFO")
    start_time = time.time()

    print("🚀 사전 임베딩 생성 시작!")
    print("=" * 60)

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 1. 데이터 로딩
    print("1️⃣  데이터 로딩 중...")
    data_loader = load_visual_rag_data(
        jsonl_path=jsonl_path, img_root=img_root, batch_size=batch_size
    )

    all_image_paths = data_loader.get_all_image_paths()
    species_corpus = data_loader.get_species_corpus()

    # 이미지 수 제한 (테스트용)
    if num_images_limit and len(all_image_paths) > num_images_limit:
        print(f"🔢 이미지 수 제한: {num_images_limit}개")
        all_image_paths = all_image_paths[:num_images_limit]

    print(f"📊 총 이미지 수: {len(all_image_paths):,}")
    print(f"📊 종 수: {len(species_corpus):,}")

    # 2. 종 정보 구성
    print("\n2️⃣  종 정보 구성 중...")
    species_info = []
    for species, images in species_corpus.items():
        for img_info in images:
            if len(species_info) >= len(all_image_paths):
                break
            species_info.append({"species": species, "label": img_info.get("label", 0)})

    # 3. 임베딩 시스템 생성
    print("\n3️⃣  CLIP 모델 로딩 중...")
    embedding_system = CLIPEmbeddingSystem(
        model_name=clip_model, device=device, batch_size=batch_size
    )

    # 4. 임베딩 직접 계산 (더 간단한 방법)
    print("\n4️⃣  임베딩 계산 중...")

    # 임베딩 직접 계산
    embeddings = embedding_system.encode_images(all_image_paths)

    # 메타데이터 구성
    metadata = []
    for i, (img_path, species) in enumerate(zip(all_image_paths, species_info)):
        metadata.append(
            {
                "path": img_path,
                "species": species.get("species", ""),
                "label": species.get("label", 0),
                "index": i,
            }
        )

    # 5. 종별 임베딩 구성
    print("\n5️⃣  종별 임베딩 구성 중...")
    species_embeddings = {}
    for species, images in species_corpus.items():
        species_indices = []
        for img_info in images:
            try:
                idx = all_image_paths.index(img_info["path"])
                species_indices.append(idx)
            except ValueError:
                continue

        if species_indices:
            species_embeddings[species] = embeddings[species_indices]

    # 6. 최종 저장
    print("\n6️⃣  최종 저장 중...")

    # 전체 임베딩 저장
    embeddings_file = os.path.join(output_dir, "embeddings.npy")
    np.save(embeddings_file, embeddings)
    print(f"✅ 전체 임베딩 저장: {embeddings_file}")

    # 종별 임베딩 저장 (압축)
    species_file = os.path.join(output_dir, "species_embeddings.npz")
    np.savez_compressed(species_file, **species_embeddings)
    print(f"✅ 종별 임베딩 저장: {species_file}")

    # 메타데이터 저장
    final_metadata = {
        "total_images": len(all_image_paths),
        "embedding_dim": embeddings.shape[1],
        "species_count": len(species_corpus),
        "model_name": clip_model,
        "device": device,
        "batch_size": batch_size,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_paths": all_image_paths,
        "species_info": species_info,
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(final_metadata, f, indent=2)
    print(f"✅ 메타데이터 저장: {metadata_file}")

    # 7. 완료 정보
    end_time = time.time()
    elapsed_time = end_time - start_time

    print("\n" + "=" * 60)
    print("🎉 사전 임베딩 생성 완료!")
    print(f"⏱️  소요 시간: {elapsed_time:.2f}초 ({elapsed_time/60:.2f}분)")
    print(f"🚀 처리 속도: {len(all_image_paths)/elapsed_time:.2f} 이미지/초")
    print(f"💾 저장 위치: {output_dir}")
    print(f"📊 임베딩 형태: {embeddings.shape}")
    print(f"📊 종별 임베딩: {len(species_embeddings)}개 종")
    print("=" * 60)


def load_precomputed_embeddings(embeddings_dir: str = "precomputed_embeddings"):
    """사전 계산된 임베딩 로드"""

    embeddings_file = os.path.join(embeddings_dir, "embeddings.npy")
    species_file = os.path.join(embeddings_dir, "species_embeddings.npz")
    metadata_file = os.path.join(embeddings_dir, "metadata.json")

    if not os.path.exists(embeddings_file):
        raise FileNotFoundError(f"임베딩 파일이 없습니다: {embeddings_file}")

    print("🔄 사전 계산된 임베딩 로딩 중...")

    # 임베딩 로드
    embeddings = np.load(embeddings_file)
    print(f"✅ 전체 임베딩 로드: {embeddings.shape}")

    # 종별 임베딩 로드
    species_data = np.load(species_file)
    species_embeddings = {name: species_data[name] for name in species_data.files}
    print(f"✅ 종별 임베딩 로드: {len(species_embeddings)}개 종")

    # 메타데이터 로드
    with open(metadata_file, "r") as f:
        metadata = json.load(f)
    print(f"✅ 메타데이터 로드: {metadata['total_images']}개 이미지")

    return embeddings, species_embeddings, metadata


def create_fast_index_from_precomputed(
    embeddings_dir: str = "precomputed_embeddings", output_dir: str = "output"
):
    """사전 계산된 임베딩으로 빠른 인덱스 생성"""

    print("🚀 사전 계산된 임베딩으로 빠른 인덱스 생성...")

    # 사전 계산된 임베딩 로드
    embeddings, species_embeddings, metadata = load_precomputed_embeddings(
        embeddings_dir
    )

    # FAISS 인덱스 생성
    from src.embedding_system import FAISSIndex

    index = FAISSIndex(embeddings.shape[1])

    # 메타데이터 구성
    metadata = []
    for i in range(len(embeddings)):
        metadata.append(
            {
                "path": f"image_{i}.jpg",  # 더미 경로
                "species": "unknown",
                "label": 0,
                "index": i,
            }
        )

    index.add_embeddings(embeddings, metadata)

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # 인덱스 저장
    index_path = os.path.join(output_dir, "index.faiss")
    metadata_path = os.path.join(output_dir, "metadata.json")

    index.save(index_path, metadata_path)

    # 메타데이터는 이미 index.save()에서 저장됨

    print(f"✅ 빠른 인덱스 생성 완료: {index_path}")
    print(f"📊 임베딩 수: {len(embeddings):,}")
    print(f"📊 종별 임베딩: {len(species_embeddings)}개 종")

    return index_path, metadata_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="사전 임베딩 생성")
    parser.add_argument("--jsonl", type=str, help="JSONL 데이터 파일")
    parser.add_argument("--img-root", type=str, help="이미지 루트 디렉토리")
    parser.add_argument(
        "--output-dir", type=str, default="precomputed_embeddings", help="출력 디렉토리"
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default="openai/clip-vit-large-patch14-336",
        help="CLIP 모델",
    )
    parser.add_argument("--device", type=str, default="auto", help="디바이스")
    parser.add_argument("--batch-size", type=int, default=128, help="배치 크기")
    parser.add_argument(
        "--num-images-limit", type=int, help="이미지 수 제한 (테스트용)"
    )
    parser.add_argument("--test-load", action="store_true", help="로딩 테스트")
    parser.add_argument(
        "--create-index", action="store_true", help="사전 계산된 임베딩으로 인덱스 생성"
    )

    args = parser.parse_args()

    if args.test_load:
        # 로딩 테스트
        try:
            embeddings, species_embeddings, metadata = load_precomputed_embeddings(
                args.output_dir
            )
            print("✅ 사전 계산된 임베딩 로딩 테스트 성공!")
        except Exception as e:
            print(f"❌ 로딩 실패: {e}")
    elif args.create_index:
        # 사전 계산된 임베딩으로 인덱스 생성
        create_fast_index_from_precomputed(args.output_dir)
    else:
        # 사전 임베딩 생성
        if not args.jsonl:
            print("❌ --jsonl 인수가 필요합니다.")
            sys.exit(1)
        precompute_all_embeddings(
            jsonl_path=args.jsonl,
            img_root=args.img_root,
            output_dir=args.output_dir,
            clip_model=args.clip_model,
            device=args.device,
            batch_size=args.batch_size,
            num_images_limit=args.num_images_limit,
        )


if __name__ == "__main__":
    main()
