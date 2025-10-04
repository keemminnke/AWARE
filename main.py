#!/usr/bin/env python
"""
Visual-RAG 메인 실행 스크립트
논문의 모든 실험을 실행하는 통합 스크립트
"""
import os
import sys
import argparse
import logging
import json
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src import (
    setup_logging,
    load_visual_rag_data,
    CLIPEmbeddingSystem,
    build_visual_rag_index,
    load_visual_rag_retriever,
    MLLMFactory,
    VisualRAGSystem,
    VisualRAGEvaluator,
    create_experiment_runner,
)
from src.utils import load_json, save_json, get_device


def setup_args():
    """명령행 인수 설정"""
    parser = argparse.ArgumentParser(description="Visual-RAG 실험 실행")

    # 데이터 관련
    parser.add_argument(
        "--jsonl", type=str, required=True, help="JSONL 데이터 파일 경로"
    )
    parser.add_argument("--img-root", type=str, help="이미지 루트 디렉토리")
    parser.add_argument(
        "--config", type=str, default="config.json", help="설정 파일 경로"
    )

    # 모델 관련
    parser.add_argument(
        "--clip-model",
        type=str,
        default="openai/clip-vit-large-patch14-336",
        help="CLIP 모델 이름",
    )
    parser.add_argument(
        "--mllm-model",
        type=str,
        default="Qwen/Qwen2-VL-2B-Instruct",
        help="MLLM 모델 이름",
    )
    parser.add_argument("--device", type=str, default="auto", help="디바이스")

    # 인덱스 관련
    parser.add_argument("--index-path", type=str, help="FAISS 인덱스 파일 경로")
    parser.add_argument("--metadata-path", type=str, help="메타데이터 파일 경로")
    parser.add_argument("--build-index", action="store_true", help="인덱스 구축")

    # 실험 관련
    parser.add_argument("--num-queries", type=int, default=100, help="평가할 쿼리 수")
    parser.add_argument(
        "--k-values", type=str, default="1,3,5,7,10,15,20", help="k 값들 (쉼표 구분)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="results", help="결과 출력 디렉토리"
    )

    # 실험 타입
    parser.add_argument("--baseline", action="store_true", help="베이스라인 실험 실행")
    parser.add_argument("--top-k", action="store_true", help="Top-K RAG 실험 실행")
    parser.add_argument("--one-in-k", action="store_true", help="1-in-K 실험 실행")
    parser.add_argument("--retrieval", action="store_true", help="검색 성능 평가")
    parser.add_argument("--full", action="store_true", help="전체 실험 실행")

    # 로깅
    parser.add_argument("--log-level", type=str, default="INFO", help="로그 레벨")
    parser.add_argument("--verbose", action="store_true", help="상세 로그 출력")

    return parser.parse_args()


def build_index_if_needed(args):
    """필요시 인덱스 구축 (저장된 임베딩 활용)"""
    if args.build_index or (not args.index_path and not args.metadata_path):
        print("인덱스 구축 시작...")

        # 저장된 임베딩 확인
        embeddings_dir = "precomputed_embeddings"
        if os.path.exists(embeddings_dir) and os.path.exists(
            os.path.join(embeddings_dir, "embeddings.npy")
        ):
            print("사전 계산된 임베딩 발견! 빠른 인덱스 구축 중...")

            try:
                from precompute_embeddings import load_precomputed_embeddings

                # 사전 계산된 임베딩 로드
                embeddings, species_embeddings, metadata = load_precomputed_embeddings(
                    embeddings_dir
                )

                # FAISS 인덱스 생성
                from src.embedding_system import FAISSIndex

                index = FAISSIndex(embeddings.shape[1])
                index.add_embeddings(embeddings)

                # 인덱스 파일 경로 설정
                if not args.index_path:
                    args.index_path = os.path.join(args.output_dir, "index.faiss")
                if not args.metadata_path:
                    args.metadata_path = os.path.join(args.output_dir, "metadata.json")

                # 인덱스 저장
                index.save_index(args.index_path)

                # 메타데이터 저장 (저장된 임베딩 메타데이터 활용)
                import json

                with open(args.metadata_path, "w") as f:
                    json.dump(metadata, f, indent=2)

                print(f"빠른 인덱스 구축 완료: {args.index_path}")
                print(f"임베딩 수: {len(embeddings):,}")
                print(f"종별 임베딩: {len(species_embeddings)}개 종")
                return

            except Exception as e:
                print(f"저장된 임베딩 로드 실패: {e}")
                print("일반 방식으로 인덱스 구축...")

        # 일반 방식 (저장된 임베딩이 없는 경우)
        print("일반 방식으로 인덱스 구축 중...")

        # 데이터 로더 생성 (더 큰 배치 크기로 최적화)
        data_loader = load_visual_rag_data(
            jsonl_path=args.jsonl, img_root=args.img_root, batch_size=128
        )

        # 모든 이미지 경로 수집
        all_image_paths = data_loader.get_all_image_paths()
        species_corpus = data_loader.get_species_corpus()

        # 종 정보 구성
        species_info = []
        for species, images in species_corpus.items():
            for img_info in images:
                species_info.append(
                    {"species": species, "label": img_info.get("label", 0)}
                )

        # 임베딩 시스템 생성
        embedding_system = CLIPEmbeddingSystem(
            model_name=args.clip_model, device=args.device
        )

        # 인덱스 파일 경로 설정
        if not args.index_path:
            args.index_path = os.path.join(args.output_dir, "index.faiss")
        if not args.metadata_path:
            args.metadata_path = os.path.join(args.output_dir, "metadata.json")

        # 인덱스 구축
        build_visual_rag_index(
            image_paths=all_image_paths,
            species_info=species_info,
            embedding_system=embedding_system,
            index_path=args.index_path,
            metadata_path=args.metadata_path,
        )

        print(f"인덱스 구축 완료: {args.index_path}")


def run_experiments(args):
    """실험 실행"""
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)

    # 설정 로드
    if os.path.exists(args.config):
        config = load_json(args.config)
    else:
        # 기본 설정 생성
        config = {
            "models": {
                "name": args.clip_model,
                "device": args.device,
                "batch_size": 32,
            },
            "mllm": {"name": args.mllm_model},
            "evaluation": {
                "topk": 30,
                "k_list": args.k_values,
                "runs": 5,
                "lambda_": 0.5,
            },
        }
        save_json(config, args.config)

    # 실험 실행기 생성
    experiment_runner = create_experiment_runner(
        config_path=args.config,
        jsonl_path=args.jsonl,
        img_root=args.img_root,
        index_path=args.index_path,
        metadata_path=args.metadata_path,
        device=args.device,
    )

    # k 값 파싱
    k_values = [int(k.strip()) for k in args.k_values.split(",")]

    # 실험 실행
    if args.full:
        # 전체 실험 실행
        results = experiment_runner.run_full_experiment(
            num_queries=args.num_queries,
            k_values=k_values,
            save_path=os.path.join(args.output_dir, "full_results.json"),
        )
    else:
        # 개별 실험 실행
        results = {}

        if args.baseline:
            print("베이스라인 실험 실행...")
            baseline_results = experiment_runner.run_baseline_experiments(
                args.num_queries
            )
            results["baseline"] = baseline_results
            save_json(
                baseline_results, os.path.join(args.output_dir, "baseline_results.json")
            )

        if args.top_k:
            print("Top-K RAG 실험 실행...")
            top_k_results = experiment_runner.run_top_k_experiments(
                k_values, args.num_queries
            )
            results["top_k"] = top_k_results
            save_json(
                top_k_results, os.path.join(args.output_dir, "top_k_results.json")
            )

        if args.one_in_k:
            print("1-in-K 실험 실행...")
            one_in_k_results = experiment_runner.run_one_in_k_experiments(
                k_values, args.num_queries
            )
            results["one_in_k"] = one_in_k_results
            save_json(
                one_in_k_results, os.path.join(args.output_dir, "one_in_k_results.json")
            )

        if args.retrieval:
            print("검색 성능 평가...")
            retrieval_results = experiment_runner.run_retrieval_evaluation(
                k_values, args.num_queries
            )
            results["retrieval"] = retrieval_results
            save_json(
                retrieval_results,
                os.path.join(args.output_dir, "retrieval_results.json"),
            )

    # 결과 요약 출력
    experiment_runner.print_summary()

    return results


def main():
    """메인 함수"""
    args = setup_args()

    # 로깅 설정
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("Visual-RAG 실험 시작")
    logger.info(f"설정: {vars(args)}")

    try:
        # 인덱스 구축 (필요시)
        build_index_if_needed(args)

        # 실험 실행
        results = run_experiments(args)

        logger.info("Visual-RAG 실험 완료")
        print(f"\n결과가 {args.output_dir} 디렉토리에 저장되었습니다.")

    except Exception as e:
        logger.error(f"실험 실행 중 오류 발생: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
