#!/usr/bin/env python
"""
Visual-RAG 구현 패키지
논문 "Visual-RAG: Benchmarking Text-to-Image Retrieval Augmented Generation for Visual Knowledge Intensive Queries"의 완전한 구현
"""

__version__ = "1.0.0"
__author__ = "Visual-RAG Implementation Team"

# 주요 모듈 임포트
from .data_loader import (
    VisualRAGDataset,
    DataLoader,
    load_visual_rag_data,
    create_sample_data,
)
from .embedding_system import (
    CLIPEmbeddingSystem,
    FAISSIndex,
    VisualRAGRetriever,
    build_visual_rag_index,
    load_visual_rag_retriever,
)
from .mllm_system import (
    MLLMAdapter,
    Qwen2VLAdapter,
    LLaVAAdapter,
    InternVLAdapter,
    MLLMFactory,
    VisualRAGSystem,
)
from .evaluation_system import (
    RetrievalMetrics,
    LLMJudge,
    GCUEMetrics,
    VisualRAGEvaluator,
)
from .experiment_runner import VisualRAGExperimentRunner, create_experiment_runner
from .utils import (
    setup_logging,
    read_jsonl,
    load_json,
    save_json,
    get_device,
    format_number,
)

__all__ = [
    # 데이터 로딩
    "VisualRAGDataset",
    "DataLoader",
    "load_visual_rag_data",
    "create_sample_data",
    # 임베딩 및 검색
    "CLIPEmbeddingSystem",
    "FAISSIndex",
    "VisualRAGRetriever",
    "build_visual_rag_index",
    "load_visual_rag_retriever",
    # MLLM 시스템
    "MLLMAdapter",
    "Qwen2VLAdapter",
    "LLaVAAdapter",
    "InternVLAdapter",
    "MLLMFactory",
    "VisualRAGSystem",
    # 평가 시스템
    "RetrievalMetrics",
    "LLMJudge",
    "GCUEMetrics",
    "VisualRAGEvaluator",
    # 실험 실행
    "VisualRAGExperimentRunner",
    "create_experiment_runner",
    # 유틸리티
    "setup_logging",
    "read_jsonl",
    "load_json",
    "save_json",
    "get_device",
    "format_number",
]
