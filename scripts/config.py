#!/usr/bin/env python
"""
환경 설정 관리 모듈
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    """모델 관련 설정"""
    name: str = "openai/clip-vit-large-patch14-336"
    device: str = "auto"
    batch_size: int = 64

@dataclass
class EvaluationConfig:
    """평가 관련 설정"""
    topk: int = 30
    k_list: str = "1,5,10,30"
    runs: int = 5
    lambda_: float = 0.5

@dataclass
class LoggingConfig:
    """로깅 관련 설정"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

@dataclass
class VisualRAGConfig:
    """전체 설정"""
    models: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # 기본 설정 파일 경로들
    config_paths: list = field(default_factory=lambda: [
        Path.cwd() / "config.json",
        Path.home() / ".visual_rag_config.json"
    ])

def load_config(config_path: Optional[str] = None) -> VisualRAGConfig:
    """
    설정 파일에서 설정을 로드하는 함수

    Args:
        config_path: 설정 파일 경로 (None이면 기본 경로들에서 검색)

    Returns:
        설정 객체
    """
    if config_path:
        paths = [Path(config_path)]
    else:
        paths = [Path(p) for p in VisualRAGConfig().config_paths]

    # 설정 파일 검색
    config_file = None
    for path in paths:
        if path.exists():
            config_file = path
            break

    # 설정 파일이 있으면 로드, 없으면 기본 설정 사용
    if config_file:
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 각 섹션별로 설정 객체 생성
            models_data = data.get('models', {})
            evaluation_data = data.get('evaluation', {})
            logging_data = data.get('logging', {})

            return VisualRAGConfig(
                models=ModelConfig(**models_data),
                evaluation=EvaluationConfig(**evaluation_data),
                logging=LoggingConfig(**logging_data)
            )
        except Exception as e:
            print(f"설정 파일 로드 오류: {e}")
            print("기본 설정을 사용합니다.")

    return VisualRAGConfig()

def save_config(config: VisualRAGConfig, config_path: str) -> None:
    """
    설정을 파일로 저장하는 함수

    Args:
        config: 설정 객체
        config_path: 저장할 파일 경로
    """
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 설정을 딕셔너리로 변환
    data = {
        'models': {
            'name': config.models.name,
            'device': config.models.device,
            'batch_size': config.models.batch_size
        },
        'evaluation': {
            'topk': config.evaluation.topk,
            'k_list': config.evaluation.k_list,
            'runs': config.evaluation.runs,
            'lambda_': config.evaluation.lambda_
        },
        'logging': {
            'level': config.logging.level,
            'format': config.logging.format
        }
    }

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_env_var(key: str, default: Any = None) -> Any:
    """
    환경 변수에서 값을 가져오는 함수

    Args:
        key: 환경 변수 키
        default: 기본값

    Returns:
        환경 변수 값 또는 기본값
    """
    return os.getenv(key, default)

def setup_from_env() -> VisualRAGConfig:
    """
    환경 변수에서 설정을 로드하는 함수

    Returns:
        설정 객체
    """
    return VisualRAGConfig(
        models=ModelConfig(
            name=get_env_var("VISUAL_RAG_MODEL", "openai/clip-vit-large-patch14-336"),
            device=get_env_var("VISUAL_RAG_DEVICE", "auto"),
            batch_size=int(get_env_var("VISUAL_RAG_BATCH_SIZE", "64"))
        ),
        evaluation=EvaluationConfig(
            topk=int(get_env_var("VISUAL_RAG_TOPK", "30")),
            k_list=get_env_var("VISUAL_RAG_K_LIST", "1,5,10,30"),
            runs=int(get_env_var("VISUAL_RAG_RUNS", "5")),
            lambda_=float(get_env_var("VISUAL_RAG_LAMBDA", "0.5"))
        ),
        logging=LoggingConfig(
            level=get_env_var("VISUAL_RAG_LOG_LEVEL", "INFO"),
            format=get_env_var("VISUAL_RAG_LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
    )
