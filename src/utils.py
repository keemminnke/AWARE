#!/usr/bin/env python
"""
공통 유틸리티 함수들
"""
import json
import os
import logging
from typing import List, Dict, Any, Iterator, Tuple
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    """로깅 설정"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    """
    JSONL 파일을 읽어오는 함수

    Args:
        path: 파일 경로

    Yields:
        각 줄의 JSON 객체
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    logging.error(f"JSON 파싱 오류 (라인 {line_num}): {e}")
                    continue
    except FileNotFoundError:
        logging.error(f"파일을 찾을 수 없습니다: {path}")
        raise
    except Exception as e:
        logging.error(f"파일 읽기 오류: {e}")
        raise


def load_json(path: str) -> Dict[str, Any]:
    """
    JSON 파일을 로드하는 함수

    Args:
        path: 파일 경로

    Returns:
        JSON 데이터
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logging.error(f"파일을 찾을 수 없습니다: {path}")
        raise
    except json.JSONDecodeError as e:
        logging.error(f"JSON 파싱 오류: {e}")
        raise
    except Exception as e:
        logging.error(f"파일 읽기 오류: {e}")
        raise


def save_json(data: Any, path: str, indent: int = 2) -> None:
    """
    데이터를 JSON 파일로 저장하는 함수

    Args:
        data: 저장할 데이터
        path: 파일 경로
        indent: 들여쓰기 크기
    """
    try:
        # 디렉토리가 존재하지 않으면 생성
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
    except Exception as e:
        logging.error(f"파일 저장 오류: {e}")
        raise


def load_numpy(path: str) -> Any:
    """
    NumPy 파일을 로드하는 함수

    Args:
        path: 파일 경로

    Returns:
        NumPy 배열
    """
    try:
        import numpy as np

        return np.load(path)
    except Exception as e:
        logging.error(f"NumPy 파일 로드 오류: {e}")
        raise


def save_numpy(data: Any, path: str) -> None:
    """
    데이터를 NumPy 파일로 저장하는 함수

    Args:
        data: 저장할 데이터
        path: 파일 경로
    """
    try:
        import numpy as np

        # 디렉토리가 존재하지 않으면 생성
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, data)
    except Exception as e:
        logging.error(f"NumPy 파일 저장 오류: {e}")
        raise


def resolve_path(path: str, root: str = None) -> str:
    """
    상대 경로를 절대 경로로 변환하는 함수

    Args:
        path: 원본 경로
        root: 루트 디렉토리

    Returns:
        절대 경로
    """
    if os.path.isabs(path):
        return path
    elif root:
        return os.path.join(root, path)
    else:
        return path


def get_device(device_str: str = "auto") -> str:
    """
    사용 가능한 디바이스 반환

    Args:
        device_str: 디바이스 문자열 ("auto", "cuda", "cpu" 등)

    Returns:
        사용 가능한 디바이스 문자열
    """
    import torch

    if device_str == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        return device_str


def validate_file_exists(path: str, description: str = "파일") -> None:
    """
    파일 존재 여부를 검증하는 함수

    Args:
        path: 파일 경로
        description: 오류 메시지에 사용할 파일 설명

    Raises:
        FileNotFoundError: 파일이 존재하지 않을 때
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{description}이 존재하지 않습니다: {path}")


def validate_dir_exists(path: str, description: str = "디렉토리") -> None:
    """
    디렉토리 존재 여부를 검증하는 함수

    Args:
        path: 디렉토리 경로
        description: 오류 메시지에 사용할 디렉토리 설명

    Raises:
        NotADirectoryError: 디렉토리가 존재하지 않을 때
    """
    if not os.path.exists(path):
        raise NotADirectoryError(f"{description}가 존재하지 않습니다: {path}")


def format_number(num: float, precision: int = 4) -> str:
    """
    숫자를 지정된 정밀도로 포맷팅하는 함수

    Args:
        num: 포맷팅할 숫자
        precision: 소수점 자리수

    Returns:
        포맷팅된 문자열
    """
    return f"{num:.{precision}f}"


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # 로깅 테스트
    setup_logging("INFO")
    logger = logging.getLogger(__name__)
    logger.info("유틸리티 함수 테스트")

    # JSON 파일 테스트
    test_data = {"test": "data", "number": 123}
    save_json(test_data, "test_utils.json")
    loaded_data = load_json("test_utils.json")
    print(f"JSON 테스트: {loaded_data}")

    # 경로 해결 테스트
    abs_path = resolve_path("/absolute/path")
    rel_path = resolve_path("relative/path", "/root")
    print(f"절대 경로: {abs_path}")
    print(f"상대 경로: {rel_path}")

    # 디바이스 테스트
    device = get_device("auto")
    print(f"사용 가능한 디바이스: {device}")

    # 숫자 포맷팅 테스트
    formatted = format_number(3.14159, 2)
    print(f"포맷팅된 숫자: {formatted}")

    # 정리
    if os.path.exists("test_utils.json"):
        os.remove("test_utils.json")

    print("유틸리티 함수 테스트 완료")
