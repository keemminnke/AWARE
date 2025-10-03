#!/usr/bin/env python
"""
유틸리티 함수 테스트
"""
import unittest
import tempfile
import json
import os
import numpy as np
from pathlib import Path

# 테스트할 모듈들 임포트
from utils import (
    read_jsonl, load_json, save_json, save_numpy, load_numpy,
    resolve_path, get_device, validate_file_exists,
    format_number, setup_logging
)

class TestUtils(unittest.TestCase):
    """유틸리티 함수 테스트"""

    def setUp(self):
        """테스트 설정"""
        self.test_dir = tempfile.mkdtemp()
        self.test_data = [
            {"id": 1, "name": "test1"},
            {"id": 2, "name": "test2"}
        ]

    def tearDown(self):
        """테스트 정리"""
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_read_jsonl(self):
        """JSONL 파일 읽기 테스트"""
        # 테스트 파일 생성
        jsonl_path = os.path.join(self.test_dir, "test.jsonl")
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for item in self.test_data:
                f.write(json.dumps(item) + '\n')

        # 파일 읽기 테스트
        results = list(read_jsonl(jsonl_path))
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], 1)
        self.assertEqual(results[1]["name"], "test2")

    def test_save_and_load_json(self):
        """JSON 저장 및 로드 테스트"""
        json_path = os.path.join(self.test_dir, "test.json")

        # 저장 테스트
        save_json(self.test_data, json_path)
        self.assertTrue(os.path.exists(json_path))

        # 로드 테스트
        loaded_data = load_json(json_path)
        self.assertEqual(loaded_data, self.test_data)

    def test_save_and_load_numpy(self):
        """NumPy 저장 및 로드 테스트"""
        test_array = np.array([[1, 2], [3, 4]])
        npy_path = os.path.join(self.test_dir, "test.npy")

        # 저장 테스트
        save_numpy(test_array, npy_path)
        self.assertTrue(os.path.exists(npy_path))

        # 로드 테스트
        loaded_array = load_numpy(npy_path)
        np.testing.assert_array_equal(loaded_array, test_array)

    def test_resolve_path(self):
        """경로 해결 테스트"""
        # 절대 경로 테스트
        abs_path = "/absolute/path/test.txt"
        self.assertEqual(resolve_path(abs_path), abs_path)

        # 상대 경로 + 루트 디렉토리 테스트
        rel_path = "relative/path/test.txt"
        root = "/root/dir"
        expected = os.path.join(root, rel_path)
        self.assertEqual(resolve_path(rel_path, root), expected)

        # 상대 경로만 테스트
        self.assertEqual(resolve_path(rel_path), rel_path)

    def test_get_device(self):
        """디바이스 감지 테스트"""
        # CPU만 있는 환경에서는 "cpu" 반환 예상
        device = get_device("auto")
        self.assertIn(device, ["cpu", "cuda:0"])

        # 명시적 설정 테스트
        self.assertEqual(get_device("cpu"), "cpu")
        self.assertEqual(get_device("cuda:0"), "cuda:0")

    def test_validate_file_exists(self):
        """파일 존재 검증 테스트"""
        # 존재하는 파일
        existing_file = os.path.join(self.test_dir, "existing.txt")
        with open(existing_file, 'w') as f:
            f.write("test")

        # 성공 케이스 (예외 발생하지 않음)
        validate_file_exists(existing_file)

        # 실패 케이스
        non_existing_file = os.path.join(self.test_dir, "non_existing.txt")
        with self.assertRaises(FileNotFoundError):
            validate_file_exists(non_existing_file, "테스트 파일")

    def test_format_number(self):
        """숫자 포맷팅 테스트"""
        self.assertEqual(format_number(1.23456), "1.2346")
        self.assertEqual(format_number(1.23456, 2), "1.23")
        self.assertEqual(format_number(1.23456, 6), "1.234560")

    def test_jsonl_with_empty_lines(self):
        """빈 줄이 포함된 JSONL 파일 테스트"""
        jsonl_path = os.path.join(self.test_dir, "test_with_empty.jsonl")
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            f.write('\n')  # 빈 줄
            f.write(json.dumps(self.test_data[0]) + '\n')
            f.write('\n')  # 빈 줄
            f.write('\n')  # 빈 줄
            f.write(json.dumps(self.test_data[1]) + '\n')
            f.write('\n')  # 빈 줄

        results = list(read_jsonl(jsonl_path))
        self.assertEqual(len(results), 2)

if __name__ == '__main__':
    # 로깅 설정 (테스트 중에도 로그 출력)
    setup_logging("INFO")

    # 테스트 실행
    unittest.main(verbosity=2)
