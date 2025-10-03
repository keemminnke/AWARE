#!/usr/bin/env python
"""
환경 설정 모듈 테스트
"""
import unittest
import tempfile
import json
import os
from pathlib import Path

from config import (
    VisualRAGConfig, ModelConfig, EvaluationConfig, LoggingConfig,
    load_config, save_config, setup_from_env
)

class TestConfig(unittest.TestCase):
    """환경 설정 테스트"""

    def setUp(self):
        """테스트 설정"""
        self.test_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.test_dir, "test_config.json")

    def tearDown(self):
        """테스트 정리"""
        import shutil
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_default_config(self):
        """기본 설정 테스트"""
        config = VisualRAGConfig()

        self.assertEqual(config.models.name, "openai/clip-vit-large-patch14-336")
        self.assertEqual(config.models.device, "auto")
        self.assertEqual(config.evaluation.topk, 30)
        self.assertEqual(config.logging.level, "INFO")

    def test_save_and_load_config(self):
        """설정 저장 및 로드 테스트"""
        # 테스트 설정 생성
        config = VisualRAGConfig(
            models=ModelConfig(
                name="test-model",
                device="cpu",
                batch_size=32
            ),
            evaluation=EvaluationConfig(
                topk=50,
                k_list="1,2,5",
                runs=3
            ),
            logging=LoggingConfig(
                level="DEBUG"
            )
        )

        # 설정 저장
        save_config(config, self.config_path)
        self.assertTrue(os.path.exists(self.config_path))

        # 설정 로드
        loaded_config = load_config(self.config_path)

        # 검증
        self.assertEqual(loaded_config.models.name, "test-model")
        self.assertEqual(loaded_config.models.device, "cpu")
        self.assertEqual(loaded_config.models.batch_size, 32)
        self.assertEqual(loaded_config.evaluation.topk, 50)
        self.assertEqual(loaded_config.evaluation.k_list, "1,2,5")
        self.assertEqual(loaded_config.evaluation.runs, 3)
        self.assertEqual(loaded_config.logging.level, "DEBUG")

    def test_config_with_defaults(self):
        """기본값이 포함된 설정 테스트"""
        # 최소 설정만으로 설정 객체 생성
        config = VisualRAGConfig(
            models=ModelConfig(name="custom-model")
        )

        # 저장 후 로드
        save_config(config, self.config_path)
        loaded_config = load_config(self.config_path)

        # 명시적 설정 확인
        self.assertEqual(loaded_config.models.name, "custom-model")
        # 기본값들 확인
        self.assertEqual(loaded_config.models.device, "auto")
        self.assertEqual(loaded_config.evaluation.topk, 30)
        self.assertEqual(loaded_config.logging.level, "INFO")

    def test_env_config(self):
        """환경 변수 설정 테스트"""
        # 환경 변수 설정
        test_env = {
            "VISUAL_RAG_MODEL": "env-model",
            "VISUAL_RAG_DEVICE": "cpu",
            "VISUAL_RAG_BATCH_SIZE": "128",
            "VISUAL_RAG_TOPK": "100",
            "VISUAL_RAG_LOG_LEVEL": "ERROR"
        }

        # 환경 변수 설정
        original_env = {}
        for key, value in test_env.items():
            original_env[key] = os.environ.get(key)
            os.environ[key] = value

        try:
            # 환경 변수에서 설정 로드
            config = setup_from_env()

            # 검증
            self.assertEqual(config.models.name, "env-model")
            self.assertEqual(config.models.device, "cpu")
            self.assertEqual(config.models.batch_size, 128)
            self.assertEqual(config.evaluation.topk, 100)
            self.assertEqual(config.logging.level, "ERROR")

        finally:
            # 환경 변수 복원
            for key, value in original_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

if __name__ == '__main__':
    unittest.main(verbosity=2)
