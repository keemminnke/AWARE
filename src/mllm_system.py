#!/usr/bin/env python
"""
Visual-RAG MLLM 시스템 모듈
다양한 멀티모달 대형 언어 모델 지원
"""
import os
import logging
import torch
from typing import List, Dict, Any, Optional, Union
from PIL import Image
import json

from .utils import get_device, validate_file_exists

logger = logging.getLogger(__name__)


class MLLMAdapter:
    """
    MLLM 어댑터 기본 클래스
    """

    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = get_device(device)
        self.model = None
        self.processor = None

    def load_model(self):
        """모델 로드"""
        raise NotImplementedError

    def generate_response(
        self, question: str, images: List[str], max_length: int = 512
    ) -> str:
        """
        질문과 이미지에 대한 응답 생성

        Args:
            question: 질문 텍스트
            images: 이미지 경로 리스트
            max_length: 최대 생성 길이

        Returns:
            생성된 응답
        """
        raise NotImplementedError

    def format_prompt(self, question: str, images: List[str]) -> str:
        """
        프롬프트 포맷팅

        Args:
            question: 질문 텍스트
            images: 이미지 경로 리스트

        Returns:
            포맷팅된 프롬프트
        """
        raise NotImplementedError


class Qwen2VLAdapter(MLLMAdapter):
    """
    Qwen2-VL 모델 어댑터
    """

    def __init__(
        self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct", device: str = "auto"
    ):
        super().__init__(model_name, device)
        self.load_model()

    def load_model(self):
        """Qwen2-VL 모델 로드"""
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer

            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device != "cpu" else None,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            logger.info(f"Qwen2-VL 모델 로드 완료: {self.model_name}")
        except Exception as e:
            logger.error(f"Qwen2-VL 모델 로드 실패: {e}")
            raise

    def format_prompt(self, question: str, images: List[str]) -> str:
        """Qwen2-VL 프롬프트 포맷팅"""
        # 기본 프롬프트 템플릿
        prompt = f"<|im_start|>user\n"
        prompt += f"Question: {question}\n"

        # 이미지 토큰 추가
        for i, img_path in enumerate(images):
            prompt += f"<|image_{i}|>\n"

        prompt += "<|im_end|>\n<|im_start|>assistant\n"

        return prompt

    def generate_response(
        self, question: str, images: List[str], max_length: int = 512
    ) -> str:
        """Qwen2-VL 응답 생성"""
        try:
            # 프롬프트 포맷팅
            prompt = self.format_prompt(question, images)

            # 이미지 로드
            pil_images = []
            for img_path in images:
                if os.path.exists(img_path):
                    pil_images.append(Image.open(img_path).convert("RGB"))
                else:
                    logger.warning(f"이미지 파일을 찾을 수 없습니다: {img_path}")
                    continue

            # 토큰화
            inputs = self.tokenizer(prompt, images=pil_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 생성
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )

            # 응답 디코딩
            response = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

            return response.strip()

        except Exception as e:
            logger.error(f"Qwen2-VL 응답 생성 실패: {e}")
            return "응답 생성에 실패했습니다."


class LLaVAAdapter(MLLMAdapter):
    """
    LLaVA 모델 어댑터
    """

    def __init__(
        self, model_name: str = "llava-hf/llava-1.5-7b-hf", device: str = "auto"
    ):
        super().__init__(model_name, device)
        self.load_model()

    def load_model(self):
        """LLaVA 모델 로드"""
        try:
            from transformers import LlavaForConditionalGeneration, LlavaProcessor

            self.model = LlavaForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device != "cpu" else None,
            )
            self.processor = LlavaProcessor.from_pretrained(self.model_name)

            logger.info(f"LLaVA 모델 로드 완료: {self.model_name}")
        except Exception as e:
            logger.error(f"LLaVA 모델 로드 실패: {e}")
            raise

    def format_prompt(self, question: str, images: List[str]) -> str:
        """LLaVA 프롬프트 포맷팅"""
        return f"USER: <image>\n{question}\nASSISTANT:"

    def generate_response(
        self, question: str, images: List[str], max_length: int = 512
    ) -> str:
        """LLaVA 응답 생성"""
        try:
            # 첫 번째 이미지만 사용 (LLaVA는 단일 이미지 지원)
            if images:
                image_path = images[0]
                if os.path.exists(image_path):
                    image = Image.open(image_path).convert("RGB")
                else:
                    logger.warning(f"이미지 파일을 찾을 수 없습니다: {image_path}")
                    return "이미지를 로드할 수 없습니다."
            else:
                return "이미지가 제공되지 않았습니다."

            # 프롬프트 포맷팅
            prompt = self.format_prompt(question, images)

            # 처리
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 생성
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )

            # 응답 디코딩
            response = self.processor.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

            return response.strip()

        except Exception as e:
            logger.error(f"LLaVA 응답 생성 실패: {e}")
            return "응답 생성에 실패했습니다."


class InternVLAdapter(MLLMAdapter):
    """
    InternVL 모델 어댑터
    """

    def __init__(
        self, model_name: str = "OpenGVLab/InternVL-3-8B", device: str = "auto"
    ):
        super().__init__(model_name, device)
        self.load_model()

    def load_model(self):
        """InternVL 모델 로드"""
        try:
            from transformers import InternVLForConditionalGeneration, InternVLProcessor

            self.model = InternVLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map="auto" if self.device != "cpu" else None,
            )
            self.processor = InternVLProcessor.from_pretrained(self.model_name)

            logger.info(f"InternVL 모델 로드 완료: {self.model_name}")
        except Exception as e:
            logger.error(f"InternVL 모델 로드 실패: {e}")
            raise

    def format_prompt(self, question: str, images: List[str]) -> str:
        """InternVL 프롬프트 포맷팅"""
        return (
            f"<|im_start|>user\n<image>\n{question}<|im_end|>\n<|im_start|>assistant\n"
        )

    def generate_response(
        self, question: str, images: List[str], max_length: int = 512
    ) -> str:
        """InternVL 응답 생성"""
        try:
            # 이미지 로드
            pil_images = []
            for img_path in images:
                if os.path.exists(img_path):
                    pil_images.append(Image.open(img_path).convert("RGB"))
                else:
                    logger.warning(f"이미지 파일을 찾을 수 없습니다: {img_path}")
                    continue

            # 프롬프트 포맷팅
            prompt = self.format_prompt(question, images)

            # 처리
            inputs = self.processor(text=prompt, images=pil_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 생성
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )

            # 응답 디코딩
            response = self.processor.decode(
                outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

            return response.strip()

        except Exception as e:
            logger.error(f"InternVL 응답 생성 실패: {e}")
            return "응답 생성에 실패했습니다."


class MLLMFactory:
    """
    MLLM 팩토리 클래스
    """

    @staticmethod
    def create_mllm(model_name: str, device: str = "auto") -> MLLMAdapter:
        """
        MLLM 인스턴스 생성

        Args:
            model_name: 모델 이름
            device: 디바이스

        Returns:
            MLLM 어댑터 인스턴스
        """
        model_name_lower = model_name.lower()

        if "qwen2" in model_name_lower or "qwen" in model_name_lower:
            return Qwen2VLAdapter(model_name, device)
        elif "llava" in model_name_lower:
            return LLaVAAdapter(model_name, device)
        elif "internvl" in model_name_lower:
            return InternVLAdapter(model_name, device)
        else:
            # 기본적으로 Qwen2-VL 사용
            logger.warning(f"지원하지 않는 모델: {model_name}, Qwen2-VL 사용")
            return Qwen2VLAdapter("Qwen/Qwen2-VL-2B-Instruct", device)


class VisualRAGSystem:
    """
    Visual-RAG 통합 시스템
    """

    def __init__(self, retriever, mllm: MLLMAdapter, k: int = 5):
        """
        Args:
            retriever: 검색 시스템
            mllm: MLLM 어댑터
            k: 검색할 이미지 수
        """
        self.retriever = retriever
        self.mllm = mllm
        self.k = k

    def answer_question(
        self, question: str, species: str = None, max_length: int = 512
    ) -> Dict[str, Any]:
        """
        질문에 대한 답변 생성

        Args:
            question: 질문 텍스트
            species: 종 필터 (선택사항)
            max_length: 최대 생성 길이

        Returns:
            답변 결과 딕셔너리
        """
        try:
            # 이미지 검색
            if species:
                retrieved_images = self.retriever.retrieve(
                    question, k=self.k, species_filter=[species]
                )
            else:
                retrieved_images = self.retriever.retrieve(question, k=self.k)

            # 이미지 경로 추출
            image_paths = [img["image_path"] for img in retrieved_images]

            # MLLM으로 답변 생성
            response = self.mllm.generate_response(question, image_paths, max_length)

            return {
                "question": question,
                "answer": response,
                "retrieved_images": retrieved_images,
                "num_images": len(image_paths),
            }

        except Exception as e:
            logger.error(f"질문 답변 생성 실패: {e}")
            return {
                "question": question,
                "answer": "답변 생성에 실패했습니다.",
                "retrieved_images": [],
                "num_images": 0,
                "error": str(e),
            }

    def evaluate_baseline(
        self,
        question: str,
        clue_images: List[str] = None,
        non_clue_images: List[str] = None,
        max_length: int = 512,
    ) -> Dict[str, Any]:
        """
        베이스라인 실험 수행

        Args:
            question: 질문 텍스트
            clue_images: 단서 이미지 리스트
            non_clue_images: 방해 이미지 리스트
            max_length: 최대 생성 길이

        Returns:
            베이스라인 결과 딕셔너리
        """
        results = {}

        # Zero-shot (이미지 없음)
        try:
            zero_shot_response = self.mllm.generate_response(question, [], max_length)
            results["zero_shot"] = {"answer": zero_shot_response, "num_images": 0}
        except Exception as e:
            logger.error(f"Zero-shot 실패: {e}")
            results["zero_shot"] = {"answer": "실패", "error": str(e)}

        # GT Clue (단서 이미지)
        if clue_images:
            try:
                clue_response = self.mllm.generate_response(
                    question, clue_images, max_length
                )
                results["gt_clue"] = {
                    "answer": clue_response,
                    "num_images": len(clue_images),
                }
            except Exception as e:
                logger.error(f"GT Clue 실패: {e}")
                results["gt_clue"] = {"answer": "실패", "error": str(e)}

        # Non-clue (방해 이미지)
        if non_clue_images:
            try:
                non_clue_response = self.mllm.generate_response(
                    question, non_clue_images, max_length
                )
                results["non_clue"] = {
                    "answer": non_clue_response,
                    "num_images": len(non_clue_images),
                }
            except Exception as e:
                logger.error(f"Non-clue 실패: {e}")
                results["non_clue"] = {"answer": "실패", "error": str(e)}

        return results


if __name__ == "__main__":
    # 테스트 코드
    import logging

    logging.basicConfig(level=logging.INFO)

    # MLLM 팩토리 테스트
    mllm = MLLMFactory.create_mllm("Qwen/Qwen2-VL-2B-Instruct")
    print(f"MLLM 모델: {mllm.model_name}")

    # 프롬프트 포맷팅 테스트
    prompt = mllm.format_prompt("What is this?", ["test.jpg"])
    print(f"프롬프트: {prompt}")
