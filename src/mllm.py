# src/mllm.py
import os
import random
import torch
import torch.nn.functional as F

from PIL import Image
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForVision2Seq, AutoProcessor


class MLLM:
    """
    Multimodal Large Language Model (MLLM)을 로드하고 답변을 생성하는 클래스.
    논문에서 평가된 MLLM들 (Qwen2.5-VL-7B-Instruct, GPT-4o, Gemini-2.5-Pro, Claude-Sonnet-4) 사용.
    """

    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.processor = None

        self._load_model_and_processor()

    def _load_model_and_processor(self):
        """load the MLLM model and associated processors"""
        print(f"Initializing MLLM: {self.model_name} on {self.device}...")

        if self.model_name == "Qwen2.5-VL-7B-Instruct":
            self.processor = AutoProcessor.from_pretrained(
                "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True
            )
            self.model = AutoModelForVision2Seq.from_pretrained(
                "Qwen/Qwen2.5-VL-7B-Instruct",
                dtype=torch.float16,
                trust_remote_code=True,
                # attn_implementation="eager",
            )
            self.model.to(self.device)
            self.model.eval()

            # # attention 'eager' 강제 & SDPA 비활성
            # try:
            #     if hasattr(self.model, "set_default_attn_implementation"):
            #         self.model.set_default_attn_implementation("eager")
            #     if hasattr(self.model.config, "_attn_implementation"):
            #         self.model.config._attn_implementation = "eager"
            # except Exception as e:
            #     print(f"[WARN] set_default_attn_implementation failed: {e}")

            # try:
            #     # 파일 상단 import된 torch, os 사용 (함수 내부 import 금지!)
            #     torch.backends.cuda.enable_flash_sdp(False)
            #     torch.backends.cuda.enable_mem_efficient_sdp(False)
            #     torch.backends.cuda.enable_math_sdp(True)
            #     os.environ["PYTORCH_SDP_BACKEND"] = "math"

            # except Exception as e:
            #     print(f"[WARN] disable SDPA backends failed: {e}")

        print(f"MLLM {self.model_name} loaded successfully!")

    def _build_prompt(self, mode: str, question: str) -> str:
        """
        논문 Table 11 취지를 반영한 간결 프롬프트 (Answer: <...> 한 줄)
        """
        if mode == "zero_shot":
            return f"""Please answer the question regarding a visual feature of an organism (animal, plant, etc.). 
            Please follow the answer format:'Answer:'
            Question: {question}"""

        elif mode in ["single_gt_clue", "single_non_clue"]:
            return f"""You will be given ONE image and a question.
                Use ONLY visual evidence from the image. Do NOT use external knowledge. 
                If insufficient, reply 'Answer: I don't know'.
                Format your final output as 'Answer:'
                Question: {question}"""

        else:
            # multi-image (Top-k / One-in-k)
            return f"""Please answer the question regarding a visual feature of an organism (animal, plant, etc.). 
            You will be provided with several images, all of them are regarding that organism, but not all images contain the key information for answering the question. 
            Only one to few images, or even none of them can be used to answer. 
            Please follow the answer format: 'Answer:'
            Question: {question}"""

    def generate_answer(
        self, question: str, image_paths: List[str], mode: str = "multi-image"
    ) -> str:
        """Generate answers to questions using the MLLM model"""
        pil_images = []
        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                pil_images.append(img)
            except FileNotFoundError:
                print(f"Warning: Image not found at {path}. Skipping.")
                continue
            except Exception as e:
                print(f"Error loading image {path}: {e}. Skipping.")
                continue

        if self.model_name == "Qwen2.5-VL-7B-Instruct":

            if not pil_images and not question:
                return (
                    "Answer: I cannot generate an answer without a question or images."
                )
            prompt = self._build_prompt(mode, question)
            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in pil_images],
                        {"type": "text", "text": prompt},
                    ],
                },
            ]

            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(self.model.device)

                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs, do_sample=False, max_new_tokens=256
                    )

                gen = self.processor.decode(outputs[0][inputs["input_ids"].shape[-1] :])

                gen = gen.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if gen.lower().startswith("answer:"):
                    return gen
                else:
                    return f"Answer: {gen}"

            except Exception as e:
                print(f"Error during Qwen2.5-VL generation: {e}")
                return f"Answer: An error occurred during generation for {self.model_name}."

        else:
            images_info = (
                f"[{len(image_paths)} images]" if image_paths else "[no images]"
            )
            return f"Answer: <UNIMPLEMENTED MLLM {self.model_name} {images_info}>: Generated response for query -> {question[:120]}..."


class LLMAsJudge:
    """
    LLM-as-Judge (논문 Table 12 규칙)
    - 출력: SCORE: 0 | 0.5 | 1
    """

    def __init__(self, judge_model_name="Qwen2.5-VL-7B-Instruct", device: str = "cuda"):
        self.judge_model_name = judge_model_name
        self.device = device
        print(f"Initializing LLM-as-Judge: {judge_model_name} on {device} ...")

        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            attn_implementation="eager",
        ).to(self.device)
        self.model.eval()

        # attention 'eager' 강제 & SDPA 비활성
        try:
            if hasattr(self.model, "set_default_attn_implementation"):
                self.model.set_default_attn_implementation("eager")
            if hasattr(self.model.config, "_attn_implementation"):
                self.model.config._attn_implementation = "eager"
        except Exception as e:
            print(f"[WARN] set_default_attn_implementation failed: {e}")

        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            os.environ["PYTORCH_SDP_BACKEND"] = "math"
        except Exception as e:
            print(f"[WARN] disable SDPA backends failed: {e}")

        print("LLM-as-Judge loaded.")

    def _judge_prompt(
        self, question: str, gold_answers: List[str], student_answer: str
    ) -> str:
        gold_str = "; ".join([a.strip() for a in gold_answers if a])
        return (
            "You are a strict grader for short answers.\n"
            "Given a question, gold answer(s), and a model answer, grade by these rules:\n"
            "- Output only one line: 'SCORE: X' where X ∈ {0, 0.5, 1}.\n"
            "- 1 if the model answer semantically matches the gold answer(s) and contains no hallucination.\n"
            "- 0.5 if partially correct but missing a key detail or slightly off.\n"
            "- 0 if incorrect, contradictory, irrelevant, or says 'I don't know'.\n\n"
            f"Question: {question}\n"
            f"Gold answer(s): {gold_str}\n"
            f"Model answer: {student_answer}\n"
            "Now respond with the score line only.\n"
            "SCORE:"
        )

    def evaluate_answer(
        self, question: str, gold_answers: List[str], student_answer: str
    ) -> float:
        prompt_text = self._judge_prompt(
            question, gold_answers, (student_answer or "").strip()
        )
        messages = [
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]}
        ]
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, do_sample=False, max_new_tokens=32
                )
            raw = self.processor.decode(
                outputs[0][inputs["input_ids"].shape[-1] :]
            ).strip()
            raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            m = re.search(
                r"SCORE:\s*(1(?:\.0)?|0\.5|0(?:\.0)?)", raw, flags=re.IGNORECASE
            )
            if m:
                val = float(m.group(1))
                if val in (0.0, 0.5, 1.0):
                    return val
        except Exception as e:
            print(f"[Judge ERROR] {e}")
        return 0.0
