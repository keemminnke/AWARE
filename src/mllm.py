# src/mllm.py
import os
import random
import torch
from PIL import Image
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModelForVision2Seq, AutoProcessor
import torch.nn.functional as F

# For API models (uncomment and configure if you use them)
# import openai
# import google.generativeai as genai
# import anthropic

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
        """내부적으로 MLLM 모델과 관련 프로세서를 로드합니다."""
        print(f"Initializing MLLM: {self.model_name} on {self.device}...")

        if self.model_name == "Qwen2.5-VL-7B-Instruct":
            try:
                self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True)
                self.model = AutoModelForVision2Seq.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", trust_remote_code=True)
                self.model.to(self.device)
                self.model.eval()
            except Exception as e:
                print(f"Error loading Qwen2.5-VL-7B-Instruct: {e}")
                raise

        elif self.model_name in ["GPT-4o", "Gemini-2.5-Pro", "Claude-Sonnet-4"]:
            # API 모델은 여기서 초기화
            # 사용하면 돈 들텐데..
            if self.model_name == "GPT-4o":
                # openai.api_key = os.getenv("OPENAI_API_KEY")
                # self.client = openai.OpenAI()
                print(f"OpenAI client for {self.model_name} initialized (STUB).")
                pass
            elif self.model_name == "Gemini-2.5-Pro":
                # genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
                # self.client = genai.GenerativeModel('gemini-1.5-pro-latest') # 또는 'gemini-pro-vision'
                print(f"Google Gemini client for {self.model_name} initialized (STUB).")
                pass
            elif self.model_name == "Claude-Sonnet-4":
                # self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
                print(f"Anthropic Claude client for {self.model_name} initialized (STUB).")
                pass 

            # self.model = "API_MODEL_PLACEHOLDER"
            # self.tokenizer = "API_TOKENIZER_PLACEHOLDER"
            # self.processor = "API_PROCESSOR_PLACEHOLDER"
        else:
            raise ValueError(f"Unknown MLLM model: {self.model_name}")

        print(f"MLLM {self.model_name} loaded successfully!")

    def generate_answer(self, question: str, image_paths: List[str]) -> str:
        """
        MLLM 모델을 사용하여 질문에 대한 답변을 생성
        :param question: 텍스트 질문 (str)
        :param image_paths: 이미지 파일 경로 리스트 (List[str])
        :return: 생성된 답변 텍스트 (str)
        """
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
                return "Answer: I cannot generate an answer without a question or images."

            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": img} for img in pil_images],
                        {"type": "text", "text": question}  
                    ]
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
                    outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=256)

                generated_text = self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
                # Qwen 모델의 응답 형식에 따라 불필요한 시작/끝 태그 제거
                generated_text = generated_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                if generated_text.lower().startswith("answer:"):
                    return generated_text
                else:
                    return f"Answer: {generated_text}" # 논문 형식에 맞춤
            except Exception as e:
                print(f"Error during Qwen2.5-VL generation: {e}")
                return f"Answer: An error occurred during generation for {self.model_name}."

        elif self.model_name in ["GPT-4o", "Gemini-2.5-Pro", "Claude-Sonnet-4"]:
            # --- API 모델 호출 STUB 구현 ---
            # 예시:
            # if self.model_name == "GPT-4o":
            #     image_data_list = []
            #     for img in pil_images:
            #         buffered = io.BytesIO()
            #         img.save(buffered, format="JPEG")
            #         img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            #         image_data_list.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}})
            #
            #     content_parts = image_data_list + [{"type": "text", "text": question}]
            #     
            #     response = self.client.chat.completions.create(
            #         model="gpt-4o",
            #         messages=[{"role": "user", "content": content_parts}],
            #         max_tokens=512
            #     )
            #     return f"Answer: {response.choices[0].message.content.strip()}"
            # else:
            images_info = f"[{len(image_paths)} images]" if image_paths else "[no images]"
            return f"Answer: <API Call STUB for {self.model_name} {images_info}>: Generated response for query -> {question[:120]}..."

        else:
            images_info = f"[{len(image_paths)} images]" if image_paths else "[no images]"
            return f"Answer: <UNIMPLEMENTED MLLM {self.model_name} {images_info}>: Generated response for query -> {question[:120]}..."

class LLMAsJudge:
    """
    LLM을 평가자로 사용하는 클래스
    OpenAI o4-mini API 호출 로직 구현 필요 -> API 말고 오픈소스모델로 평가해야할듯 ?
    """
    def __init__(self, judge_model_name="OpenAI o4-mini"):
        self.judge_model_name = judge_model_name
        print(f"Initializing LLM-as-Judge: {judge_model_name}...")
        # 실제 OpenAI API 클라이언트 초기화 등의 코드가 여기에 들어갑니다.
        # 예: self.client = openai.OpenAI(...)

    def evaluate_answer(self, question: str, ground_truth_answer: str, student_answer: str) -> float:
        """
        LLM 평가자를 사용하여 답변의 정확도를 평가
        :param question: 원본 질문
        :param ground_truth_answer: 정답
        :param student_answer: MLLM이 생성한 답변
        :return: 0.0 (오답), 0.5 (부분 정답), 1.0 (정답) 사이의 점수
        """
        # 논문의 'Prompt Template For Automatic Evaluation'을 참고하여
        # 프롬프트를 구성하고 LLM API를 호출하는 로직이 필요
        # 예: prompt = build_judge_prompt(question, ground_truth_answer, student_answer)
        #     response = self.client.chat.completions.create(...)
        #     score_str = extract_score(response.choices[0].message.content)
        #     return float(score_str)

        # 더미 평가 (실제 평가 로직을 대체해야 함) !!!!!!!!!!!!!!!!!1
        gt_lower = ground_truth_answer.lower()
        student_lower = student_answer.lower()
 
        # 논문에서는 'exact-match or recall-based metrics to assess answer correctness'의 한계를 지적하며 'LLM-as-Judge'를 도입.

        # Qwen 모델의 답변은 "Answer: "로 시작한다고 가정
        processed_student_answer = student_lower.replace("answer:", "").strip()
        processed_gt_answer = gt_lower.replace("answer:", "").strip() # GT도 혹시 Answer: 가 붙어있다면 제거

        # 정답으로 간주될 만한 키워드 (예시)
        # 실제로는 MLLM-as-Judge 프롬프트를 통해 LLM에게 판단을 맡겨야 함
        if processed_gt_answer in processed_student_answer:
            return 1.0
        
        # 부분 정답이나 모호한 경우
        elif any(keyword in processed_student_answer for keyword in processed_gt_answer.split()) and random.random() < 0.3:
            return 0.5
            
        # "I don't know" 같은 회피성 답변은 0점
        elif "i don't know" in processed_student_answer or "not enough information" in processed_student_answer:
            return 0.0
        
        # 그 외에는 기본적으로 오답
        return 0.0