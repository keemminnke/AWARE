import torch
from PIL import Image
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForVision2Seq, AutoProcessor
# For API models
# import openai
# import google.generativeai as genai
# import anthropic

# MLLM 모델과 프로세서/토크나이저를 미리 로드하여 재사용하기 위한 딕셔너리
_loaded_mllms = {}

def load_mllm(model_name: str, device: str):
    """모델 이름에 따라 MLLM 모델과 관련 프로세서를 로드합니다."""
    if model_name in _loaded_mllms:
        return _loaded_mllms[model_name]

    model, tokenizer, processor = None, None, None

    if model_name == "Qwen2.5-VL-7B-Instruct":  

        processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        model = AutoModelForVision2Seq.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    elif model_name == "GPT-4o":
        # 추가 필요
        print(f"Initializing OpenAI client for {model_name}...") 
        pass  

    if model is None:
        raise ValueError(f"Unknown MLLM model: {model_name}")

    _loaded_mllms[model_name] = (model, tokenizer, processor)
    return model, tokenizer, processor

def generate_answer_mllm(model_name: str, text_query: str, image_paths: List[str], device: str) -> str:
    """
    실제 MLLM을 사용하여 텍스트 쿼리와 이미지 경로 목록으로부터 답변을 생성합니다.
    """
    model, tokenizer, processor = load_mllm(model_name, device)

    # 1. 이미지 로드 및 전처리
    pil_images = []
    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((224, 224))  
            pil_images.append(img)
        except FileNotFoundError:
            print(f"Warning: Image not found at {path}. Skipping.")
            continue
     
    if model_name == "Qwen2.5-VL-7B-Instruct": 

        messages = [
            {
                "role": "user",
                "content": [ 
                    *[{"type": "image", "image": img} for img in pil_images],
                    {"type": "text", "text": text_query["question"]}
                ]
            },
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=512)

        generated_text = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        generated_text = generated_text.replace(text_inputs, "").strip() 

    elif model_name == "GPT-4o":
        # OpenAI API 호출 로직
        # chat_completion = model.chat.completions.create(
        #     model="gpt-4o",
        #     messages=[
        #         {
        #             "role": "user",
        #             "content": [{"type": "text", "text": text_query}] +
        #                        [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_encode_image(img_path)}"}} for img_path in image_paths]
        #         }
        #     ],
        #     max_tokens=512
        # )
        # generated_text = chat_completion.choices[0].message.content
        # generated_text = generate_answer_stub(model_name, text_query, image_paths) 

    else:
        # 다른 MLLM에 대한 로직
        generated_text = generate_answer_stub(model_name, text_query, image_paths)
    
    return generated_text

# gen = generate_answer_mllm("Qwen2.5-VL-7B-Instruct", "What is the color?", [], device=retrieval_system.device)