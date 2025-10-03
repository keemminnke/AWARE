# Plug-in adapters for different MLLMs.
# Implement `generate(self, question:str, image_paths:list[str]) -> str`

from abc import ABC, abstractmethod

class MLLMAdapter(ABC):
    @abstractmethod
    def generate(self, question, image_paths):
        ...

class Qwen2VLAdapter(MLLMAdapter):
    """
    Requires transformers>=4.43 and model: Qwen/Qwen2-VL-2B-Instruct
    Example install:
        pip install "transformers>=4.43" pillow torch
    """
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", device="cuda:0"):
        from transformers import AutoProcessor, AutoModelForCausalLM
        import torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto", trust_remote_code=True
        )

    def generate(self, question, image_paths):
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in image_paths]
        messages = [
            {"role":"user","content":[*([{"type":"image", "image":img} for img in images]), {"type":"text","text":question}]}
        ]
        inputs = self.proc.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with self.proc.as_target_processor():
            image_inputs = self.proc(images, return_tensors="pt").to(self.model.device)
        gen = self.model.generate(**image_inputs, input_ids=inputs["input_ids"], max_new_tokens=64)
        out = self.proc.batch_decode(gen, skip_special_tokens=True)[0]
        return out.split("assistant\n")[-1].strip()

class MockAdapter(MLLMAdapter):
    """For testing the pipeline without heavy models"
    """
    def generate(self, question, image_paths):
        return "unknown"
