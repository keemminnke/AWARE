#!/usr/bin/env python
import argparse, json, os, numpy as np
from tqdm import tqdm
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from utils import read_jsonl, save_json, save_numpy, resolve_path, setup_logging, get_device, validate_file_exists

# 로깅 설정
setup_logging()

def collect_unique_images(jsonl, img_root):
    """
    JSONL 파일에서 고유한 이미지를 수집하는 함수

    Args:
        jsonl: JSONL 파일 경로
        img_root: 이미지 루트 디렉토리

    Returns:
        고유 이미지 정보 리스트
    """
    uniq = {}
    items = []
    for ex in read_jsonl(jsonl):
        for im in ex["images"]:
            p = im["path"]
            full = resolve_path(p, img_root)
            if full not in uniq:
                idx = len(items)
                uniq[full] = idx
                items.append({
                    "path": full,
                    "species": ex["species"],
                    "label": int(im["label"])
                })
    return items

def load_image(path):
    img = Image.open(path).convert("RGB")
    return img

def main():
    ap = argparse.ArgumentParser(description="CLIP 이미지 임베딩 및 FAISS 인덱스 구축")
    ap.add_argument("--jsonl", required=True, help="입력 JSONL 파일")
    ap.add_argument("--img-root", default=None, help="이미지 루트 디렉토리")
    ap.add_argument("--index", required=True, help="출력 FAISS 인덱스 파일")
    ap.add_argument("--emb", required=True, help="출력 임베딩 파일")
    ap.add_argument("--meta", required=True, help="출력 메타데이터 파일")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14-336", help="CLIP 모델 이름")
    ap.add_argument("--batch-size", type=int, default=64, help="배치 크기")
    ap.add_argument("--device", default="auto", help="사용할 디바이스 (auto, cuda, cpu)")
    ap.add_argument("--log-level", default="INFO", help="로그 레벨")
    args = ap.parse_args()

    # 로깅 레벨 설정
    setup_logging(args.log_level)

    # 입력 파일 검증
    validate_file_exists(args.jsonl, "입력 JSONL 파일")

    items = collect_unique_images(args.jsonl, args.img_root)
    print(f"고유 이미지 개수: {len(items)}")

    device = torch.device(get_device(args.device))
    model = CLIPModel.from_pretrained(args.model).to(device)
    model.eval()
    proc = CLIPProcessor.from_pretrained(args.model)

    all_embs = []
    bs = args.batch_size
    for i in tqdm(range(0, len(items), bs), desc="Embedding images"):
        batch_paths = [items[j]["path"] for j in range(i, min(i+bs, len(items)))]
        imgs = [load_image(p) for p in batch_paths]
        inputs = proc(images=imgs, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k,v in inputs.items()}
        with torch.no_grad():
            im = model.get_image_features(**inputs)  # [B, D]
            im = im / im.norm(dim=-1, keepdim=True)
        all_embs.append(im.cpu().numpy())

    embs = np.concatenate(all_embs, axis=0)
    save_numpy(embs, args.emb)
    save_json(items, args.meta)

    print(f"완료. 저장된 파일들: {args.emb}, {args.meta}")
    print("참고: FAISS 인덱스 구축 및 메트릭 평가는 retrieval_eval.py에서 수행하세요.")

if __name__ == "__main__":
    main()
