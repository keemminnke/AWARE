#!/usr/bin/env python
import argparse, json, os, numpy as np
from tqdm import tqdm
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            yield json.loads(line)

def collect_unique_images(jsonl, img_root):
    uniq = {}
    items = []
    for ex in read_jsonl(jsonl):
        for im in ex["images"]:
            p = im["path"]
            full = p if os.path.isabs(p) else os.path.join(img_root, p) if img_root else p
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--img-root", default=None)
    ap.add_argument("--index", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    items = collect_unique_images(args.jsonl, args.img_root)
    print(f"Unique images: {len(items)}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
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
    np.save(args.emb, embs)
    with open(args.meta, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print("Done. Saved:", args.emb, args.meta)
    print("Note: Build the FAISS index / run metrics via retrieval_eval.py")

if __name__ == "__main__":
    main()
