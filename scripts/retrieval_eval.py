#!/usr/bin/env python
import argparse, json, os, numpy as np
from tqdm import tqdm
import faiss
import torch
from transformers import CLIPProcessor, CLIPModel
from math import log2

def read_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            yield json.loads(line)

def group_by_species(jsonl):
    by_sp = {}
    rows = []
    for ex in read_jsonl(jsonl):
        rows.append(ex)
        by_sp.setdefault(ex["species"], []).append(ex)
    return rows, by_sp

def load_meta(meta_path, emb_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    embs = np.load(emb_path)
    assert len(items) == embs.shape[0]
    return items, embs

def mask_species(items):
    sp2idx = {}
    for idx, it in enumerate(items):
        sp2idx.setdefault(it["species"], []).append(idx)
    for k in sp2idx:
        sp2idx[k] = np.array(sp2idx[k], dtype=np.int64)
    return sp2idx

def encode_text(model, proc, texts, device):
    inputs = proc(text=texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k,v in inputs.items()}
    with torch.no_grad():
        feat = model.get_text_features(**inputs)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()

def recall_at_k(gt_set, hits):
    found = [h for h in hits if h in gt_set]
    return len(found) / len(gt_set) if len(gt_set)>0 else 0.0

def hit_at_k(gt_set, hits):
    return 1.0 if any(h in gt_set for h in hits) else 0.0

def ndcg_at_k(gt_set, hits):
    dcg = 0.0
    for i,h in enumerate(hits):
        rel = 1.0 if h in gt_set else 0.0
        if rel>0:
            dcg += 1.0 / log2(i+2)
    ideal = sum( (1.0/log2(i+2) for i in range(min(len(gt_set), len(hits)))) )
    return (dcg/ideal) if ideal>0 else 0.0

def hitcount_at_k(gt_set, hits):
    return sum(1 for h in hits if h in gt_set)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14-336")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items, embs = load_meta(args.meta, args.emb)
    sp2idx = mask_species(items)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model).to(device)
    model.eval()
    proc = CLIPProcessor.from_pretrained(args.model)

    rows, by_sp = group_by_species(args.jsonl)
    print(f"Queries: {len(rows)}, species: {len(by_sp)}")

    results = []
    K = args.topk

    for ex in tqdm(rows, desc="Retrieval+Metrics"):
        species = ex["species"]
        q = ex["question"]
        q_vec = encode_text(model, proc, [q], device)  # [1, D]

        idxs = sp2idx[species]
        sub = embs[idxs]  # [Ns, D]
        sims = (sub @ q_vec.T).squeeze(-1)
        topk_idx = np.argsort(-sims)[:K]
        local_hits = idxs[topk_idx].tolist()  # global indices

        # Ground-truth (clue) global indices for this query
        path2global = {it["path"]: i for i,it in enumerate(items)}
        gt_global = set()
        for im in ex["images"]:
            p = im["path"]
            # try exact match first; customize if paths differ
            if p in path2global and int(im["label"])==1:
                gt_global.add(path2global[p])

        Rk = recall_at_k(gt_global, local_hits)
        Hk = hit_at_k(gt_global, local_hits)
        N = ndcg_at_k(gt_global, local_hits)
        HC = hitcount_at_k(gt_global, local_hits)
        results.append({
            "question": q,
            "species": species,
            "topk_indices": local_hits,
            "metrics": {"recall@k": Rk, "hit@k": Hk, "ndcg@k": N, "hitcount@k": HC}
        })

    agg = {"recall@k":0.0, "hit@k":0.0, "ndcg@k":0.0, "hitcount@k":0.0}
    for r in results:
        for k in agg:
            agg[k] += r["metrics"][k]
    for k in agg:
        agg[k] /= len(results)
    print("Aggregate @{}:".format(K), agg)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
