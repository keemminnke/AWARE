#!/usr/bin/env python
import argparse, json, os, numpy as np
from tqdm import tqdm
import faiss
import torch
from transformers import CLIPProcessor, CLIPModel
from math import log2
from utils import read_jsonl, load_json, load_numpy, save_json, setup_logging, get_device, validate_file_exists, format_number

# 로깅 설정
setup_logging()

def group_by_species(jsonl):
    """
    JSONL 파일을 종별로 그룹화하는 함수

    Args:
        jsonl: JSONL 파일 경로

    Returns:
        전체 데이터와 종별 그룹화된 데이터
    """
    by_sp = {}
    rows = []
    for ex in read_jsonl(jsonl):
        rows.append(ex)
        by_sp.setdefault(ex["species"], []).append(ex)
    return rows, by_sp

def load_meta(meta_path, emb_path):
    """
    메타데이터와 임베딩을 로드하는 함수

    Args:
        meta_path: 메타데이터 파일 경로
        emb_path: 임베딩 파일 경로

    Returns:
        아이템 리스트와 임베딩 배열
    """
    items = load_json(meta_path)
    embs = load_numpy(emb_path)
    if len(items) != embs.shape[0]:
        raise ValueError(f"아이템 개수({len(items)})와 임베딩 개수({embs.shape[0]})가 일치하지 않습니다.")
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
    ap = argparse.ArgumentParser(description="종별 검색 및 메트릭 평가")
    ap.add_argument("--jsonl", required=True, help="입력 JSONL 파일")
    ap.add_argument("--index", required=True, help="FAISS 인덱스 파일")
    ap.add_argument("--emb", required=True, help="임베딩 파일")
    ap.add_argument("--meta", required=True, help="메타데이터 파일")
    ap.add_argument("--topk", type=int, default=30, help="Top-K 개수")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14-336", help="CLIP 모델 이름")
    ap.add_argument("--device", default="auto", help="사용할 디바이스 (auto, cuda, cpu)")
    ap.add_argument("--out", required=True, help="출력 결과 파일")
    ap.add_argument("--log-level", default="INFO", help="로그 레벨")
    args = ap.parse_args()

    # 로깅 레벨 설정
    setup_logging(args.log_level)

    # 입력 파일 검증
    validate_file_exists(args.jsonl, "입력 JSONL 파일")
    validate_file_exists(args.meta, "메타데이터 파일")
    validate_file_exists(args.emb, "임베딩 파일")

    items, embs = load_meta(args.meta, args.emb)
    sp2idx = mask_species(items)
    device = torch.device(get_device(args.device))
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

    print(f"종합 결과 @{K}:")
    for k, v in agg.items():
        print(f"  {k}: {format_number(v)}")

    # 결과 저장
    save_json(results, args.out.replace('.jsonl', '.json'))  # JSONL 대신 JSON으로 저장 변경

    # JSONL 파일도 생성 (기존 호환성 유지)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"결과가 저장되었습니다: {args.out}")

if __name__ == "__main__":
    main()
