#!/usr/bin/env python
import argparse, json, random
from tqdm import tqdm
from collections import defaultdict
from judge import exact_match
from mllm_adapters import Qwen2VLAdapter, MockAdapter

def read_jsonl(p):
    with open(p,'r',encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if not line: continue
            yield json.loads(line)

def load_retrieval(retr_path):
    return [json.loads(l) for l in open(retr_path, 'r', encoding='utf-8')]

def build_items(meta_path):
    return json.load(open(meta_path, 'r', encoding='utf-8'))

def run_zero_shot(adapter, question):
    return adapter.generate(question, [])

def run_gt_clue(adapter, question, species_items, runs=5):
    preds = []
    clue_paths = [it["path"] for it in species_items if it["label"]==1]
    if not clue_paths:
        return []
    for _ in range(runs):
        p = random.choice(clue_paths)
        preds.append(adapter.generate(question, [p]))
    return preds

def run_non_clue(adapter, question, species_items):
    non_paths = [it["path"] for it in species_items if it["label"]==0]
    if not non_paths:
        return []
    p = random.choice(non_paths)
    return [adapter.generate(question, [p])]

def run_topk(adapter, question, retrieval_indices, items, ks):
    preds = {}
    for k in ks:
        idxs = retrieval_indices[:k]
        paths = [items[i]["path"] for i in idxs]
        preds[k] = adapter.generate(question, paths)
    return preds

def run_1_in_k(adapter, question, species_items, ks, runs=1):
    preds = {}
    clue_paths = [it["path"] for it in species_items if it["label"]==1]
    non_paths = [it["path"] for it in species_items if it["label"]==0]
    if not clue_paths or not non_paths:
        return preds
    for k in ks:
        cur = []
        for _ in range(runs):
            c = random.choice(clue_paths)
            ns = random.sample(non_paths, k-1) if len(non_paths)>=k-1 else non_paths
            paths = [c] + ns
            pred = adapter.generate(question, paths)
            cur.append(pred)
        preds[k] = cur
    return preds

def acc_from_preds(preds, golds):
    if isinstance(preds, str):
        preds = [preds]
    hits = sum(1 for p in preds if exact_match(p, golds))
    return hits / len(preds) if preds else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--retr", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--mllm", default="qwen2vl-2b-instruct")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--k-list", default="1,5,10,30")
    ap.add_argument("--runs", type=int, default=5, help="GT-clue repetitions")
    args = ap.parse_args()

    if args.mllm == "qwen2vl-2b-instruct":
        adapter = Qwen2VLAdapter(device=args.device)
    else:
        adapter = MockAdapter()

    ks = [int(x) for x in args.k_list.split(",")]
    items = build_items(args.meta)
    retrieval = load_retrieval(args.retr)

    sp2items = {}
    for it in items:
        sp2items.setdefault(it["species"], []).append(it)

    metrics = defaultdict(float)
    count = 0

    for ex, ret in tqdm(zip(read_jsonl(args.jsonl), retrieval), desc="RAG Eval"):
        assert ex["question"] == ret["question"]
        q = ex["question"]
        golds = ex.get("answers", [])
        species = ex["species"]
        species_items = sp2items.get(species, [])

        # Zero-shot
        p_z = run_zero_shot(adapter, q)
        A_Z = acc_from_preds(p_z, golds)

        # GT clue
        p_gt = run_gt_clue(adapter, q, species_items, runs=args.runs)
        A_GT = acc_from_preds(p_gt, golds)

        # Non-clue
        p_nc = run_non_clue(adapter, q, species_items)
        A_NC = acc_from_preds(p_nc, golds)

        # Top-k
        Ak_topk = {}
        for k in ks:
            p_k = run_topk(adapter, q, ret["topk_indices"], items, [k])[k]
            Ak_topk[k] = acc_from_preds(p_k, golds)

        # 1-in-k
        Ak_1ink = {}
        one_in_k = run_1_in_k(adapter, q, species_items, ks, runs=1)
        for k in ks:
            Ak_1ink[k] = acc_from_preds(one_in_k.get(k, []), golds)

        metrics["A_Z"] += A_Z
        metrics["A_GT"] += A_GT
        metrics["A_NC"] += A_NC
        for k in ks:
            metrics[f"A_topk@{k}"] += Ak_topk[k]
            metrics[f"A_1ink@{k}"] += Ak_1ink[k]
        count += 1

    for k in list(metrics.keys()):
        metrics[k] /= max(count,1)

    lam = 0.5
    AZ, ANC, AGT = metrics["A_Z"], metrics["A_NC"], metrics["A_GT"]
    for k in ks:
        Ak = metrics[f"A_1ink@{k}"]
        B = lam*AZ + (1-lam)*ANC
        denom = (AGT - B) if abs(AGT-B)>1e-8 else 1.0
        metrics[f"gCUE@{k}"] = (Ak - B)/denom

    print("=== Aggregated Results ===")
    for k,v in metrics.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main()
