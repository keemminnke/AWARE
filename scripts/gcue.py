#!/usr/bin/env python
import argparse

def compute_gcue(AZ, ANC, AGT, Ak, lam=0.5):
    B = lam * AZ + (1-lam) * ANC
    denom = (AGT - B)
    if abs(denom) < 1e-8:
        return float('nan')
    return (Ak - B) / denom

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--az", type=float, required=True)
    ap.add_argument("--anc", type=float, required=True)
    ap.add_argument("--agt", type=float, required=True)
    ap.add_argument("--ak", type=float, required=True)
    ap.add_argument("--lam", type=float, default=0.5)
    a = ap.parse_args()
    print(compute_gcue(a.az, a.anc, a.agt, a.ak, a.lam))
