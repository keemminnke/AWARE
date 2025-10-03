import re, unicodedata

def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s\-\.]", "", s)
    return s

def exact_match(pred: str, golds: list[str]) -> bool:
    p = normalize(pred)
    for g in golds:
        if p == normalize(g):
            return True
    return False
