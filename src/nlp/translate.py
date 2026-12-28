"""Gardiner codes -> English (hiero-transformer) -> Arabic (NLLB).

Run once from the project root:  python -m src.nlp.translate --setup
Then:                            python -m src.nlp.translate "D21 N35"
"""
import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HIERO = "mattiadc/hiero-transformer"
ARABIC = "facebook/nllb-200-distilled-600M"
CONFIG = Path("nlp_config.json")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=None)
def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEVICE).eval()
    return tok, model


def clean(codes):
    """Drop editorial marks such as * - ? [ ] found in the corpus."""
    codes = re.sub(r"[\[\]\(\){}<>?*⸢⸣]", " ", codes)
    return " ".join(t.lstrip("-") for t in codes.split() if t.strip("-"))


def run(name, texts, src, tgt_id):
    tok, model = load(name)
    tok.src_lang = src
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True,
                max_length=256).to(DEVICE)
    with torch.no_grad():
        out = model.generate(**batch, forced_bos_token_id=tgt_id,
                             num_beams=4, max_new_tokens=128)
    return tok.batch_decode(out, skip_special_tokens=True)


def to_english(texts, src):
    tok, _ = load(HIERO)
    return run(HIERO, texts, src, tok.get_lang_id("en"))


def to_arabic(text):
    tok, _ = load(ARABIC)
    return run(ARABIC, [text], "eng_Latn", tok.convert_tokens_to_ids("arb_Arab"))[0]


def translate(codes):
    if not CONFIG.exists():
        raise SystemExit("Run first: python -m src.nlp.translate --setup")
    src = json.loads(CONFIG.read_text())["src_lang"]
    english = to_english([clean(codes)], src)[0]
    return english, to_arabic(english)


def setup(n=16):
    """Find the source-language code the model was trained with (not documented
    on its model card): try every code on a few German corpus sentences."""
    from datasets import load_dataset
    from sacrebleu.metrics import CHRF

    ds = load_dataset("phiwi/bbaw_egyptian", split="train").shuffle(seed=42)
    rows = []
    for r in ds:
        codes = clean(r["hieroglyphs"] or "")
        if 3 <= len(codes.split()) <= 15:
            rows.append((codes, r["translation"]))
        if len(rows) == n:
            break
    tok, _ = load(HIERO)
    chrf, scores = CHRF(), {}
    codes, refs = [r[0] for r in rows], [r[1] for r in rows]
    for lang in tok.lang_code_to_token:
        preds = run(HIERO, codes, lang, tok.get_lang_id("de"))
        scores[lang] = chrf.corpus_score(preds, [refs]).score
        print(lang, round(scores[lang], 1), flush=True)
    best = max(scores, key=scores.get)
    CONFIG.write_text(json.dumps({"src_lang": best, "chrf_de": scores[best]}))
    print("\nbest source code:", best, "chrF:", round(scores[best], 1))
    for c, ref, p in list(zip(codes, refs, run(HIERO, codes, best, tok.get_lang_id("de"))))[:5]:
        print(f"\n{c}\n  true : {ref}\n  model: {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="?")
    ap.add_argument("--setup", action="store_true")
    a = ap.parse_args()
    if a.setup:
        setup()
    elif a.codes:
        en, ar = translate(a.codes)
        print("EN:", en, "\nAR:", ar)
    else:
        ap.print_help()
