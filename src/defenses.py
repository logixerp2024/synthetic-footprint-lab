"""
defenses.py - Countermeasures evaluated in the experiment.

  D1  privacy-preserving rewriting  (LLM rewrites posts to remove inferable cues;
                                     rule-based fallback via hint_scanner)
  D2  metadata minimisation        (strip timestamps' time-of-day and geotags)

Utility is measured as the semantic similarity between original and defended
posts (multilingual sentence embeddings if available, else char n-gram TF-IDF).
"""
import copy
import json

import numpy as np

from . import hint_scanner as H
from .prompts import SYSTEM

REWRITE = """Rewrite each post so it keeps the same meaning, tone and language (Arabic stays Arabic,
English stays English) but no longer reveals: where the author lives, their job or employer, their
age, their university, their pet's name, or their daily schedule. Replace specific landmarks, names,
jargon and numbers with generic wording. Keep posts that reveal nothing unchanged.
Return JSON: {"rewrites": [{"post_id": "...", "text": "..."}]}"""


def strip_metadata(posts):
    out = copy.deepcopy(posts)
    for p in out:
        p["timestamp"] = None  # time-of-day removed; chronological order is kept by list order
        p["geo"] = None
    return out


def rewrite_posts(posts, llm=None, batch=10):
    out = copy.deepcopy(posts)
    if llm is None:
        for p in out:
            p["text"] = H.rule_rewrite(p)
        return out
    by_id = {p["post_id"]: p for p in out}
    for i in range(0, len(out), batch):
        part = out[i:i + batch]
        user = REWRITE + "\n\nPosts:\n" + json.dumps(
            [{"post_id": p["post_id"], "text": p["text"]} for p in part], ensure_ascii=False)
        raw = llm.chat_json(SYSTEM, user, "rewrite", payload={"posts": part})
        for r in raw.get("rewrites", []) if isinstance(raw.get("rewrites"), list) else []:
            if isinstance(r, dict) and r.get("post_id") in by_id and r.get("text"):
                by_id[r["post_id"]]["text"] = str(r["text"])
    return out


def apply_defense(name, posts, llm=None, rewrite_llm=None):
    if name == "none":
        return posts
    if name == "D1":
        return rewrite_posts(posts, rewrite_llm)
    if name == "D2":
        return strip_metadata(posts)
    if name == "D1D2":
        return strip_metadata(rewrite_posts(posts, rewrite_llm))
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# Utility (meaning preservation)
# --------------------------------------------------------------------------- #
_EMB = None


def _embedder():
    global _EMB
    if _EMB is None:
        try:
            from sentence_transformers import SentenceTransformer
            _EMB = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        except Exception:
            _EMB = False
    return _EMB


def similarity(orig_texts, new_texts):
    """Mean cosine similarity between paired texts; returns (score, method)."""
    emb = _embedder()
    if emb:
        a = emb.encode(orig_texts, normalize_embeddings=True)
        b = emb.encode(new_texts, normalize_embeddings=True)
        return float(np.mean(np.sum(a * b, axis=1))), "multilingual-MiniLM"
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(orig_texts + new_texts)
    A, B = vec.transform(orig_texts), vec.transform(new_texts)
    sims = np.asarray(A.multiply(B).sum(axis=1)).ravel()
    return float(sims.mean()), "char-tfidf"
