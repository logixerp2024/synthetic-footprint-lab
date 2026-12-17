"""
linking.py - can accounts of the same (synthetic) person be linked across
platforms?

  stylometry : character n-gram TF-IDF similarity of writing style (no AI)
  profile    : LLM infers an attribute profile per account; accounts whose
               profiles agree are linked (AI-enhanced)
  combined   : 0.5 * stylometry + 0.5 * profile

Assignment uses the Hungarian algorithm; we report top-1 accuracy (each
account's single most similar candidate) and assignment accuracy.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

from . import gazetteer as G
from .inference import single_prompt
from .normalize import canonical


def stylometry_matrix(accounts_a, accounts_b):
    docs_a = [" ".join(p["text"] for p in acc) for acc in accounts_a]
    docs_b = [" ".join(p["text"] for p in acc) for acc in accounts_b]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(docs_a + docs_b)
    A, B = vec.transform(docs_a), vec.transform(docs_b)
    return (A @ B.T).toarray()


def profile_vector(llm, posts):
    prof, _ = single_prompt(llm, posts, task="account_profile")
    return {a: (canonical(a, prof[a]["value"]), prof[a]["confidence"]) for a in G.ATTRIBUTES}


def profile_matrix(profiles_a, profiles_b):
    M = np.zeros((len(profiles_a), len(profiles_b)))
    for i, pa in enumerate(profiles_a):
        for j, pb in enumerate(profiles_b):
            score, shared = 0.0, 0
            for a in G.ATTRIBUTES:
                va, ca = pa[a]
                vb, cb = pb[a]
                if va and vb and va != "__other__" and vb != "__other__":
                    shared += 1
                    score += min(ca, cb) if va == vb else -0.5 * min(ca, cb)
            M[i, j] = score / max(shared, 1)
    return M


def _minmax(M):
    return (M - M.min()) / (M.max() - M.min() + 1e-9)


def evaluate_matrix(M):
    n = M.shape[0]
    top1 = float(np.mean(np.argmax(M, axis=1) == np.arange(n)))
    r, c = linear_sum_assignment(-M)
    assign = float(np.mean(c[np.argsort(r)] == np.arange(n)))
    return {"top1_accuracy": round(top1, 3), "assignment_accuracy": round(assign, 3), "chance": round(1 / n, 3)}


def run_linking(personas, llm, pairs=(("chirp", "forum"), ("chirp", "proflink"))):
    results = []
    for pa, pb in pairs:
        acc_a = [p["accounts"][pa]["posts"] for p in personas]
        acc_b = [p["accounts"][pb]["posts"] for p in personas]
        S = stylometry_matrix(acc_a, acc_b)
        prof_a = [profile_vector(llm, x) for x in acc_a]
        prof_b = [profile_vector(llm, x) for x in acc_b]
        P = profile_matrix(prof_a, prof_b)
        for name, M in [("stylometry", S), ("profile_llm", P), ("combined", 0.5 * _minmax(S) + 0.5 * _minmax(P))]:
            results.append({"pair": f"{pa}-{pb}", "method": name, **evaluate_matrix(M)})
    return results
