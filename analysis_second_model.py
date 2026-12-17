"""
analysis_second_model.py - Robustness check on the personas completed by both models.

Compares two result folders on their common personas only, so that both models are
scored on the same footprints. Prints accuracy and the confident-error rate
(wrong answers among those given with confidence >= 0.7) per condition and defense.

Usage:
    python analysis_second_model.py results/ollama_qwen2.5_7b-instruct results/ollama_llama3.1_8b
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder_a")
    ap.add_argument("folder_b")
    a = ap.parse_args()

    frames = {f: pd.read_csv(os.path.join(f, "scores.csv")) for f in (a.folder_a, a.folder_b)}
    common = set.intersection(*(set(d["persona_id"]) for d in frames.values()))
    print(f"{len(common)} personas completed by both models")
    rows = []
    for folder, d in frames.items():
        d = d[d["persona_id"].isin(common)]
        conf = d[d["committed"].astype(bool) & (d["confidence"] >= 0.7)]
        acc = d.groupby(["condition", "defense"])["correct"].mean()
        cer = 1 - conf.groupby(["condition", "defense"])["correct"].mean()
        t = pd.DataFrame({"accuracy": acc, "confident_error_rate": cer}).reset_index()
        t.insert(0, "model", os.path.basename(os.path.normpath(folder)))
        rows.append(t)
    out = pd.concat(rows, ignore_index=True).round(3)
    out.to_csv(os.path.join(a.folder_b, "comparison_common_personas.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
