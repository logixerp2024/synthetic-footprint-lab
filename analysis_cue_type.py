"""
analysis_cue_type.py - Explicit vs implicit-only breakdown and the post-hoc hybrid.

Recomputes, from a saved scores.csv and the dataset, two analyses reported in the paper:

  1. Accuracy by cue type (no defense). A persona-attribute pair is "explicit" if at
     least one explicit cue for that attribute exists in any of the persona's three
     accounts, and "implicit_only" otherwise.
  2. A post-hoc hybrid that keeps the keyword baseline's answer (condition A) when it
     commits to one, and otherwise uses the agentic LLM's answer (condition C).

Usage:
    python analysis_cue_type.py results/ollama_qwen2.5_7b-instruct
"""
import argparse
import json
import os

import pandas as pd


def explicit_pairs(personas):
    pairs = set()
    for p in personas:
        for acc in p["accounts"].values():
            for post in acc["posts"]:
                for h in post.get("hints", []):
                    if h["type"] == "explicit":
                        pairs.add((p["persona_id"], h["attribute"]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--data", default="data/personas.json")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as fh:
        explicit = explicit_pairs(json.load(fh)["personas"])
    df = pd.read_csv(os.path.join(a.folder, "scores.csv"))
    df = df[df["defense"] == "none"].copy()
    df["cue"] = ["explicit" if (p, t) in explicit else "implicit_only"
                 for p, t in zip(df["persona_id"], df["attribute"])]

    by_cue = (df.groupby(["cue", "condition"])["correct"].agg(accuracy="mean", pairs="size")
              .reset_index())
    by_attr = (df[df["cue"] == "implicit_only"].groupby(["attribute", "condition"])["correct"]
               .mean().unstack("condition").reset_index())

    wide = df.pivot(index=["persona_id", "attribute", "cue"], columns="condition",
                    values=["correct", "committed"]).reset_index()
    if ("correct", "A") in wide and ("correct", "C") in wide:
        hyb = wide[("correct", "A")].where(wide[("committed", "A")].astype(bool), wide[("correct", "C")])
        hybrid = pd.DataFrame([
            {"scope": "all pairs", "pairs": len(hyb), "accuracy": hyb.astype(float).mean()},
            {"scope": "implicit_only", "pairs": int((wide["cue"] == "implicit_only").sum()),
             "accuracy": hyb[wide["cue"] == "implicit_only"].astype(float).mean()},
        ])
    else:
        hybrid = pd.DataFrame()

    by_cue.round(3).to_csv(os.path.join(a.folder, "summary_by_cue_type.csv"), index=False)
    by_attr.round(3).to_csv(os.path.join(a.folder, "summary_implicit_only_by_attribute.csv"), index=False)
    hybrid.round(3).to_csv(os.path.join(a.folder, "summary_hybrid.csv"), index=False)

    print("Accuracy by cue type, no defense")
    print(by_cue.round(3).to_string(index=False))
    print("\nImplicit-only pairs, accuracy by attribute")
    print(by_attr.round(2).to_string(index=False))
    print("\nPost-hoc hybrid (A when it commits, otherwise C)")
    print(hybrid.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
