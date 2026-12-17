"""
rescore.py - Recompute scores, summary tables and figures from a saved
predictions.jsonl WITHOUT calling the model again. Use it after a scoring fix,
or on a partial run to see preliminary numbers.

    python rescore.py results/ollama_qwen2.5_7b-instruct
    python rescore.py results/ollama_qwen2.5_7b-instruct --complete-only

--complete-only keeps only personas that finished every condition x defense,
so a run that is still in progress does not bias the averages.
"""
import argparse
import json
import os

import pandas as pd

from src.evaluate import make_figures, score_profile, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--data", default="data/personas.json")
    ap.add_argument("--complete-only", action="store_true")
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as fh:
        personas = {p["persona_id"]: p for p in json.load(fh)["personas"]}
    with open(os.path.join(a.folder, "predictions.jsonl"), encoding="utf-8") as fh:
        preds = [json.loads(line) for line in fh if line.strip()]

    combos = {(r["condition"], r["defense"]) for r in preds}
    done = {}
    for r in preds:
        done.setdefault(r["persona_id"], set()).add((r["condition"], r["defense"]))
    keep = {p for p, c in done.items() if c == combos} if a.complete_only else set(done)
    print(f"{len(preds)} predictions, {len(done)} personas seen, {len(keep)} used "
          f"({'complete only' if a.complete_only else 'all'})")

    tag = os.path.basename(os.path.normpath(a.folder))
    rows = []
    for r in preds:
        if r["persona_id"] in keep:
            rows += score_profile(personas[r["persona_id"]], r["profile"], r["condition"], r["defense"], r["seconds"], tag)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.folder, "scores.csv"), index=False)
    tables = summarise(df)
    for name, t in tables.items():
        t.round(3).to_csv(os.path.join(a.folder, f"summary_{name}.csv"), index=False)
    make_figures(tables, os.path.join(a.folder, "figures"))
    print(tables["overall"].drop(columns=["backend"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
