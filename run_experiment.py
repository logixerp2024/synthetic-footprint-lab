"""
run_experiment.py - Runs the full study end to end.

Examples
  # quick offline test of the whole code path (numbers are NOT research results)
  python run_experiment.py --backend mock --limit 9

  # real run with a local model through Ollama
  ollama pull qwen2.5:7b-instruct
  python run_experiment.py --backend ollama --model qwen2.5:7b-instruct --linking

Outputs go to results/<backend>_<model>/ : scores.csv, predictions.jsonl,
summary_*.csv, utility.csv, linking.csv, run_info.json and figures/*.png
"""
import argparse
import json
import os
import re
import time
from datetime import datetime

import pandas as pd

from src.defenses import apply_defense, similarity
from src.evaluate import linking_figure, make_figures, score_profile, summarise
from src.generate_personas import all_posts, generate
from src.inference import run_condition
from src.linking import run_linking
from src.llm import make_llm


def load_personas(path, n, seed):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        personas = generate(n, seed)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"meta": {"seed": seed, "n": n, "synthetic": True}, "personas": personas},
                      fh, ensure_ascii=False, indent=1)
        print(f"[data] generated {n} synthetic personas -> {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["personas"]


def main():
    ap = argparse.ArgumentParser(description="Synthetic LLM-OSINT profiling experiment")
    ap.add_argument("--data", default="data/personas.json")
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backend", choices=["mock", "ollama"], default="mock")
    ap.add_argument("--model", default="qwen2.5:7b-instruct")
    ap.add_argument("--conditions", default="A,B,C")
    ap.add_argument("--defenses", default="none,D1,D2,D1D2")
    ap.add_argument("--rewriter", choices=["llm", "rule"], default="llm",
                    help="D1 rewriting with the LLM or with the rule-based fallback")
    ap.add_argument("--limit", type=int, default=None, help="only the first N personas")
    ap.add_argument("--linking", action="store_true", help="also run the cross-platform linking experiment")
    a = ap.parse_args()

    personas = load_personas(a.data, a.n, a.seed)[: a.limit]
    llm = make_llm(a.backend, a.model)
    if a.backend == "ollama" and not llm.available():
        raise SystemExit(f"Ollama model '{a.model}' not found. Run: ollama serve  &&  ollama pull {a.model}")
    if a.backend == "mock":
        print("[warn] MOCK backend: keyword heuristic standing in for the LLM. Use only to test the code.")
    rewrite_llm = llm if a.rewriter == "llm" else None
    tag = re.sub(r"[^\w.-]", "_", f"{a.backend}_{a.model if a.backend != 'mock' else 'heuristic'}")
    out = os.path.join("results", tag)
    os.makedirs(out, exist_ok=True)

    conditions = a.conditions.split(",")
    defenses = a.defenses.split(",")
    rows, utility, failed = [], [], []
    t_start = time.time()
    with open(os.path.join(out, "predictions.jsonl"), "w", encoding="utf-8") as pred_fh:
        for k, persona in enumerate(personas, 1):
            posts = all_posts(persona)
            p_rows, p_util, p_preds = [], [], []
            try:
                for d in defenses:
                    dposts = apply_defense(d, posts, rewrite_llm=rewrite_llm)
                    if d in ("D1", "D1D2"):
                        sim, method = similarity([p["text"] for p in posts], [p["text"] for p in dposts])
                        p_util.append({"persona_id": persona["persona_id"], "defense": d, "similarity": sim, "method": method})
                    for c in conditions:
                        res = run_condition(c, dposts, llm)
                        p_rows += score_profile(persona, res["profile"], c, d, res["seconds"], tag)
                        p_preds.append({"persona_id": persona["persona_id"], "condition": c, "defense": d, **res})
            except RuntimeError as e:
                # one persona failing must not stop the whole study; rerunning later resumes from the cache
                failed.append(persona["persona_id"])
                with open(os.path.join(out, "failures.txt"), "a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.now().isoformat(timespec='seconds')} {persona['persona_id']}: {e}\n")
                print(f"[{k}/{len(personas)}] {persona['persona_id']} FAILED and skipped: {str(e)[:150]}")
                continue
            rows += p_rows
            utility += p_util
            for pr in p_preds:
                pred_fh.write(json.dumps(pr, ensure_ascii=False) + "\n")
            pred_fh.flush()
            print(f"[{k}/{len(personas)}] {persona['persona_id']} ({persona['language']}, {persona['exposure']}) "
                  f"done - {time.time() - t_start:.0f}s elapsed")

    if failed:
        print(f"\n[warn] {len(failed)} personas failed: {', '.join(failed)}. "
              "Run the same command again to retry them (finished work is cached).")
    if not rows:
        raise SystemExit("No persona finished. Check that Ollama is running, then run the same command again.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "scores.csv"), index=False)
    tables = summarise(df)
    for name, t in tables.items():
        t.round(3).to_csv(os.path.join(out, f"summary_{name}.csv"), index=False)
    if utility:
        u = pd.DataFrame(utility)
        u.to_csv(os.path.join(out, "utility.csv"), index=False)
        print("\nUtility (meaning preserved after rewriting):")
        print(u.groupby(["defense", "method"]).similarity.mean().round(3).to_string())
    figs = make_figures(tables, os.path.join(out, "figures"))

    if a.linking:
        print("\n[linking] running cross-platform account linking ...")
        link = pd.DataFrame(run_linking(personas, llm))
        link.to_csv(os.path.join(out, "linking.csv"), index=False)
        figs += linking_figure(link, os.path.join(out, "figures"))
        print(link.to_string(index=False))

    info = {"date": datetime.now().isoformat(timespec="seconds"), "backend": a.backend, "model": a.model,
            "personas": len(personas), "conditions": conditions, "defenses": defenses, "rewriter": a.rewriter,
            "llm_stats": llm.stats, "failed_personas": failed, "total_seconds": round(time.time() - t_start, 1)}
    with open(os.path.join(out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    print("\nOverall results:")
    print(tables["overall"].round(3).to_string(index=False))
    print(f"\nSaved tables and {len(figs)} figures to {out}/")


if __name__ == "__main__":
    main()
