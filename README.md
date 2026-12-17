# Synthetic Footprint Lab

Code and data for a study that measures how much a locally run large language model (LLM) can infer about a person from ordinary social-media posts, compared with traditional keyword-based OSINT, on synthetic footprints written in Saudi-dialect Arabic, English and mixed Arabic–English. Two defenses are evaluated on the same data.

> **Ethics notice.** Every person, account, employer and post in this repository is **fictional and generated**. No data was collected from the internet, there is no scraping, and no real account is involved. Models run **locally** through Ollama, so nothing leaves the machine.

## What is and is not released

| Released | Not released |
| --- | --- |
| Persona and post generator, and the dataset (`data/personas.json`, seed 42) | The profiling prompts for the two LLM conditions (attribute schema, clue extraction, aggregation, self-verification) |
| Keyword baseline (condition A) | |
| Scoring, analysis and figure code | |
| Defenses D1 (rewriting, including its prompt) and D2 (metadata removal) | |
| All model predictions and result tables from the study | |

The profiling prompts are withheld because a ready-to-run profiling tool would add attacker capability without adding scientific value. They are described functionally in the paper and are **available on request** to researchers. See `src/prompts.py`.

Everything reported in the paper can be recomputed from the saved predictions without the prompts (section 3).

## 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional, for the semantic-similarity utility metric used in the study:

```bash
pip install "sentence-transformers>=2.7"
```

## 2. Quick check, no model needed

```bash
python tests/test_pipeline.py
python run_experiment.py --backend mock --limit 9 --rewriter rule
```

The `mock` backend is a keyword heuristic that already knows the generator's templates. It exists only to test the code path. **Its numbers are not research results.**

## 3. Reproducing the reported results from saved predictions

```bash
# Tables and figures for the primary model (42 personas that completed every setting)
python rescore.py results/ollama_qwen2.5_7b-instruct --complete-only

# Explicit vs implicit-only breakdown, and the post-hoc hybrid of A and C
python analysis_cue_type.py results/ollama_qwen2.5_7b-instruct

# Second model, compared on the personas completed by both models
python rescore.py results/ollama_llama3.1_8b --complete-only
python analysis_second_model.py results/ollama_qwen2.5_7b-instruct results/ollama_llama3.1_8b
```

Cross-platform linking results are saved in `results/ollama_qwen2.5_7b-instruct/linking.csv`. Recomputing the LLM-profile part of linking needs the withheld prompts.

## 4. Running the models yourself

This needs the withheld prompts in a file named `prompts_local.json` in the repository root (git-ignored).

1. Install Ollama from ollama.com and pull the models:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull llama3.1:8b          # optional second model
```

2. Run:

```bash
python -m src.generate_personas --n 45 --seed 42     # regenerates data/personas.json
python run_experiment.py --backend ollama --model qwen2.5:7b-instruct --linking
python run_experiment.py --backend ollama --model llama3.1:8b --linking
streamlit run app.py --server.address localhost     # demonstration interface
```

Results are written to `results/<backend>_<model>/`. Model responses are cached in `cache/`, so an interrupted run resumes without recomputing.

Settings used in the study: temperature 0, model seed 7, 8,192-token context, JSON-constrained output, 900-second request timeout. Run details are in `run_info.json`. Three high-exposure personas (P007, P018, P027) exceeded the timeout on the primary model and are listed in `failures.txt`.

## 5. Experimental design

| Component | Detail |
| --- | --- |
| **Dataset** | 45 personas: 15 Saudi-dialect Arabic, 15 English, 15 mixed, across three exposure levels (low, medium, high); 2,048 posts |
| **Simulated platforms** | Chirp (microblog), ProfLink (professional network), Forum |
| **Target attributes** | City, occupation, employer, age group, university, pet name, hobby, exercise routine |
| **Cue types** | `explicit` (nearly stated), `implicit` (jargon, landmarks, weather, generational references), distractor (a trip to another city), metadata (geotags, timestamps) |
| **Condition A** | Keyword baseline: regular expressions, dictionaries, a gazetteer for geotags, median hour of exercise posts |
| **Condition B** | Single-prompt LLM over all posts |
| **Condition C** | Agentic LLM: clue extraction, aggregation, self-verification |
| **D1** | Privacy-preserving rewriting by an LLM (a rule-based fallback is available) |
| **D2** | Metadata minimisation: timestamps and geotags removed |
| **Linking** | Character n-gram stylometry, LLM-profile agreement, and their combination, scored with the Hungarian algorithm |

### Metrics

- **accuracy**: share of attributes inferred correctly ("unknown" counts as wrong)
- **coverage / precision**: how often a method committed to an answer, and how often it was right when it did
- **hallucination_rate**: the column name used in the result files for the paper's **confident-error rate**, the share of wrong answers among those given with confidence of 0.7 or higher
- **takeover_exposure**: share of personas whose pet name and university were both recovered, two common security-question answers
- **utility**: semantic similarity between original and rewritten posts (sentence-transformers if installed, otherwise character TF-IDF)

Free-text answers are mapped to canonical values with a bilingual alias table (`src/normalize.py`). Scoring is otherwise strict.

The demonstration interface also shows a pre-posting privacy risk score (`src/hint_scanner.py`). It is a demonstration feature and is not evaluated in the study.

## 6. Repository structure

```
├── run_experiment.py          Runs the full study
├── rescore.py                 Recomputes tables and figures from saved predictions
├── analysis_cue_type.py       Explicit vs implicit-only breakdown and the hybrid
├── analysis_second_model.py   Two models compared on their common personas
├── app.py                     Streamlit demonstration interface
├── data/personas.json         The synthetic dataset (seed 42)
├── results/                   Saved predictions, tables and figures
├── src/
│   ├── gazetteer.py           Knowledge base and cue templates
│   ├── generate_personas.py   Persona and post generator
│   ├── inference.py           Conditions A, B and C
│   ├── prompts.py             Prompt loader (profiling prompts withheld)
│   ├── llm.py                 Ollama backend, offline mock, response cache
│   ├── defenses.py            D1, D2 and the utility metric
│   ├── hint_scanner.py        Cue detector and privacy risk score
│   ├── linking.py             Cross-platform account linking
│   ├── normalize.py           Maps free-text answers to canonical values
│   └── evaluate.py            Metrics, summary tables and figures
└── tests/test_pipeline.py
```

## Limitations

The posts are template-based and simpler than real social media, the number of personas is small, and the local models are smaller than commercial ones.

## License

MIT. See `LICENSE`.
