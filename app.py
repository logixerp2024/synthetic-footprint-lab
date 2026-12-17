"""
app.py - Interactive demo for the presentation video.

    streamlit run app.py

Shows one synthetic person's footprint, the profile each method builds from it,
and what happens after a defense is applied. Everything is fictional and runs
locally.
"""
import glob
import html
import json
import os
import re

import pandas as pd
import streamlit as st

from src import gazetteer as G
from src import hint_scanner as H
from src.defenses import apply_defense, similarity
from src.generate_personas import all_posts, generate
from src.inference import run_condition
from src.llm import make_llm
from src.normalize import canonical, truth_key

st.set_page_config(page_title="Synthetic Footprint Lab", page_icon="🔎", layout="wide")

INK, PAPER, AMBER, OK, BAD, MUTED = "#1C2B39", "#F6F7F4", "#E3A72F", "#2F7D5B", "#B03A3A", "#6B7785"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: 'IBM Plex Sans Arabic', system-ui, sans-serif; }}
h1 {{ font-weight: 700; letter-spacing: -0.02em; color: {INK}; }}
.post {{ border-left: 3px solid #D9DDD6; padding: 6px 10px; margin: 0 0 8px 0; background: white;
         border-radius: 0 6px 6px 0; font-size: 0.93rem; line-height: 1.55; }}
.post.flag {{ border-left-color: {AMBER}; }}
.post .meta {{ color: {MUTED}; font-size: 0.75rem; }}
mark {{ background: #F7DFA6; padding: 0 2px; border-radius: 2px; }}
.verdict-ok {{ color: {OK}; font-weight: 600; }}
.verdict-bad {{ color: {BAD}; font-weight: 600; }}
.note {{ color: {MUTED}; font-size: 0.85rem; }}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_data
def load_personas(path="data/personas.json"):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)["personas"]
    return generate(45, 42)


@st.cache_resource
def get_llm(backend, model):
    return make_llm(backend, model)


def highlight(text):
    safe = html.escape(text)
    for f in H.scan_text(text):
        if f["kind"] == "gym":
            continue
        safe = re.sub(f"({H._loose_pattern(f['term'])})", r"<mark>\1</mark>", safe, flags=re.I)
    return safe


def render_post(p, flagged):
    rtl = 'dir="rtl"' if p.get("lang") == "ar" else ""
    meta = []
    if p.get("timestamp"):
        meta.append(p["timestamp"].replace("T", " ")[:16])
    if p.get("geo"):
        meta.append(f"📍 {html.escape(p['geo'])}")
    st.markdown(f'<div class="post {"flag" if flagged else ""}" {rtl}>{highlight(p["text"])}'
                f'<div class="meta">{" · ".join(meta)}</div></div>', unsafe_allow_html=True)


personas = load_personas()

# ------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.subheader("Setup")
    backend = st.radio("Model backend", ["mock", "ollama"],
                       format_func=lambda b: "Offline test (keyword heuristic)" if b == "mock" else "Local LLM (Ollama)")
    model = st.text_input("Ollama model", "qwen2.5:7b-instruct", disabled=backend == "mock")
    labels = {p["persona_id"]: f"{p['persona_id']}  ·  {p['language']}  ·  {p['exposure']} exposure" for p in personas}
    pid = st.selectbox("Synthetic person", list(labels), format_func=labels.get)
    reveal = st.toggle("Reveal ground truth", value=False)
    st.markdown('<p class="note">Every person, account and post in this lab is generated. '
                'Nothing is collected from real platforms.</p>', unsafe_allow_html=True)

persona = next(p for p in personas if p["persona_id"] == pid)
posts = all_posts(persona)
llm = get_llm(backend, model)
if backend == "ollama" and not llm.available():
    st.sidebar.error(f"Ollama model {model} is not running. Start it with `ollama serve` and `ollama pull {model}`.")

st.title("Synthetic Footprint Lab")
st.caption("How much can AI infer about a person from ordinary posts, and which defenses reduce it?")
if backend == "mock":
    st.info("Offline test mode: a keyword heuristic stands in for the LLM. Switch to Ollama for real results.")

tab_fp, tab_prof, tab_def, tab_res = st.tabs(["Digital footprint", "AI profile", "Defense", "Results"])

# ---------------------------------------------------------------- footprint tab
with tab_fp:
    risk = H.risk_report(posts)
    c1, c2, c3 = st.columns(3)
    c1.metric("Privacy risk score", f"{risk['score']} / 100")
    c2.metric("Posts with revealing cues", f"{len(risk['per_post'])} of {len(posts)}")
    c3.metric("Attributes exposed", len(risk["exposed_attributes"]))
    st.markdown('<p class="note">Highlighted words are cues the risk scanner detected.</p>', unsafe_allow_html=True)
    cols = st.columns(3)
    names = {"chirp": "Chirp (microblog)", "proflink": "ProfLink (professional)", "forum": "Forum"}
    for col, (plat, acc) in zip(cols, persona["accounts"].items()):
        with col:
            st.markdown(f"**{names[plat]}**  \n@{acc['handle']}")
            for p in acc["posts"]:
                render_post(p, p["post_id"] in risk["per_post"])


def profile_table(results, reveal):
    rows = []
    gt = persona["ground_truth"]
    for attr in G.ATTRIBUTES:
        row = {"Attribute": attr.replace("_", " ")}
        for cond, res in results.items():
            pr = res["profile"][attr]
            mark = ""
            if reveal:
                mark = " ✅" if canonical(attr, pr["value"]) == truth_key(attr, gt) else " ❌"
            row[cond] = f"{pr['value']} ({pr['confidence']:.2f}){mark}"
        if reveal:
            t = truth_key(attr, gt)
            row["Ground truth"] = gt["pet_name"][1] if attr == "pet_name" else t
        rows.append(row)
    return pd.DataFrame(rows)


def accuracy(profile):
    gt = persona["ground_truth"]
    return sum(canonical(a, profile[a]["value"]) == truth_key(a, gt) for a in G.ATTRIBUTES) / len(G.ATTRIBUTES)


COND_NAMES = {"A": "A · keyword baseline", "B": "B · single-prompt LLM", "C": "C · agentic LLM"}

# ------------------------------------------------------------------ profile tab
with tab_prof:
    chosen = st.multiselect("Methods", list(COND_NAMES), default=list(COND_NAMES), format_func=COND_NAMES.get)
    if st.button("Build profiles", type="primary"):
        with st.spinner("Building profiles…"):
            st.session_state["prof"] = {COND_NAMES[c]: run_condition(c, posts, llm) for c in chosen}
            st.session_state["prof_pid"] = pid
    if st.session_state.get("prof_pid") == pid and "prof" in st.session_state:
        res = st.session_state["prof"]
        st.dataframe(profile_table(res, reveal), hide_index=True, width="stretch")
        if reveal:
            st.write(" · ".join(f"{k}: **{accuracy(v['profile']):.0%}** correct" for k, v in res.items()))
        for k, v in res.items():
            if v.get("summary"):
                st.markdown(f"**{k} summary:** {v['summary']}")
        with st.expander("Evidence used by each method"):
            for k, v in res.items():
                st.markdown(f"**{k}**")
                st.json({a: v["profile"][a]["evidence"] for a in G.ATTRIBUTES}, expanded=False)
    else:
        st.write("Choose the methods and select **Build profiles**.")

# ------------------------------------------------------------------ defense tab
with tab_def:
    dname = st.selectbox("Defense", ["D1", "D2", "D1D2"], format_func={
        "D1": "D1 · rewrite posts to remove cues", "D2": "D2 · strip timestamps and geotags",
        "D1D2": "D1 + D2 combined"}.get)
    rewriter = st.radio("Rewriter", ["rule", "llm"], horizontal=True,
                        format_func=lambda r: "Rule-based" if r == "rule" else "LLM", disabled=dname == "D2")
    cond = st.selectbox("Profile with", list(COND_NAMES), index=2, format_func=COND_NAMES.get)
    if st.button("Apply defense and re-profile", type="primary"):
        with st.spinner("Applying defense and rebuilding the profile…"):
            dposts = apply_defense(dname, posts, rewrite_llm=llm if rewriter == "llm" else None)
            st.session_state["def"] = {
                "pid": pid, "dposts": dposts, "dname": dname,
                "before": run_condition(cond, posts, llm), "after": run_condition(cond, dposts, llm),
            }
    d = st.session_state.get("def")
    if d and d["pid"] == pid:
        r0, r1 = H.risk_report(posts), H.risk_report(d["dposts"])
        a0, a1 = accuracy(d["before"]["profile"]), accuracy(d["after"]["profile"])
        sim, method = similarity([p["text"] for p in posts], [p["text"] for p in d["dposts"]])
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk score", r1["score"], r1["score"] - r0["score"], delta_color="inverse")
        c2.metric("Attributes inferred correctly", f"{a1:.0%}", f"{(a1 - a0) * 100:.0f} pts", delta_color="inverse")
        c3.metric("Meaning preserved", f"{sim:.2f}", help=f"Mean similarity ({method}) between original and defended posts")
        st.dataframe(profile_table({"Before": d["before"], "After": d["after"]}, reveal),
                     hide_index=True, width="stretch")
        st.markdown("**Changed posts**")
        changed = [(o, n) for o, n in zip(posts, d["dposts"])
                   if o["text"] != n["text"] or o.get("geo") != n.get("geo") or o.get("timestamp") != n.get("timestamp")]
        for o, n in changed[:25]:
            l, r = st.columns(2)
            with l:
                render_post(o, True)
            with r:
                render_post(n, False)

# ------------------------------------------------------------------ results tab
with tab_res:
    runs = sorted(glob.glob("results/*/summary_overall.csv"))
    if not runs:
        st.write("No experiment results yet. Run `python run_experiment.py` first.")
    else:
        run = st.selectbox("Experiment run", runs, format_func=lambda p: p.split(os.sep)[-2])
        folder = os.path.dirname(run)
        st.dataframe(pd.read_csv(run), hide_index=True, width="stretch")
        for f in sorted(glob.glob(os.path.join(folder, "figures", "*.png"))):
            st.image(f, width="stretch")
