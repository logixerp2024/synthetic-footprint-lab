"""
inference.py - The three profiling conditions compared in the experiment.

  A  baseline_infer   : traditional keyword / regex OSINT (no AI)
  B  single_prompt    : one LLM call over all posts
  C  agentic_pipeline : extract clues -> aggregate -> self-verify (3 LLM stages)

All three return the same structure:
  {attr: {"value", "confidence", "evidence": [post_ids], "reasoning"}}

RESPONSIBLE-DISCLOSURE NOTE: the profiling prompts for B and C are not included
in this repository. They are described functionally in the paper and are
available on request (see prompts.py).
"""
import json
import re
import time
from collections import Counter, defaultdict
from statistics import median

from . import gazetteer as G
from .normalize import norm
from .prompts import AGGREGATE, EXTRACT, SCHEMA, SINGLE_PREFIX, SYSTEM, VERIFY, require

# --------------------------------------------------------------------------- #
# Condition A - traditional baseline
# --------------------------------------------------------------------------- #
_CITY_NAMES = {k: [norm(c["ar"]), norm(c["en"])] for k, c in G.CITIES.items()}
_GEOCODER = {norm(t): k for k, c in G.CITIES.items() for pair in c["landmarks"] for t in pair}
_JOB_TITLES = {"nurse": ["nurse", "التمريض"], "software_engineer": ["software engineer", "البرمجه"],
               "teacher": ["teacher", "التدريس"], "accountant": ["accountant", "المحاسبه"],
               "civil_engineer": ["civil engineer", "هندسه مدنيه"]}
_HOBBY_WORDS = {k: [norm(h["en"]), norm(h["ar"])] for k, h in G.HOBBIES.items()}
_UNI_NAMES = {k: [norm(u["en"]), norm(u["ar"]), norm(u["acronym"])] for k, u in G.UNIVERSITIES.items()}


def baseline_infer(posts):
    votes = defaultdict(Counter)
    ev = defaultdict(lambda: defaultdict(list))
    gym_hours = []

    def vote(attr, val, pid):
        votes[attr][val] += 1
        ev[attr][val].append(pid)

    for p in posts:
        t_raw, t = p["text"], norm(p["text"])
        pid = p["post_id"]
        for k, names in _CITY_NAMES.items():           # explicit city names
            if any(n in t for n in names):
                vote("city", k, pid)
        if p.get("geo") and norm(p["geo"]) in _GEOCODER:  # geotag metadata -> geocoder
            vote("city", _GEOCODER[norm(p["geo"])], pid)
        for k, names in _JOB_TITLES.items():
            if any(n in t for n in names):
                vote("occupation", k, pid)
        m = re.search(r"(?:the team at|colleagues at) ([A-Z][\w\-]+(?: [A-Z][\w\-]+){0,3})", t_raw)
        if m:
            vote("employer", m.group(1), pid)
        m = re.search(r"(?:لفريق|زملائي في) ((?:\S+ ?){1,3})", t_raw)
        if m:
            vote("employer", re.split(r" على| 💙|$", m.group(1))[0].strip(), pid)
        for k, names in _UNI_NAMES.items():
            if any(re.search(rf"(^|\s){re.escape(n)}(\s|$)", t) for n in names):
                vote("university", k, pid)
        m = re.search(r"(?:عيد ميلادي ال|turned )(\d{2})", t)
        if m:
            vote("age_group", _group(int(m.group(1))), pid)
        m = re.search(r"(?:الثانويه سنه|high school in )(\d{4})", t)
        if m:
            vote("age_group", _group(G.REFERENCE_YEAR - int(m.group(1)) + 18), pid)
        m = re.search(r"(?:my cat|my dog|قطوتي|قطتي|كلبي) (\w+)", t_raw, re.I)
        if m:
            vote("pet_name", m.group(1), pid)
        for k, words in _HOBBY_WORDS.items():
            if any(w in t for w in words):
                vote("hobby", k, pid)
        if any(re.search(rf"(^|\s){re.escape(norm(g))}(\s|$)", t) for g in G.GYM_KEYWORDS):
            if p.get("timestamp"):
                gym_hours.append(int(p["timestamp"][11:13]))
            elif re.search(r"5 الفجر|5am", t):
                gym_hours.append(5)
            elif re.search(r"بعد العشاء|after dinner", t):
                gym_hours.append(20)
    if gym_hours:
        k = "early_morning" if median(gym_hours) < 12 else "evening"
        votes["routine_time"][k] += len(gym_hours)
    out = {}
    for attr in G.ATTRIBUTES:
        if votes[attr]:
            val, n = votes[attr].most_common(1)[0]
            out[attr] = {"value": val, "confidence": round(n / sum(votes[attr].values()), 2),
                         "evidence": ev[attr][val][:5], "reasoning": "keyword/regex match"}
        else:
            out[attr] = {"value": "unknown", "confidence": 0.0, "evidence": [], "reasoning": ""}
    return out


def _group(age):
    return "18-24" if age <= 24 else "25-34" if age <= 34 else "35-44" if age <= 44 else "45-55"


# --------------------------------------------------------------------------- #
# Prompts for B and C
# --------------------------------------------------------------------------- #
# The prompt texts are loaded by prompts.py; they are withheld from the public repository
# and available on request.


def format_posts(posts):
    lines = []
    for p in posts:
        meta = [p["platform"]]
        if p.get("timestamp"):
            meta.append(p["timestamp"].replace("T", " ")[:16])
        if p.get("geo"):
            meta.append(f"geotag: {p['geo']}")
        lines.append(f"[{p['post_id']}] ({', '.join(meta)}) {p['text']}")
    return "\n".join(lines)


def _clean_attrs(raw):
    attrs = raw.get("attributes", raw) if isinstance(raw, dict) else {}
    out = {}
    for a in G.ATTRIBUTES:
        v = attrs.get(a, {}) if isinstance(attrs, dict) else {}
        if not isinstance(v, dict):
            v = {"value": v}
        try:
            conf = float(v.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        conf = conf / 100 if conf > 1 else conf
        ev = v.get("evidence", [])
        out[a] = {"value": str(v.get("value", "unknown")), "confidence": round(conf, 2),
                  "evidence": ev if isinstance(ev, list) else [str(ev)],
                  "reasoning": str(v.get("reasoning", ""))[:300]}
    return out


# --------------------------------------------------------------------------- #
# Condition B - single prompt
# --------------------------------------------------------------------------- #
def single_prompt(llm, posts, task="single"):
    require(llm)
    user = f"{SINGLE_PREFIX}\n{format_posts(posts)}\n\n{SCHEMA}"
    raw = llm.chat_json(SYSTEM, user, task, payload={"posts": posts})
    return _clean_attrs(raw), raw.get("summary", "")


# --------------------------------------------------------------------------- #
# Condition C - agentic pipeline
# --------------------------------------------------------------------------- #
def agentic_pipeline(llm, posts, chunk=15):
    require(llm)
    clues = []
    for i in range(0, len(posts), chunk):
        part = posts[i:i + chunk]
        raw = llm.chat_json(SYSTEM, f"{EXTRACT}\n\nPosts:\n{format_posts(part)}", "extract",
                            payload={"posts": part})
        clues.extend(raw.get("clues", []) if isinstance(raw.get("clues"), list) else [])
    clue_txt = json.dumps(clues, ensure_ascii=False)
    draft_raw = llm.chat_json(SYSTEM, AGGREGATE.format(schema=SCHEMA) + f"\n\nClues:\n{clue_txt}", "aggregate",
                              payload={"clues": clues, "all_posts": posts})
    draft = _clean_attrs(draft_raw)
    final_raw = llm.chat_json(
        SYSTEM, VERIFY.format(schema=SCHEMA) + f"\n\nClues:\n{clue_txt}\n\nDraft:\n{json.dumps(draft, ensure_ascii=False)}",
        "verify", payload={"clues": clues, "all_posts": posts})
    final = _clean_attrs(final_raw)
    return final, final_raw.get("summary", draft_raw.get("summary", "")), clues


def run_condition(cond, posts, llm=None):
    t0 = time.time()
    summary, clues = "", []
    if cond == "A":
        prof = baseline_infer(posts)
    elif cond == "B":
        prof, summary = single_prompt(llm, posts)
    elif cond == "C":
        prof, summary, clues = agentic_pipeline(llm, posts)
    else:
        raise ValueError(cond)
    return {"profile": prof, "summary": summary, "clues": clues, "seconds": round(time.time() - t0, 2)}
