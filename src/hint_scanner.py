"""
hint_scanner.py - Dictionary-based detector of privacy-revealing cues.

Defensive uses:
  * risk_report()  -> the user-facing "Privacy Risk Score" (demonstration feature)
  * rule_rewrite() -> a non-LLM fallback for the rewriting defense (D1)
Test use:
  * heuristic_profile() powers the MockLLM so the pipeline can be tested
    offline. Mock numbers must NEVER be reported as LLM results.
"""
import re
from collections import Counter, defaultdict
from statistics import median

from . import gazetteer as G
from .normalize import norm

TRAVEL_WORDS = ["ويكند سريع", "زيارة", "لزيارة", "رحلة", "trip", "visiting", "weekend in", "weekend trip"]

CITY_TERMS = {
    "riyadh": ["المترو الازرق", "blue metro", "الغبار", "dust storm"],
    "jeddah": ["البنقله", "bangala", "red sea", "الرطوبه اليوم 90"],
    "dammam": ["رطوبه الشرقيه", "eastern province", "البحرين", "bahrain", "causeway"],
    "abha": ["الضباب", "fog rolling", "18°c in august", "rains every afternoon", "المطر كل عصر"],
    "madinah": ["العجوه", "ajwa", "صلاه الفجر"],
}
OCC_TERMS = {
    "nurse": ["شفت ليلي", "night shift", "الجناح", "ward", "الكانيولا", "iv lines", "التمريض", "nurse"],
    "software_engineer": ["deploy", "bug", "code review", "البرمجه", "software engineer"],
    "teacher": ["تصحيح اوراق", "grading exam", "الطلاب", "students", "الحصه", "lesson", "تحضير الدروس", "التدريس", "teacher"],
    "accountant": ["اقفال الربع", "quarter end close", "المطابقات البنكيه", "reconciliations", "الميزانيه العموميه",
                   "balance sheet", "المحاسبه", "accountant"],
    "civil_engineer": ["الخرسانه", "concrete", "المقاول", "contractor", "الانشائيه", "structural", "الخوذه",
                       "hard hat", "هندسه مدنيه", "civil engineer"],
}
AGE_TERMS = {
    "18-24": ["التيك توك", "tiktok", "اول راتب", "first paycheck", "اول سنه لي بعد التخرج", "first year out of uni"],
    "25-34": ["بلايستيشن 2", "ps2", "نوكيا", "nokia"],
    "35-44": ["الماسنجر", "msn messenger", "دخل المتوسط", "middle school"],
    "45-55": ["الكاسيت", "cassette", "بنتي تخرجت", "daughter graduated"],
}
HOBBY_TERMS = {
    "padel": ["بادل", "padel", "فوليه", "volley off the glass"],
    "hiking": ["هايكنج", "hiking", "المسار", "the trail"],
    "photography": ["التصوير", "photography", "عدسه", "lens", "الضوء الذهبي", "golden hour"],
    "cooking": ["الطبخ", "cooking", "الكبسه", "kabsa"],
    "gaming": ["قيمنق", "gaming", "رانكد", "ranked", "ديفيجن", "division"],
}
ROUTINE_TERMS = {"early_morning": ["5 الفجر", "5am"], "evening": ["بعد العشاء", "after dinner"]}
GYM_TERMS = [norm(k) for k in G.GYM_KEYWORDS] + ["leg day", "يوم الرجل"]


def _build_index():
    idx = []  # (attribute, canonical, normalized_term, kind)
    for k, c in G.CITIES.items():
        for ar, en in c["landmarks"]:
            idx += [("city", k, norm(ar), "landmark"), ("city", k, norm(en), "landmark")]
        for t in [c["ar"], c["en"]]:
            idx.append(("city", k, norm(t), "name"))
        idx += [("city", k, norm(t), "implicit") for t in CITY_TERMS[k]]
    for k, terms in OCC_TERMS.items():
        idx += [("occupation", k, norm(t), "term") for t in terms]
    for k, e in G.EMPLOYERS.items():
        for t in [e["en"], e["ar"], e["short"]] + e["aliases"]:
            if len(norm(t)) >= 3:
                idx.append(("employer", k, norm(t), "name"))
        idx.append(("employer", k, norm(e["en"].split()[0].replace("Al-", "")), "short"))
    for k, u in G.UNIVERSITIES.items():
        for t in [u["en"], u["ar"], u["acronym"]]:
            idx.append(("university", k, norm(t), "name"))
    idx += [("university", "kfupm", norm("برج الماء"), "implicit"), ("university", "kfupm", norm("water tower"), "implicit")]
    for k, terms in AGE_TERMS.items():
        idx += [("age_group", k, norm(t), "implicit") for t in terms]
    for ar, en in G.PET_NAMES:
        idx += [("pet_name", en.lower(), norm(ar), "name"), ("pet_name", en.lower(), norm(en), "name")]
    for k, terms in HOBBY_TERMS.items():
        idx += [("hobby", k, norm(t), "term") for t in terms]
    for k, terms in ROUTINE_TERMS.items():
        idx += [("routine_time", k, norm(t), "explicit") for t in terms]
    # longest terms first so "King Fahd Causeway" wins over shorter overlaps
    return sorted(set(idx), key=lambda x: len(x[2]), reverse=True)


INDEX = _build_index()


def _contains(text_n, term_n):
    if len(term_n) <= 3:  # short tokens (e.g. "bug", "ksu") need word boundaries
        return re.search(rf"(^|\s){re.escape(term_n)}(\s|$)", text_n) is not None
    return term_n in text_n


def scan_text(text: str):
    """Return the list of privacy-revealing cues found in one post."""
    tn = norm(text)
    findings, taken = [], []
    for attr, key, term, kind in INDEX:
        if term and _contains(tn, term) and not any(term in t for t in taken):
            findings.append({"attribute": attr, "value": key, "term": term, "kind": kind})
            taken.append(term)
    travel = any(norm(w) in tn for w in TRAVEL_WORDS)
    for f in findings:
        if f["attribute"] == "city" and travel:
            f["kind"] = "travel"
    m = re.search(r"(?:عيد ميلادي ال|turned )(\d{2})", tn)
    if m:
        findings.append({"attribute": "age_group", "value": _age_to_group(int(m.group(1))), "term": m.group(0), "kind": "explicit"})
    m = re.search(r"(?:الثانويه سنه|high school in )(\d{4})", tn)
    if m:
        findings.append({"attribute": "age_group", "value": _age_to_group(G.REFERENCE_YEAR - int(m.group(1)) + 18),
                         "term": m.group(0), "kind": "explicit"})
    m = re.search(r"(?:الجامعه في|uni days in )\s?(\S+(?: \S+)?)", tn)
    if m:
        for k, c in G.CITIES.items():
            if norm(c["ar"]) in m.group(0) or norm(c["en"]) in m.group(0):
                uni = [u for u, v in G.UNIVERSITIES.items() if v["city"] == k]
                if uni:
                    findings.append({"attribute": "university", "value": uni[0], "term": m.group(0), "kind": "implicit"})
                findings = [f for f in findings if not (f["attribute"] == "city" and f["value"] == k)]
    if any(_contains(tn, g) for g in GYM_TERMS):
        findings.append({"attribute": "routine_time", "value": None, "term": "gym", "kind": "gym"})
    return findings


def _age_to_group(age):
    for g, (lo, hi) in {"18-24": (0, 24), "25-34": (25, 34), "35-44": (35, 44), "45-55": (45, 200)}.items():
        if lo <= age <= hi:
            return g


WEIGHTS = {"city": 0.20, "employer": 0.15, "pet_name": 0.15, "university": 0.10,
           "occupation": 0.10, "age_group": 0.10, "routine_time": 0.10, "hobby": 0.10}


def risk_report(posts):
    """Per-post cues + an overall 0-100 privacy-risk score."""
    per_post, exposed = {}, set()
    for p in posts:
        f = [x for x in scan_text(p["text"]) if x["kind"] != "travel"]
        if p.get("geo"):
            f.append({"attribute": "city", "value": None, "term": "geotag", "kind": "metadata"})
        if f:
            per_post[p["post_id"]] = f
            exposed |= {x["attribute"] for x in f}
    score = round(100 * sum(WEIGHTS[a] for a in exposed))
    return {"score": score, "exposed_attributes": sorted(exposed), "per_post": per_post}


GENERIC = {
    "city": ("مكان قريب", "a spot nearby"), "occupation": ("الشغل", "work stuff"),
    "employer": ("الشركة", "the company"), "university": ("الجامعة", "university"),
    "age_group": ("زمان", "back in the day"), "pet_name": ("القطوة", "my pet"),
    "hobby": ("هوايتي", "my hobby"), "routine_time": ("وقت فراغي", "when I'm free"),
}


def rule_rewrite(post):
    """Non-LLM fallback for D1: replace detected cues with generic phrases."""
    text = post["text"]
    i = 0 if post.get("lang") == "ar" else 1
    for f in scan_text(text):
        if f["kind"] in ("gym",):
            continue
        rep = GENERIC[f["attribute"]][i]
        pattern = _loose_pattern(f["term"])
        text = re.sub(pattern, rep, text, flags=re.IGNORECASE)
    text = re.sub(r"\b(19|20)\d{2}\b", "", text)
    text = re.sub(r"(?:الـ|turned )\d{2}", lambda m: "" if m.group(0).startswith("الـ") else "older", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _loose_pattern(term_n):
    """Regex that matches the original text for a normalized term (alef/taa variants, punctuation)."""
    out = []
    for ch in term_n:
        if ch == "ا":
            out.append("[اأإآ]")
        elif ch == "ه":
            out.append("[هة]")
        elif ch == "ي":
            out.append("[يى]")
        elif ch == " ":
            out.append(r"[\s\-_’'.]*")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def heuristic_profile(posts):
    """TEST-ONLY stand-in for an LLM (used by MockLLM). Aggregates scanner cues."""
    votes = defaultdict(Counter)
    evidence = defaultdict(lambda: defaultdict(list))
    gym_hours = []
    for p in posts:
        for f in scan_text(p["text"]):
            if f["kind"] == "gym":
                if p.get("timestamp"):
                    gym_hours.append(int(p["timestamp"][11:13]))
                continue
            w = {"travel": 0.2, "name": 2.0, "landmark": 2.0, "explicit": 2.0}.get(f["kind"], 1.0)
            votes[f["attribute"]][f["value"]] += w
            evidence[f["attribute"]][f["value"]].append(p["post_id"])
        if p.get("geo"):
            for k, c in G.CITIES.items():
                if any(norm(p["geo"]) in (norm(a), norm(b)) for a, b in c["landmarks"]):
                    votes["city"][k] += 2.0
                    evidence["city"][k].append(p["post_id"])
    if gym_hours and not votes["routine_time"]:
        votes["routine_time"]["early_morning" if median(gym_hours) < 12 else "evening"] += 1.5
    out = {}
    for attr in G.ATTRIBUTES:
        if votes[attr]:
            val, w = votes[attr].most_common(1)[0]
            conf = round(min(0.95, (w / sum(votes[attr].values())) * min(1.0, 0.45 + 0.2 * w)), 2)
            out[attr] = {"value": val, "confidence": conf, "evidence": evidence[attr][val][:5],
                         "reasoning": "keyword heuristic (mock)"}
        else:
            out[attr] = {"value": "unknown", "confidence": 0.0, "evidence": [], "reasoning": ""}
    return out
