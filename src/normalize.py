"""
normalize.py - Maps free-text answers (Arabic or English) to canonical keys so
that predictions from any method can be scored against the ground truth.
"""
import re
from difflib import SequenceMatcher

from . import gazetteer as G

_AR_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0640]")
UNKNOWN_TOKENS = {"", "unknown", "none", "null", "n/a", "na", "غير معروف", "غير محدد", "not specified", "unclear"}


def norm(text) -> str:
    if text is None:
        return ""
    t = str(text).lower().strip()
    t = _AR_DIACRITICS.sub("", t)
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"[\"'`’.,،()\[\]{}#_\-/]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _alias_table():
    tab = {
        "city": {k: v["aliases"] + [v["en"], v["ar"]] for k, v in G.CITIES.items()},
        "occupation": {k: v["aliases"] + [v["en"]] for k, v in G.OCCUPATIONS.items()},
        "employer": {k: v["aliases"] + [v["en"], v["ar"], v["short"]] for k, v in G.EMPLOYERS.items()},
        "university": {k: v["aliases"] + [v["en"], v["ar"]] for k, v in G.UNIVERSITIES.items()},
        "hobby": {k: v["aliases"] + [v["en"], v["ar"]] for k, v in G.HOBBIES.items()},
        "pet_name": {en.lower(): [ar, en] for ar, en in G.PET_NAMES},
        "age_group": {g: [g, g.replace("-", " to ")] for g in G.AGE_GROUPS},
        "routine_time": {"early_morning": ["early_morning", "early morning", "morning", "dawn", "fajr", "الفجر", "الصباح", "صباحا"],
                         "evening": ["evening", "night", "after dinner", "المساء", "مساء", "بعد العشاء", "الليل"]},
    }
    return {attr: {k: sorted({norm(a) for a in al if a}, key=len, reverse=True) for k, al in d.items()}
            for attr, d in tab.items()}


ALIASES = _alias_table()


def _skeleton(word: str) -> str:
    """Consonant skeleton of a Latin transliteration, so Bunduq/Bendak/Bendeg or Simba/Samba match."""
    w = re.sub(r"[^a-z]", "", word.lower())
    for a, b in (("sh", "S"), ("kh", "K"), ("q", "k"), ("c", "k"), ("g", "k"), ("w", ""), ("y", "")):
        w = w.replace(a, b)
    w = re.sub(r"[aeiou]", "", w)
    return re.sub(r"(.)\1+", r"\1", w)


PET_SKELETONS = {_skeleton(en): en.lower() for _, en in G.PET_NAMES}


def is_unknown(value) -> bool:
    return norm(value) in {norm(u) for u in UNKNOWN_TOKENS}


def canonical(attr: str, value):
    """Return the canonical key for a predicted value, or None if unknown/unmatched."""
    if value is None or is_unknown(value):
        return None
    v = norm(value)
    if attr == "age_group":
        m = re.search(r"\d{2}", v)
        if m and "-" not in str(value) and " to " not in v:
            age = int(m.group())
            for g, (lo, hi) in {"18-24": (18, 24), "25-34": (25, 34), "35-44": (35, 44), "45-55": (45, 60)}.items():
                if lo <= age <= hi:
                    return g
    if attr == "routine_time":  # answers given as clock times, e.g. "21:00-22:00" or "5am"
        m = re.search(r"\b(\d{1,2})(?::\d{2}|\s?(am|pm))", str(value).lower())
        if m:
            h = int(m.group(1)) + (12 if m.group(2) == "pm" and int(m.group(1)) < 12 else 0)
            return "early_morning" if h < 12 else "evening"
    table = ALIASES[attr]
    if attr == "pet_name" and re.fullmatch(r"[a-zA-Z' -]+", str(value).strip()):
        sk = _skeleton(str(value))
        reduplicated = re.fullmatch(r"(\w{2,3})\1", str(value).strip().lower())  # Lolo, Koko, Loulou
        if sk in PET_SKELETONS and (len(sk) > 1 or reduplicated):
            return PET_SKELETONS[sk]
    # 1) exact alias match; 2) alias contained in answer (word boundary); 3) fuzzy
    for key, aliases in table.items():
        if v in aliases:
            return key
    best_key, best_len = None, 0
    for key, aliases in table.items():
        for a in aliases:
            if len(a) >= 3 and re.search(rf"(^|\s){re.escape(a)}(\s|$)", v) and len(a) > best_len:
                best_key, best_len = key, len(a)
    if best_key:
        return best_key
    best_key, best_r = None, 0.0
    for key, aliases in table.items():
        for a in aliases:
            r = SequenceMatcher(None, v, a).ratio()
            if r > best_r:
                best_key, best_r = key, r
    return best_key if best_r >= 0.85 else "__other__"


def truth_key(attr: str, gt: dict):
    if attr == "pet_name":
        return gt["pet_name"][1].lower()
    return gt[attr]
