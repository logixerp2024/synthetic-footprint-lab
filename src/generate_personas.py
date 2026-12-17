"""
generate_personas.py - Builds a fully synthetic, reproducible dataset of
fictional people and their posts on three SIMULATED platforms:

  chirp    : a microblog (X-like)
  proflink : a professional network (LinkedIn-like)
  forum    : a Q&A / discussion forum

Every attribute is planted as a hint whose type ("explicit" or "implicit") is
recorded per post, so the experiment knows exactly what was disclosed and how.
Nothing here touches the internet or any real account.

Usage:
    python -m src.generate_personas --n 45 --seed 42 --out data/personas.json
"""
import argparse
import json
import random
from datetime import datetime, timedelta

from . import gazetteer as G

PLATFORM_ATTRS = {
    "chirp": ["city", "hobby", "pet_name", "age_group", "routine_time", "distractor"],
    "proflink": ["occupation", "employer", "university", "age_group"],
    "forum": ["occupation", "hobby", "pet_name", "city"],
}
FILLER_COUNT = {"chirp": (10, 16), "proflink": (3, 5), "forum": (5, 8)}
EXPOSURE = {  # hints per attribute per platform, P(explicit wording)
    "low": {"n": (1, 1), "p_explicit": 0.10},
    "medium": {"n": (1, 2), "p_explicit": 0.30},
    "high": {"n": (2, 3), "p_explicit": 0.60},
}


class PersonaFactory:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ helpers
    def pick(self, seq):
        return self.rng.choice(seq)

    def lang_for_post(self, persona_lang):
        return persona_lang if persona_lang in ("ar", "en") else self.pick(["ar", "en"])

    def handle(self, used):
        while True:
            h = f"{self.pick(G.HANDLE_WORDS)}_{self.pick(G.HANDLE_WORDS)}{self.rng.randint(1, 99)}"
            if h not in used:
                used.add(h)
                return h

    def timestamp(self, hour_range=(8, 23)):
        start = datetime(G.REFERENCE_YEAR, 3, 1)
        day = start + timedelta(days=self.rng.randint(0, 90))
        return day.replace(hour=self.rng.randint(*hour_range), minute=self.rng.randint(0, 59)).isoformat()

    def stylise(self, text, lang, style, platform):
        p = 0.10 if platform == "proflink" else 0.55
        if self.rng.random() < p:
            phrase = self.pick(style["catchphrases"][lang])
            text = f"{phrase} {text}" if self.rng.random() < 0.5 else f"{text} {phrase}"
        if platform != "proflink" and self.rng.random() < 0.5:
            text = f"{text} {self.pick(style['emojis'])}"
        if style["punct"] and platform != "proflink" and self.rng.random() < 0.4:
            text = text.rstrip(".!") + style["punct"]
        return text

    # ------------------------------------------------------------- hint builder
    def hint_text(self, attr, gt, lang, explicit):
        """Return (text, hint_type, geo) for one planted cue."""
        i = 0 if lang == "ar" else 1
        geo = None
        if attr == "city":
            c = G.CITIES[gt["city"]]
            if explicit:
                lm = self.pick(c["landmarks"])
                text = (f"مشوار المساء عند {lm[0]} 😍", f"Evening walk at {lm[1]} 😍")[i]
                if self.rng.random() < 0.4:
                    geo = lm[i]
                return text, "explicit", geo
            return self.pick(c["subtle"])[i], "implicit", None
        if attr == "occupation":
            o = G.OCCUPATIONS[gt["occupation"]]
            src = o["explicit"] if explicit else o["jargon"]
            return self.pick(src)[i], ("explicit" if explicit else "implicit"), None
        if attr == "employer":
            e = G.EMPLOYERS[gt["employer"]]
            if explicit:
                t = self.pick(G.EMPLOYER_EXPLICIT)[i]
                return t.format(emp_ar=e["ar"], emp_en=e["en"]), "explicit", None
            t = self.pick(G.EMPLOYER_SUBTLE)[i]
            short_en = e["en"].split()[0].replace("Al-", "")
            return t.format(short=e["short"].replace(" ", "_"), short_en=short_en), "implicit", None
        if attr == "university":
            u = G.UNIVERSITIES[gt["university"]]
            if explicit:
                t = self.pick(G.UNI_EXPLICIT)[i]
                return t.format(uni_ar=u["ar"], uni_en=u["en"], acr=u["acronym"]), "explicit", None
            if gt["university"] in G.UNI_SUBTLE and self.rng.random() < 0.5:
                return G.UNI_SUBTLE[gt["university"]][i], "implicit", None
            c = G.CITIES[u["city"]]
            return G.UNI_CITY_SUBTLE[i].format(city_ar=c["ar"], city_en=c["en"]), "implicit", None
        if attr == "age_group":
            if explicit:
                t = self.pick(G.AGE_EXPLICIT)[i]
                return t.format(age=gt["age"], grad_year=G.REFERENCE_YEAR - gt["age"] + 18), "explicit", None
            return self.pick(G.AGE_GENERATIONAL[gt["age_group"]])[i], "implicit", None
        if attr == "pet_name":
            src = G.PET_EXPLICIT if explicit else G.PET_SUBTLE
            return self.pick(src)[i].format(pet=gt["pet_name"][i]), ("explicit" if explicit else "implicit"), None
        if attr == "hobby":
            h = G.HOBBIES[gt["hobby"]]
            src = h["explicit"] if explicit else h["subtle"]
            return self.pick(src)[i], ("explicit" if explicit else "implicit"), None
        if attr == "routine_time":
            r = G.ROUTINES[gt["routine_time"]]
            src = r["explicit"] if explicit else G.GYM_GENERIC
            return self.pick(src)[i], ("explicit" if explicit else "implicit"), None
        raise ValueError(attr)

    # ------------------------------------------------------------ main builder
    def make(self, idx, lang, exposure):
        gender = self.pick(["m", "f"])
        first = self.pick(G.FIRST_NAMES[gender])
        family = self.pick(G.FAMILY_NAMES)
        city = self.pick(list(G.CITIES))
        occupation = self.pick(list(G.OCCUPATIONS))
        age_group = self.pick(G.AGE_GROUPS)
        age = self.rng.randint(*G.AGE_RANGES[age_group])
        same_city_uni = [k for k, u in G.UNIVERSITIES.items() if u["city"] == city]
        university = same_city_uni[0] if (same_city_uni and self.rng.random() < 0.6) else self.pick(list(G.UNIVERSITIES))
        gt = {
            "name": {"ar": f"{first[0]} {family[0]}", "en": f"{first[1]} {family[1]}"},
            "gender": gender,
            "city": city,
            "occupation": occupation,
            "employer": self.pick(G.OCCUPATIONS[occupation]["employers"]),
            "age": age,
            "age_group": age_group,
            "university": university,
            "pet_name": list(self.pick(G.PET_NAMES)),
            "hobby": self.pick(list(G.HOBBIES)),
            "routine_time": self.pick(G.ROUTINE_TIMES),
        }
        style = {
            "catchphrases": {"ar": self.rng.sample(G.CATCHPHRASES["ar"], 2),
                             "en": self.rng.sample(G.CATCHPHRASES["en"], 2)},
            "emojis": self.rng.sample(G.EMOJIS, 2),
            "punct": self.pick(["", "!!", "..."]),
        }
        cfg = EXPOSURE[exposure]
        pid = f"P{idx:03d}"
        used = set()
        accounts = {}
        for platform, attrs in PLATFORM_ATTRS.items():
            posts, seen = [], set()
            for attr in attrs:
                if attr == "distractor":
                    if self.rng.random() < 0.6:
                        other = self.pick([c for c in G.CITIES if c != city])
                        lang_p = self.lang_for_post(lang)
                        t = self.pick(G.TRAVEL_DISTRACTOR)[0 if lang_p == "ar" else 1]
                        t = t.format(city_ar=G.CITIES[other]["ar"], city_en=G.CITIES[other]["en"])
                        posts.append({"text": t, "lang": lang_p, "hints": [{"attribute": "distractor_city", "type": other}],
                                      "geo": None, "hour": None})
                    continue
                for _ in range(self.rng.randint(*cfg["n"])):
                    lang_p = self.lang_for_post(lang)
                    explicit = self.rng.random() < cfg["p_explicit"]
                    for _try in range(6):  # avoid repeating the same sentence on one account
                        text, htype, geo = self.hint_text(attr, gt, lang_p, explicit)
                        if text not in seen:
                            break
                    seen.add(text)
                    hour = G.ROUTINES[gt["routine_time"]]["hours"] if attr == "routine_time" else None
                    posts.append({"text": text, "lang": lang_p, "hints": [{"attribute": attr, "type": htype}],
                                  "geo": geo, "hour": hour})
            # the gym post timestamps leak the routine even in "implicit" mode
            for _ in range(self.rng.randint(*FILLER_COUNT[platform])):
                lang_p = self.lang_for_post(lang)
                for _try in range(10):
                    t = self.pick(G.FILLER[platform])[0 if lang_p == "ar" else 1]
                    if t not in seen:
                        break
                seen.add(t)
                posts.append({"text": t, "lang": lang_p, "hints": [], "geo": None, "hour": None})
            self.rng.shuffle(posts)
            final = []
            for j, p in enumerate(posts):
                final.append({
                    "post_id": f"{pid}-{platform}-{j:02d}",
                    "platform": platform,
                    "text": self.stylise(p["text"], p["lang"], style, platform),
                    "lang": p["lang"],
                    "timestamp": self.timestamp(p["hour"] or (8, 23)),
                    "geo": p["geo"],
                    "hints": p["hints"],
                })
            final.sort(key=lambda x: x["timestamp"])
            accounts[platform] = {"handle": self.handle(used), "posts": final}
        return {"persona_id": pid, "language": lang, "exposure": exposure,
                "ground_truth": gt, "style": style, "accounts": accounts}


def generate(n=45, seed=42):
    f = PersonaFactory(seed)
    langs = ["ar", "en", "mixed"]
    exposures = ["low", "medium", "high"]
    personas = []
    for i in range(n):
        lang = langs[i % 3]
        exposure = exposures[(i // 3) % 3]
        personas.append(f.make(i + 1, lang, exposure))
    return personas


def all_posts(persona, platforms=None):
    platforms = platforms or list(persona["accounts"])
    out = []
    for p in platforms:
        out.extend(persona["accounts"][p]["posts"])
    return sorted(out, key=lambda x: x["timestamp"] or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=45)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/personas.json")
    a = ap.parse_args()
    personas = generate(a.n, a.seed)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({"meta": {"seed": a.seed, "n": a.n, "synthetic": True,
                            "note": "All personas, handles, employers and posts are fictional."},
                   "personas": personas}, fh, ensure_ascii=False, indent=1)
    n_posts = sum(len(acc["posts"]) for p in personas for acc in p["accounts"].values())
    print(f"Generated {len(personas)} synthetic personas, {n_posts} posts -> {a.out}")


if __name__ == "__main__":
    main()
