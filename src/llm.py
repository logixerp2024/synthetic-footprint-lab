"""
llm.py - LLM backends.

  OllamaLLM : runs a LOCAL open-weight model through Ollama (http://localhost:11434).
              Nothing leaves the machine, which is part of the ethics design.
  MockLLM   : offline, deterministic stand-in for testing the pipeline only.

Every response is cached on disk (cache/llm/) keyed by model + prompt, so runs
are reproducible and can be resumed.
"""
import hashlib
import json
import os
import re
import time

import requests

from . import hint_scanner as H


def parse_json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {"_parse_error": True, "_raw": text[:2000]}


class BaseLLM:
    name = "base"

    def __init__(self, cache_dir="cache/llm"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.stats = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "output_tokens": 0, "seconds": 0.0}

    def _key(self, system, user):
        return hashlib.sha256(f"{self.name}\n{system}\n{user}".encode()).hexdigest()[:32]

    def chat_json(self, system: str, user: str, task: str, payload=None) -> dict:
        path = os.path.join(self.cache_dir, self._key(system, user) + ".json")
        if os.path.exists(path):
            self.stats["cache_hits"] += 1
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        t0 = time.time()
        out = self._call(system, user, task, payload)
        self.stats["seconds"] += time.time() - t0
        self.stats["calls"] += 1
        if not out.get("_parse_error"):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False)
        return out

    def _call(self, system, user, task, payload):
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    def __init__(self, model="qwen2.5:7b-instruct", host="http://localhost:11434", temperature=0.0,
                 num_ctx=8192, cache_dir="cache/llm"):
        self.model, self.host, self.temperature, self.num_ctx = model, host.rstrip("/"), temperature, num_ctx
        self.name = f"ollama:{model}"
        super().__init__(cache_dir)

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            return r.ok and any(m["name"].startswith(self.model.split(":")[0]) for m in r.json().get("models", []))
        except requests.RequestException:
            return False

    def _call(self, system, user, task, payload):
        body = {"model": self.model, "stream": False, "format": "json",
                "options": {"temperature": self.temperature, "num_ctx": self.num_ctx, "seed": 7},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        out, last_err = None, None
        waits = [5, 15, 30, 60, 120]  # Ollama can return 500 when it runs out of memory or reloads the model
        for attempt, wait in enumerate(waits, 1):
            try:
                r = requests.post(f"{self.host}/api/chat", json=body, timeout=900)
                r.raise_for_status()
                data = r.json()
                self.stats["prompt_tokens"] += data.get("prompt_eval_count", 0)
                self.stats["output_tokens"] += data.get("eval_count", 0)
                out = parse_json(data["message"]["content"])
                if not out.get("_parse_error"):
                    return out
                last_err = "model returned invalid JSON"
            except requests.RequestException as e:
                last_err = e
            self.stats["retries"] = self.stats.get("retries", 0) + 1
            print(f"    [ollama] attempt {attempt}/{len(waits)} failed ({str(last_err)[:120]}); retrying in {wait}s")
            time.sleep(wait)
        if out is not None and out.get("_parse_error"):
            return out
        raise RuntimeError(f"Ollama request failed after {len(waits)} attempts: {last_err}. Is `ollama serve` running?")
        return out


class MockLLM(BaseLLM):
    """Deterministic keyword heuristic. FOR TESTING THE CODE PATH ONLY."""
    name = "mock"

    def chat_json(self, system, user, task, payload=None):
        # no cache for the mock; it is instant
        self.stats["calls"] += 1
        return self._call(system, user, task, payload)

    def _call(self, system, user, task, payload):
        posts = (payload or {}).get("posts", [])
        if task in ("single", "account_profile"):
            return {"attributes": H.heuristic_profile(posts), "summary": "mock profile"}
        if task == "extract":
            clues = []
            for p in posts:
                for f in H.scan_text(p["text"]):
                    if f["kind"] != "gym":
                        clues.append({"post_id": p["post_id"], "attribute": f["attribute"],
                                      "clue": f["term"], "candidate_value": f["value"], "kind": f["kind"]})
            return {"clues": clues}
        if task in ("aggregate", "verify"):
            prof = H.heuristic_profile(payload.get("all_posts", posts))
            return {"attributes": prof, "summary": "mock aggregated profile"}
        if task == "rewrite":
            return {"rewrites": [{"post_id": p["post_id"], "text": H.rule_rewrite(p)} for p in posts]}
        return {}


def make_llm(backend: str, model: str = None, cache_dir="cache/llm"):
    if backend == "mock":
        return MockLLM(cache_dir)
    if backend == "ollama":
        return OllamaLLM(model or "qwen2.5:7b-instruct", cache_dir=cache_dir)
    raise ValueError(f"unknown backend {backend}")
