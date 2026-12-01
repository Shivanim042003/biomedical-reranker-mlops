import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = (
    "You are judging search results for a biomedical literature search.\n"
    "Rate how relevant the document is to the query on a scale from 0 to 3:\n"
    "0 = not relevant, 1 = marginally relevant, 2 = relevant, "
    "3 = highly relevant and directly answers the query.\n"
    "Reply with only the number.\n\n"
    "Query: {query}\n\nDocument: {document}\n"
)
MAX_DOC_CHARS = 2000


def build_prompt(query, document):
    return PROMPT.format(query=query, document=document[:MAX_DOC_CHARS])


def parse_score(text):
    """First digit 0-3 in the reply, or None if there is none."""
    m = re.search(r"[0-3]", text or "")
    return int(m.group()) if m else None


def openrouter_call(model, prompt, api_key, retries=5):
    import requests

    for attempt in range(retries):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": 16,
                },
                timeout=60,
            )
            if r.status_code == 200:
                data = r.json()
                if "choices" in data:
                    usage = data.get("usage", {})
                    return {
                        "content": data["choices"][0]["message"]["content"] or "",
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                    }
            elif r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:200]}")
        except requests.RequestException:
            pass
        time.sleep(2**attempt)
    raise RuntimeError("OpenRouter: too many failed attempts")


class LLMScorer:
    """Scores (query, document) pairs 0-3 with an LLM. Every reply is cached on disk."""

    def __init__(self, model, cache_path, api_key=None, call=None, workers=8):
        self.model = model
        self.cache_path = Path(cache_path)
        self.workers = workers
        self._call = call or (lambda m, p: openrouter_call(m, p, api_key))
        self._lock = threading.Lock()
        self.cache = {}
        self.new_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.parse_failures = 0
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        if self.cache_path.exists():
            with open(self.cache_path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec

    def _key(self, prompt):
        return hashlib.sha256((self.model + "\n" + prompt).encode("utf-8")).hexdigest()

    def _score_prompt(self, prompt):
        key = self._key(prompt)
        with self._lock:
            rec = self.cache.get(key)
        if rec is None:
            rec = {"key": key, **self._call(self.model, prompt)}
            with self._lock:
                self.cache[key] = rec
                with open(self.cache_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                self.new_calls += 1
                self.prompt_tokens += rec.get("prompt_tokens", 0)
                self.completion_tokens += rec.get("completion_tokens", 0)
        score = parse_score(rec["content"])
        if score is None:
            with self._lock:
                self.parse_failures += 1
            score = 0
        return float(score)

    def predict(self, pairs, batch_size=None):
        prompts = [build_prompt(q, d) for q, d in pairs]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._score_prompt, prompts))
