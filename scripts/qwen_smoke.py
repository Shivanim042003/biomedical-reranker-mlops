import os, requests, json
key = os.environ["OPENROUTER_API_KEY"]
slug = "qwen/qwen3.8-27b"
models = requests.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]
m = next((x for x in models if x["id"] == slug), None)
print("listed:", bool(m))
if m:
    print({k: v for k, v in m.items() if "reason" in k.lower()})
    print("supports reasoning param:", "reasoning" in (m.get("supported_parameters") or []))
prompt = ("Rate how relevant the passage is to the query on a scale 0-3 "
          "(0 not relevant, 3 highly relevant). Answer with one digit only.\n\n"
          "Query: does vitamin D reduce fracture risk\n\n"
          "Passage: A randomized trial of vitamin D supplementation and hip fracture incidence in older adults.\n\nScore:")
r = requests.post("https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": "Bearer " + key}, timeout=120,
    json={"model": slug, "temperature": 0, "max_tokens": 16,
          "reasoning": {"effort": "none"},
          "messages": [{"role": "user", "content": prompt}]})
print("status:", r.status_code)
j = r.json()
print(json.dumps(j.get("error"), indent=1) if "error" in j else "")
if "choices" in j:
    print("reply:", repr(j["choices"][0]["message"].get("content")))
    print("usage:", j.get("usage"))
