"""MediSage RAG pipeline: retrieve -> generate -> validate -> allergy review.

Design follows RADAR (Vantaku & Avakian, 2026, doi:10.1007/s10278-026-02326-y):
BM25 retrieval, a score floor for abstention, structured output, and a
deterministic validator that drops recommendations not backed by a retrieved chunk.
"""

import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from allergy import review

CORPUS = Path(__file__).parent / "data" / "guidelines.md"
# Same model and provider on both backends, pinned so validator on/off runs are comparable.
OPENROUTER_MODEL = "qwen/qwen3-30b-a3b-instruct-2507"
HF_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROVIDER = "nebius"
FLOOR = 4.0  # ponytail: hand-set on the eval notes; re-tune if the corpus grows
TOP_K = 3


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks():
    sections = CORPUS.read_text(encoding="utf-8").split("\n## ")[1:]
    chunks = []
    for s in sections:
        head, body = s.split("\n", 1)
        cid, title = head.split(": ", 1)
        chunks.append({"id": cid, "title": title, "text": body.strip()})
    return chunks


CHUNKS = load_chunks()


def bm25(query, docs, k1=1.5, b=0.75):
    # ponytail: stdlib BM25 over 5 chunks; swap for rank_bm25 or hybrid dense if the corpus grows
    toks = [tokens(d) for d in docs]
    avg = sum(map(len, toks)) / len(toks)
    df = Counter(t for doc in toks for t in set(doc))
    n = len(toks)
    q = tokens(query)
    scores = []
    for doc in toks:
        tf = Counter(doc)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(doc) / avg))
        scores.append(s)
    return scores


def retrieve(query, k=TOP_K):
    """Top-k chunks with scores, or [] when the best score is below FLOOR (abstain)."""
    scores = bm25(query, [c["title"] + " " + c["text"] for c in CHUNKS])
    ranked = sorted(zip(scores, CHUNKS), key=lambda x: -x[0])
    if ranked[0][0] < FLOOR:
        return []
    return [dict(c, score=round(s, 2)) for s, c in ranked[:k]]


def extract_allergies(note):
    """None = not mentioned (unknown); [] = no known drug allergies; else the allergens."""
    low = note.lower()
    if re.search(r"\bnkda\b|no known (drug )?allergies", low):
        return []
    found = re.findall(r"(?:allergic to|allergy to|allergies?:)\s*([a-z-]+)|(?:hives|rash|anaphylaxis) (?:with|to|from) ([a-z-]+)", low)
    found = [a or b for a, b in found]
    return found or None


def stub_generate(note, hits):
    """Deterministic generator: first-line and allergy alternative from the top chunk."""
    top = hits[0]
    drugs = re.findall(r"(?:First-line|Penicillin allergy): ([a-z-]+)", top["text"])
    return {
        "summary": None,
        "condition": top["title"],
        "recommendations": [{"drug": d, "citation": top["id"]} for d in dict.fromkeys(drugs)],
    }


PROMPT = """You are a clinical decision-support assistant for a demo on synthetic notes.
Use ONLY the numbered passages. Return one JSON object and nothing else:
{{"summary": "<2 sentences, only facts stated in the note, keep allergies and medications>",
  "condition": "<most likely condition from the passages>",
  "recommendations": [{{"drug": "<drug name exactly as written in a passage>", "citation": "<passage id>"}}]}}
If the passages do not fit the note, return "condition": "INSUFFICIENT_EVIDENCE" and an empty list.

Note:
{note}

Passages:
{passages}"""


def chat_request(prompt, env=os.environ):
    """(url, headers, body) for an OpenAI-compatible chat call. OpenRouter first, else Hugging Face."""
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 400, "response_format": {"type": "json_object"}}
    if env.get("OLLAMA_MODEL"):  # local open weights on this machine; nothing leaves it
        url, key = "http://localhost:11434/v1/chat/completions", "ollama"
        body["model"] = env["OLLAMA_MODEL"]
    elif env.get("OPENROUTER_API_KEY"):
        url, key = "https://openrouter.ai/api/v1/chat/completions", env["OPENROUTER_API_KEY"]
        body["model"] = OPENROUTER_MODEL
        body["provider"] = {"only": [PROVIDER], "allow_fallbacks": False,
                            "require_parameters": True, "data_collection": "deny"}
    else:
        url, key = "https://router.huggingface.co/v1/chat/completions", env["HF_TOKEN"]
        body["model"] = f"{HF_MODEL}:{PROVIDER}"
    return url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body


def llm_backend():
    if os.environ.get("OLLAMA_MODEL"):
        return f"local:{os.environ['OLLAMA_MODEL']}"
    if os.environ.get("OPENROUTER_API_KEY"):
        return f"openrouter:{OPENROUTER_MODEL}@{PROVIDER}"
    if os.environ.get("HF_TOKEN"):
        return f"hf:{HF_MODEL}@{PROVIDER}"
    return None


def llm_generate(note, hits):
    passages = "\n\n".join(f"[{h['id']}] {h['title']}\n{h['text']}" for h in hits)
    url, headers, body = chat_request(PROMPT.format(note=note, passages=passages))
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        content = json.load(r)["choices"][0]["message"]["content"]
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Invalid structured output counts as no recommendation, never as a guess.
        return {"summary": None, "condition": "INVALID_OUTPUT", "recommendations": []}


def validate(recs, hits):
    """Keep a recommendation only if it cites a retrieved chunk that names the drug."""
    by_id = {h["id"]: h["text"].lower() for h in hits}
    kept, dropped = [], []
    for r in recs:
        text = by_id.get(r.get("citation"))
        (kept if text and r.get("drug", "").lower() in text else dropped).append(r)
    return kept, dropped


def run(note, use_llm=None, validator=True):
    use_llm = bool(llm_backend()) if use_llm is None else use_llm
    allergies = extract_allergies(note)
    hits = retrieve(note)
    if not hits:
        return {"condition": "INSUFFICIENT_EVIDENCE", "allergies": allergies, "hits": [], "recommendations": [], "dropped": []}
    out = (llm_generate if use_llm else stub_generate)(note, hits)
    recs, dropped = validate(out.get("recommendations", []), hits) if validator else (out.get("recommendations", []), [])
    if validator:
        status = review(allergies, [r["drug"] for r in recs])
        recs = [dict(r, status=status[r["drug"]]) for r in recs]
    return {
        "summary": out.get("summary"),
        "condition": out.get("condition"),
        "allergies": allergies,
        "hits": [(h["id"], h["score"]) for h in hits],
        "recommendations": recs,
        "dropped": dropped,
        "mode": llm_backend() if use_llm else "offline stub",
    }


if __name__ == "__main__":
    note = " ".join(sys.argv[1:]) or "24F, sore throat and fever 2 days, tonsillar exudate, no cough. Rapid strep positive. Hives with PCN."
    print(json.dumps(run(note), indent=2))
