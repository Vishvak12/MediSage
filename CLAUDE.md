# MediSage

Multi-agent clinical-text demo (summarizer, diagnostic, validator) built to be defended in AI/LLM engineer interviews. Synthetic notes only. Not for real patients.

Keep this file under 300 lines. Move detail into its own file and link to it.

Give each new folder of work a short `CLAUDE.md`: what the folder is for and where its references are. Update it when the folder changes. Leave code relationships to graphify.

## Status
RAG pipeline works offline and with local Qwen3 4B on the GPU (19 tests pass; evals in `results/`). Hosted 30B run not done (no OpenRouter key found in this environment). Summaries not validated. Nothing committed.

## File map
- `rag.py`: pipeline (retrieve, extract_allergies, stub/LLM generate, validate, run); `python rag.py "<note>"`
- `allergy.py`: drug-class check (`conflicts`, `review`)
- `eval.py`: validator on vs off on `data/notes.jsonl` (one cached generator output per note); writes `results/eval_<backend>.md` and `results/outputs_<backend>.json`
- `data/guidelines.md`: synthetic 5-condition corpus, one chunk per `## id: title` section
- `data/notes.jsonl`: 12 synthetic notes + 3 off-topic probes with expected chunk and allergies
- `test_*.py`: pytest suite (LLM path tested with a faked API)
- `docs/`: PLAN.md; `architecture.dot/png` (components), `rag_flow.dot/png` (decision flow), `charts.py` -> `safety.png`, `retrieval_scores.png`
- `README.md`: GitHub page with results and licenses
- Ignore: `.venv/`, `graphify-out/`, `__pycache__/`, `.pytest_cache/`

## Key settings
- Python 3.12 in `.venv`; `pytest` 9.2.0, `matplotlib` 3.11.2 (charts only); Graphviz 10.0.1 for diagrams; LLM calls via stdlib urllib
- Model Qwen3-30B-A3B-Instruct-2507, provider nebius, temperature 0, max_tokens 400, JSON mode. Backend order: `OLLAMA_MODEL` (local, `qwen3:4b-instruct-2507-q4_K_M`, Ollama 0.40.21, port 11434), then `OPENROUTER_API_KEY` (no fallbacks, data_collection deny), then `HF_TOKEN`
- BM25 k1=1.5, b=0.75, top-k 3, abstain floor 4.0 (set on dev notes)

## Read when needed
- [DECISIONS.md](DECISIONS.md): what was chosen, why, and its limit
- [docs/PLAN.md](docs/PLAN.md): design, 2-week schedule, verification

## Teach Socratically
- Before each open decision, ask one question and let the user answer in their own words.
- Push back with a concrete failure case. If they are stuck, lay out the trade-offs, then ask again.
- No code for a step until its question is answered. Log the answer in DECISIONS.md.

## Ponytail, throughout
Use the `ponytail:ponytail` skill (level: full) for all code.

## Rules
- Test-driven development.
- No commits before the user reviews. No AI attribution.
- Cite every model, dataset, tool and guideline with a license read from its official source.
- Report only numbers that were actually measured. Report counts for small samples.

## graphify

- If graphify-out/graph.json exists, use `graphify query "<question>"`, `path "<A>" "<B>"` or `explain "<concept>"` before searching or reading source. Tell exploring subagents the same.
- Use graphify-out/wiki/index.md (if present) for navigation; GRAPH_REPORT.md only for broad architecture review.
- After changing code, run `graphify update .` (no API cost).
- Large diffs to a committed graph.json are expected.
