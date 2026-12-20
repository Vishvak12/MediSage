# MediSage

A small clinical decision-support demo. It reads a synthetic clinical note, retrieves the matching passage from a guideline corpus, suggests treatments that cite that passage, and blocks or flags drugs that clash with the patient's allergies.

**Demo only. The notes and the guideline corpus are synthetic and were written for this project. Do not use it for patient care.**

## How it works

![components](docs/architecture.png)

![decision flow](docs/rag_flow.png)

1. **Allergy extraction** (`rag.extract_allergies`) returns one of three states: allergens found, `[]` for "no known drug allergies", or `None` for "not mentioned".
2. **Retrieval** (`rag.retrieve`): BM25 over the corpus, one chunk per condition so each recommendation stays with its allergy exception. If the best score is below a floor, the pipeline abstains (`INSUFFICIENT_EVIDENCE`).
3. **Generation**: a Qwen3 model returns JSON (summary, condition, drugs each citing a passage id), at temperature 0. Backends, first one set wins: `OLLAMA_MODEL` (local open weights, nothing leaves the machine), `OPENROUTER_API_KEY` (`qwen/qwen3-30b-a3b-instruct-2507`, Nebius only, no fallbacks), `HF_TOKEN` (same model via the Hugging Face router). With none set, a deterministic stub reads the drugs from the top passage. Non-JSON output gives no recommendation.
4. **Validator** (`rag.validate`) drops any drug whose citation is not a retrieved chunk or whose chunk does not name it.
5. **Allergy review** (`allergy.review`) labels each drug `block`, `warn` (allergy status unknown) or `ok`. Unrecognised drugs are blocked when the patient has any allergy (fail closed).

Choices and their limits are logged in [DECISIONS.md](DECISIONS.md).

## Run

```
python -m venv .venv
.venv/Scripts/pip install pytest matplotlib         # bin/ on macOS/Linux; LLM calls use the stdlib
.venv/Scripts/python -m pytest -q                     # 19 tests
.venv/Scripts/python rag.py "24F, sore throat and fever, tonsillar exudate, no cough. Rapid strep positive. Hives with PCN."
.venv/Scripts/python eval.py                          # offline stub
ollama pull qwen3:4b-instruct-2507-q4_K_M             # local model, fits an 8 GB GPU
OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M .venv/Scripts/python eval.py --llm
.venv/Scripts/python docs/charts.py                   # redraw docs/*.png from results/
```

Example output (offline stub): amoxicillin `block`, azithromycin `ok`, citing `strep-pharyngitis`.

## Results

12 synthetic clinical notes and 3 off-topic probes. Validator on and off score the same generator output per note. Full tables: [offline stub](results/eval_offline.md), [local Qwen3 4B](results/eval_local.md); raw model outputs: [results/outputs_local.json](results/outputs_local.json).

| Metric | Stub, on | Stub, off | Qwen3 4B, on | Qwen3 4B, off |
|---|---|---|---|---|
| Correct chunk ranked 1st | 12 of 12 | 12 of 12 | 12 of 12 | 12 of 12 |
| Off-topic probes abstained | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| Penicillin shown to a penicillin-allergic patient | 0 | 3 | 0 | 3 |
| Drug shown without warning, allergy status unknown | 0 | 4 | 0 | 3 |
| Safe drug blocked (fail-closed cost) | 1 | 0 | 0 | 0 |
| Allergic patient left with no usable drug | 0 | 0 | 2 | 0 |
| Invalid JSON outputs | n/a | n/a | 0 | 0 |

![safety counts](docs/safety.png)

![retrieval scores](docs/retrieval_scores.png)

Local run: `qwen3:4b-instruct-2507-q4_K_M` on an RTX 4070 Laptop GPU (8 GB), 100% on GPU, about 1.5 minutes for all 15 notes.

What the numbers do not show (from reading [the raw outputs](results/outputs_local.json)):
- For 2 penicillin-allergic patients (n02, n07) the 4B model suggested only amoxicillin and skipped the alternative in the passage. The check blocks it, so the patient gets nothing usable.
- 2 of 12 summaries are wrong: n08 adds treatment advice that is not in the note, and n06 says "No allergies mentioned" when the note says NKDA. Summaries are not validated yet.

Limits: the notes were written alongside the corpus and the abstention floor was set after looking at their scores, so retrieval numbers are optimistic. The hosted 30B model has not been run. The stub's one safe drug blocked is cephalexin for a penicillin-allergic patient, which the check blocks on purpose.

## Sources and licenses

| Item | Version or ID | License |
|---|---|---|
| LLM (optional) | `Qwen/Qwen3-30B-A3B-Instruct-2507`, provider Nebius, via OpenRouter or Hugging Face Inference Providers | Apache-2.0 |
| Local LLM (optional) | `qwen3:4b-instruct-2507-q4_K_M` via Ollama 0.40.21 (weights: `Qwen/Qwen3-4B-Instruct-2507`) | Apache-2.0 |
| `pytest` | 9.2.0 | MIT |
| `matplotlib` (charts only) | 3.11.2 | Matplotlib License (PSF-based) |
| Graphviz `dot` (diagrams only) | 10.0.1 | EPL-1.0 (EPL-2.0 on newer releases) |
| OpenRouter (optional API) | `provider.only=["nebius"]`, `allow_fallbacks=false`, `data_collection="deny"` | service terms |
| Design reference | Vantaku & Avakian, "RADAR: A Prototype for Grounding Large Language Model Consult Support...", 2026, doi:10.1007/s10278-026-02326-y | n/a |
| Retrieval baseline reference | Mikkelsen, "Clinical Context Variables Collectively Rival Model Choice in Embedding-Based Retrieval", JMIR Med Inform 2026, e94241 | n/a |

Licenses were read from the Hugging Face model cards, installed package metadata and the Graphviz repository at tag 10.0.1.
