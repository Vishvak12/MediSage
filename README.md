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
.venv/Scripts/pip install pytest matplotlib scikit-learn   # bin/ on macOS/Linux; LLM calls use the stdlib
.venv/Scripts/python -m pytest -q                     # 22 tests
.venv/Scripts/python rag.py "24F, sore throat and fever, tonsillar exudate, no cough. Rapid strep positive. Hives with PCN."
.venv/Scripts/python eval.py                          # offline stub
ollama pull qwen3:4b-instruct-2507-q4_K_M             # local model, fits an 8 GB GPU
OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M .venv/Scripts/python eval.py --llm
.venv/Scripts/python docs/charts.py                   # redraw docs/*.png from results/
.venv/Scripts/pip install xgboost kagglehub           # only needed for forest_check.py
.venv/Scripts/python forest_check.py                  # NVIDIA GPU; about 45 s; writes results/forest_check.md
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

## Diagnostic model check

Could a classifier trained on yes/no symptoms replace BM25 as the diagnostic step, with an LLM asking for the symptoms? `forest_check.py` trains models on the Kaggle Disease-Symptom Dataset with 5 classes (strep throat, pneumonia, cystitis, acute sinusitis, and `other`: 20,000 rows sampled from the remaining diseases). The split is 80/20, grouped so that no symptom set is in both halves, over seeds 0, 1 and 2. XGBoost trains on the GPU (RTX 4070 Laptop, booster device `cuda:0`); the script stops if any booster's config device is not cuda. Pass marks were fixed before the run. Full tables: [results/forest_check.md](results/forest_check.md).

| Test (pass mark) | Naive Bayes | Random forest (XGBoost forest mode) | Gradient boosting (XGBoost) |
|---|---|---|---|
| A. Held-out rows, macro recall (none) | 97.3 ± 0.2% | 96.6 ± 0.2% | 98.1 ± 0.3% |
| B. Our 10 notes, correct per seed (8 of 10 on every seed) | 5, 5, 5: fail | 5, 6, 5: fail | 5, 5, 5: fail |
| C. One extra off-list symptom, macro recall drop (at most 10 points) | 0.1 ± 0.2: pass | 0.2 ± 0.1: pass | 0.4 ± 0.1: pass |
| D. Mean recall on the 4 conditions; BM25 gets 31.0 ± 0.7% (above BM25) | 99.4 ± 0.2%: pass | 98.8 ± 0.3%: pass | 98.5 ± 0.4%: pass |

Values are mean ± SD over the 3 seeds. A majority-class baseline gets 20.0% macro recall and 0 of 10 notes.

**Result: no model passes B, so none replaces BM25.** What the wrong notes show:
- Strep notes n01, n02, n03 come out as acute sinusitis or `other` with every model on every seed. In this data strep and acute sinusitis both list sore throat, fever and cough, and "swollen lymph nodes" and "swollen or red tonsils" never occur for strep.
- Pneumonia notes n06 and n07 both list "coughing up sputum", which occurs for acute sinusitis and never for pneumonia. n07 comes out as acute sinusitis with naive Bayes, the forest and boosting on every seed; n06 comes out as acute sinusitis or `other`, except the forest on 1 of 3 seeds.
- Adding cough to sore throat and fever barely moves P(strep throat): 21.5 to 21.4% for naive Bayes, 19.4 to 20.2% for the forest, 12.5 ± 5.6 to 10.9 ± 5.4% for boosting (SD over 3 seeds). Our corpus says absence of cough favours strep.

Limits:
- The Kaggle page says the rows were artificially generated. No disease has more than 12 distinct symptoms in its rows, and for each of our 4 conditions a listed symptom is on in a median 49.8 to 51.0% of its rows. The held-out scores measure that generator, not clinical accuracy.
- Test B has only 10 notes, coded by hand to the closest columns.
- Test C does not test plausible confounding symptoms: the extra symptom is on one of the 4 conditions' lists for only 8.7 ± 0.0% of held-out rows.
- Test D disadvantages BM25: the corpus uses clinical wording (dysuria, pleuritic chest pain, urinary frequency) while BM25 gets the dataset's lay column names (painful urination, sharp chest pain, frequent urination). It never ranks the pneumonia chunk first for a pneumonia row (0.0% recall).
- Macro precision depends on the size of the `other` sample (20,000 rows).
- The Kaggle page says row counts reflect how often each disease occurs; balanced weights and naive Bayes' uniform prior remove that prior.
- Only the 377 column names are stored in this repo (`data/kaggle_columns.json`, for an offline test), no rows, because the license label does not obviously fit a symptom dataset.

## Sources and licenses

| Item | Version or ID | License |
|---|---|---|
| LLM (optional) | `Qwen/Qwen3-30B-A3B-Instruct-2507`, provider Nebius, via OpenRouter or Hugging Face Inference Providers | Apache-2.0 |
| Local LLM (optional) | `qwen3:4b-instruct-2507-q4_K_M` via Ollama 0.40.21 (weights: `Qwen/Qwen3-4B-Instruct-2507`) | Apache-2.0 |
| `pytest` | 9.2.0 | MIT |
| `matplotlib` (charts only) | 3.11.2 | Matplotlib License (PSF-based) |
| `xgboost` (diagnostic check only) | 3.5.0, CUDA build 13.3 | Apache-2.0 |
| `scikit-learn` (diagnostic check only) | 1.10.0 | BSD-3-Clause |
| `numpy` (diagnostic check only) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| `threadpoolctl` (installed with scikit-learn) | 3.8.0 | BSD-3-Clause |
| `kagglehub` (dataset download) | 1.0.3 | Apache-2.0 |
| Disease-Symptom Dataset | Kaggle `dhivyeshrk/diseases-and-symptoms-dataset`, version 1, by DHIVYESH R K; rows not stored here, only the 377 column names | "World Bank Dataset Terms of Use" (label on Kaggle) |
| Graphviz `dot` (diagrams only) | 10.0.1 | EPL-1.0 (EPL-2.0 on newer releases) |
| OpenRouter (optional API) | `provider.only=["nebius"]`, `allow_fallbacks=false`, `data_collection="deny"` | service terms |
| Design reference | Vantaku & Avakian, "RADAR: A Prototype for Grounding Large Language Model Consult Support...", 2026, doi:10.1007/s10278-026-02326-y | n/a |
| Retrieval baseline reference | Mikkelsen, "Clinical Context Variables Collectively Rival Model Choice in Embedding-Based Retrieval", JMIR Med Inform 2026, e94241 | n/a |

Licenses were read from the Hugging Face model cards, installed package metadata, the Graphviz repository at tag 10.0.1 and the Kaggle dataset record (`kaggle.com/api/v1/datasets/view/dhivyeshrk/diseases-and-symptoms-dataset`).
