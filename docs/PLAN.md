# MediSage plan (2 weeks)

## Design
```
note ─┬─> summarizer ─> retriever ─> diagnostic ─> LLM validator ─> output
      └─> allergy extractor ─> drug-class check (code) ───┘
```
The summarizer is also prompted to keep allergies. Reasons for the two safety layers: [DECISIONS.md](../DECISIONS.md) #2.

## Steps
| Days | Build | Question to answer first |
|---|---|---|
| 1 | Setup, LLM provider | Hosted or local model, and what that means for patient data and cost? |
| 2-3 | Guidelines for 5 conditions, chunking, retrieval | How do you chunk a guideline so a recommendation keeps its exceptions? |
| 4-5 | 30 synthetic notes with expected answers, planted traps | Why write the tests before the agents? |
| 6-7 | Summarizer, diagnostic, validator | Plain chain, LangChain or LangGraph? What happens on rejection? |
| 8-9 | Allergy extraction, drug-class check | What should BioBERT do, and what can't it do? |
| 10-11 | Evaluation runs | What result would show the validator isn't worth it? |
| 12 | Minimal web page | What must the user see to avoid over-trusting it? |
| 13-14 | README, resume bullet, mock interview | Explain a failure you found. |

## Constraints
- Python and LangChain. BioBERT only where it does a real job: compare a fine-tuned NER checkpoint with a simple dictionary match.
- If time runs short, cut the web page first, then the number of conditions. Keep the evaluation.

## Verification
- `pytest`: "hives with PCN" blocks amoxicillin, "no known allergies" blocks nothing.
- One evaluation script: unsafe suggestions caught, good ones wrongly blocked, retrieval hits, validator on and off.
- One end-to-end run on a trap note.
- Mock interview: explain each row of DECISIONS.md unaided.
