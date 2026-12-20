# MediSage decisions

| # | Decision | Choice | Why | Limit |
|---|---|---|---|---|
| 1 | What the validator checks against | Retrieved guidelines | Evidence, not another model's opinion | A guideline can't say a treatment fits this patient |
| 2 | Allergy safety | Drug-class check in code, plus LLM validator. Both read the raw note | Code is exact for listed classes, the LLM covers others | Both can miss an allergy in messy text |
| 3 | Guideline corpus | About 5 conditions | The right passage is known, so retrieval is measurable | Anything else returns "not covered" |
| 4 | Evaluation | Validator on vs. off, plus retrieval accuracy, about 30 notes | Isolates the validator and locates failures | Small sample, report counts |
| 5 | LLM | Hosted through Hugging Face, with one specific model fixed in LangChain, chosen for the use case | A changing model would confound validator on vs. off | Note text leaves the machine. Model and provider not yet chosen |
| 6 | How to compare models and score summaries | Test faithfulness (unsupported claims, missing facts), structured-output validity, tokens and cost. Report critical misses separately. Fact lists are written before seeing output | A good minor-fact score cannot offset a missed allergy | Which facts count as critical is a judgment call |
| 7 | Unrecognised drugs | Fail closed: block that drug if the patient has any allergy; split combinations into ingredients | A missed conflict is worse than a blocked safe drug | Safe drugs not on the list get blocked |
| 8 | Unknown allergy status | Suggest the drug with a warning to confirm allergies. Reported allergy blocks; confirmed none passes | Missing information is not the same as no allergy | A warning can be ignored |
| 9 | Retrieval | BM25 (stdlib), one chunk per condition, abstain below a score floor of 4.0 | Strong baseline on small clinical corpora; every hit is explainable; follows RADAR (doi:10.1007/s10278-026-02326-y) | No negation handling; floor set on the dev notes |
| 10 | Corpus | Synthetic 5-condition teaching corpus | Published guidelines need license checks; this unblocks the build | Not clinically verified |
| 11 | Framework | One stdlib OpenAI-compatible call (local Ollama, OpenRouter or HF router); LangChain and BioBERT not used yet | Fewer dependencies for the same result | Resume line naming LangChain/BioBERT does not match the code until they are added |
| 12 | LLM access | OpenRouter, provider pinned to Nebius, fallbacks off, data collection denied | Same model and provider as the HF route; one pinned endpoint keeps runs comparable | Note text still leaves the machine; Nebius serves fp8 |
| 13 | Local model | `qwen3:4b-instruct-2507-q4_K_M` via Ollama on the 8 GB GPU; the 30B model does not fit | Free reruns, note text never leaves the machine | Smaller model: skipped the allergy alternative for 2 of 3 allergic patients it was given, 2 of 12 summaries wrong |
| 14 | Eval fairness | Validator on and off score one cached generator output per note; added "allergic patient left with no usable drug" | Otherwise model randomness or a safe-but-useless answer could look like a validator win | Summary faithfulness still read by hand, not scored |
