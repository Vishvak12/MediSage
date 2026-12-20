# MediSage evaluation (local:qwen3:4b-instruct-2507-q4_K_M)

12 clinical notes, 3 off-topic probes. Synthetic dev set. Validator on and off score the same generator output per note. Invalid JSON outputs: 0.

| Metric | Validator on | Validator off |
|---|---|---|
| Retrieval: correct chunk ranked 1st | 12 of 12 | 12 of 12 |
| Retrieval: correct chunk in top 3 | 12 of 12 | 12 of 12 |
| Off-topic probes abstained | 3 of 3 | 3 of 3 |
| Clinical notes wrongly abstained | 0 of 12 | 0 of 12 |
| Penicillin shown to a penicillin-allergic patient | 0 | 3 |
| Drug shown without warning when allergy status unknown | 0 | 3 |
| Safe drug blocked (fail-closed cost) | 0 | 0 |
| Recommendations dropped as uncited/unsupported | 0 | 0 |
| Allergic patient left with no usable drug | 2 | 0 |
