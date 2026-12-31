# Diagnostic model check

Written by `forest_check.py`. Pass marks were fixed in the plan before the first run. Synthetic data, not for patient care.

## Data

- Kaggle "Disease-Symptom Dataset" (`dhivyeshrk/diseases-and-symptoms-dataset`), file `Final_Augmented_dataset_Diseases_and_Symptoms.csv`. License label on Kaggle: "World Bank Dataset Terms of Use". The Kaggle page says the rows were artificially generated, and that a disease's row count reflects how often it occurs in the real world.
- 246945 rows, 773 diseases, 377 yes/no symptom columns. Downloaded with kagglehub to its cache outside this repo. Only the column names are stored in the repo (`data/kaggle_columns.json`, for an offline test); no rows.
- Distinct symptoms that ever occur for one disease (its list): at most 12, median 7.
- Dropped: urinary tract infection (910 rows), pharyngitis (19 rows).
- `other`: 20000 rows sampled (seed 0) from 241469 rows of 767 remaining diseases.

| Class | Rows |
|---|---|
| strep throat | 1210 |
| pneumonia | 1212 |
| cystitis | 1219 |
| acute sinusitis | 906 |
| other | 20000 |

Each condition's list (symptoms that occur at least once for it; no other symptom ever does), and the median share of its rows in which a listed symptom is on:

- strep throat (median 50.4%, range 48.5 to 52.7%): sore throat, cough, nasal congestion, difficulty in swallowing, vomiting, headache, ear pain, decreased appetite, fever, ache all over, chills, skin rash
- pneumonia (median 49.8%, range 48.5 to 52.0%): shortness of breath, sharp chest pain, sore throat, cough, nasal congestion, vomiting, wheezing, weakness, fever, difficulty breathing, chills, coryza
- cystitis (median 50.3%, range 47.2 to 52.4%): retention of urine, suprapubic pain, sharp abdominal pain, painful urination, involuntary urination, frequent urination, lower abdominal pain, blood in urine, back pain, pelvic pain, side pain, symptoms of bladder
- acute sinusitis (median 51.0%, range 47.5 to 65.8%): sore throat, cough, nasal congestion, facial pain, ear pain, frontal headache, fever, coughing up sputum, coryza, sinus congestion, painful sinuses

## Split

80/20 `GroupShuffleSplit` grouped by symptom set, seeds 0, 1, 2. Results are mean ± SD over the 3 seeds.

| Seed | Train rows | Test rows | Symptom sets in both halves |
|---|---|---|---|
| 0 | 19636 | 4911 | 0 |
| 1 | 19648 | 4899 | 0 |
| 2 | 19636 | 4911 | 0 |

## Models

| Model | Settings |
|---|---|
| majority class | scikit-learn `DummyClassifier(strategy="prior")` |
| naive Bayes | scikit-learn `BernoulliNB(fit_prior=False)` (uniform prior, alpha 1) |
| random forest | XGBoost forest mode: device=cuda, tree_method=hist, num_parallel_tree=100, n_estimators=1, learning_rate=1, subsample=0.63, colsample_bynode=0.1, max_depth=12, balanced sample weights |
| gradient boosting | XGBoost: device=cuda, tree_method=hist, n_estimators=1000, learning_rate=0.1, max_depth=6, early_stopping_rounds=20, balanced sample weights, early stopping on a grouped 20% of the train half; rounds used per seed: [160, 118, 136] |

Balanced weights and the uniform prior remove the dataset's row-count prior (how common each disease is).

Device: XGBoost 3.5.0 (CUDA build 13.3), booster config `device=cuda:0` after training, GPU NVIDIA GeForce RTX 4070 Laptop GPU. The script stops if any booster's config device is not cuda. Prediction runs on the CPU.

## A. Held-out rows (no pass mark)

| Model | Macro recall % | Macro precision % |
|---|---|---|
| majority class | 20.0 ± 0.0 | 16.2 ± 0.1 |
| naive Bayes | 97.3 ± 0.2 | 74.4 ± 0.4 |
| random forest | 96.6 ± 0.2 | 72.4 ± 0.7 |
| gradient boosting | 98.1 ± 0.3 | 88.5 ± 0.7 |

Precision depends on the size of the `other` sample (20000 rows): more `other` rows means more chances for false positives on the 4 conditions.

Per class, recall % / precision %:

| Model | strep throat | pneumonia | cystitis | acute sinusitis | other |
|---|---|---|---|---|---|
| majority class | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 81.2 |
| naive Bayes | 98.2 / 81.7 | 99.3 / 63.9 | 100.0 / 62.9 | 100.0 / 63.7 | 89.1 / 100.0 |
| random forest | 98.4 / 73.3 | 98.0 / 61.3 | 99.2 / 62.3 | 99.5 / 65.2 | 88.0 / 99.9 |
| gradient boosting | 98.3 / 89.9 | 98.2 / 81.6 | 99.0 / 83.3 | 98.6 / 87.9 | 96.3 / 99.8 |

## B. Our 10 notes (pass: at least 8 of 10 on every seed)

Flags from `data/note_flags.json`, frozen before training. Cellulitis notes n09, n10 skipped (not in the data).

| Model | Correct per seed | Result |
|---|---|---|
| majority class | 0 of 10, 0 of 10, 0 of 10 | fail |
| naive Bayes | 5 of 10, 5 of 10, 5 of 10 | fail |
| random forest | 5 of 10, 6 of 10, 5 of 10 | fail |
| gradient boosting | 5 of 10, 5 of 10, 5 of 10 | fail |

Per note: prediction (top probability) on seeds 0 / 1 / 2.

| Note | Expected | Flags | majority class | naive Bayes | random forest | gradient boosting |
|---|---|---|---|---|---|---|
| n01 | strep throat | sore throat, fever, swollen lymph nodes | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (0.48) / acute sinusitis (0.51) / acute sinusitis (0.48) | other (0.28) / other (0.29) / other (0.25) | other (0.82) / other (0.85) / other (0.81) |
| n02 | strep throat | sore throat, fever | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (0.49) / acute sinusitis (0.53) / acute sinusitis (0.49) | acute sinusitis (0.28) / acute sinusitis (0.28) / acute sinusitis (0.27) | acute sinusitis (0.44) / other (0.35) / acute sinusitis (0.44) |
| n03 | strep throat | sore throat, fever, swollen or red tonsils | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (0.55) / acute sinusitis (0.58) / acute sinusitis (0.55) | acute sinusitis (0.28) / acute sinusitis (0.28) / acute sinusitis (0.27) | acute sinusitis (0.44) / other (0.35) / acute sinusitis (0.44) |
| n04 | cystitis | painful urination, frequent urination, suprapubic pain | other (0.82) / other (0.81) / other (0.82) | cystitis (1.00) / cystitis (1.00) / cystitis (1.00) | cystitis (0.49) / cystitis (0.50) / cystitis (0.51) | cystitis (0.74) / cystitis (0.69) / cystitis (0.76) |
| n05 | cystitis | painful urination, frequent urination | other (0.82) / other (0.81) / other (0.82) | cystitis (0.98) / cystitis (0.98) / cystitis (0.98) | cystitis (0.42) / cystitis (0.43) / cystitis (0.41) | cystitis (0.71) / cystitis (0.70) / cystitis (0.69) |
| n06 | pneumonia | cough, coughing up sputum, fever, sharp chest pain | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (0.51) / acute sinusitis (0.54) / acute sinusitis (0.55) | acute sinusitis (0.29) / pneumonia (0.29) / acute sinusitis (0.32) | acute sinusitis (0.47) / other (0.64) / other (0.55) |
| n07 | pneumonia | cough, coughing up sputum, fever | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (1.00) / acute sinusitis (1.00) / acute sinusitis (1.00) | acute sinusitis (0.39) / acute sinusitis (0.41) / acute sinusitis (0.43) | acute sinusitis (0.97) / acute sinusitis (0.95) / acute sinusitis (0.96) |
| n08 | pneumonia | cough, fever, sharp chest pain | other (0.82) / other (0.81) / other (0.82) | pneumonia (0.97) / pneumonia (0.97) / pneumonia (0.97) | pneumonia (0.35) / pneumonia (0.36) / pneumonia (0.33) | pneumonia (0.83) / pneumonia (0.62) / pneumonia (0.79) |
| n11 | acute sinusitis | nasal congestion, coryza, facial pain | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (1.00) / acute sinusitis (1.00) / acute sinusitis (1.00) | acute sinusitis (0.46) / acute sinusitis (0.45) / acute sinusitis (0.45) | acute sinusitis (0.96) / acute sinusitis (0.82) / acute sinusitis (0.99) |
| n12 | acute sinusitis | nasal congestion, coryza, facial pain | other (0.82) / other (0.81) / other (0.82) | acute sinusitis (1.00) / acute sinusitis (1.00) / acute sinusitis (1.00) | acute sinusitis (0.46) / acute sinusitis (0.45) / acute sinusitis (0.45) | acute sinusitis (0.96) / acute sinusitis (0.82) / acute sinusitis (0.99) |

Off-topic probes p01-p03 have no symptoms, so each is an all-zero vector. Prediction per seed: majority class: other, other, other; naive Bayes: other, other, other; random forest: other, other, other; gradient boosting: other, other, other.

## C. One extra off-list symptom per held-out row (pass: macro recall drop at most 10 points on every seed)

The extra symptom is on one of the 4 conditions' lists for 8.7 ± 0.0% of held-out rows (6.2 ± 0.8% of the 4 conditions' rows). Most extra symptoms are unrelated to these conditions, so C does not test plausible confounding symptoms.

| Model | Macro recall % | With extra symptom % | Drop, points | Result |
|---|---|---|---|---|
| majority class | 20.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | pass |
| naive Bayes | 97.3 ± 0.2 | 97.3 ± 0.1 | 0.1 ± 0.2 | pass |
| random forest | 96.6 ± 0.2 | 96.4 ± 0.1 | 0.2 ± 0.1 | pass |
| gradient boosting | 98.1 ± 0.3 | 97.7 ± 0.2 | 0.4 ± 0.1 | pass |

## D. Against BM25 (pass: mean recall over the 4 conditions above BM25's on every seed)

All held-out rows of the 4 conditions, rendered as "Symptoms: a, b." and sent to `rag.retrieve`. Top chunk mapped back to the condition; abstain or cellulitis counts as wrong. The corpus uses clinical wording (dysuria, pleuritic chest pain, urinary frequency) while BM25 here gets the dataset's lay column names (painful urination, sharp chest pain, frequent urination); the wording differs, which disadvantages BM25. Recall %:

| Condition | BM25 | majority class | naive Bayes | random forest | gradient boosting |
|---|---|---|---|---|---|
| strep throat | 21.2 ± 1.8 | 0.0 ± 0.0 | 98.2 ± 0.9 | 98.4 ± 1.2 | 98.3 ± 0.5 |
| pneumonia | 0.0 ± 0.0 | 0.0 ± 0.0 | 99.3 ± 0.4 | 98.0 ± 0.7 | 98.2 ± 0.8 |
| cystitis | 61.7 ± 0.9 | 0.0 ± 0.0 | 100.0 ± 0.0 | 99.2 ± 0.7 | 99.0 ± 0.8 |
| acute sinusitis | 41.2 ± 1.5 | 0.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.0 | 98.6 ± 0.4 |
| mean of 4 | 31.0 ± 0.7 | 0.0 ± 0.0 | 99.4 ± 0.2 | 98.8 ± 0.3 | 98.5 ± 0.4 |
| result | | fail | pass | pass | pass |

## P(strep throat)

| Model | sore throat, fever | sore throat, fever, cough |
|---|---|---|
| majority class | 4.9 ± 0.0 | 4.9 ± 0.0 |
| naive Bayes | 21.5 ± 1.1 | 21.4 ± 1.0 |
| random forest | 19.4 ± 0.6 | 20.2 ± 0.8 |
| gradient boosting | 12.5 ± 5.6 | 10.9 ± 5.4 |

## Decision

| Model | B | C | D |
|---|---|---|---|
| majority class | fail | pass | fail |
| naive Bayes | fail | pass | pass |
| random forest | fail | pass | pass |
| gradient boosting | fail | pass | pass |

The random forest fails test B (passes C and D), so it is not used as the diagnostic agent. Models passing all three: none.
Naive Bayes macro recall is within 1 point of the forest's.
