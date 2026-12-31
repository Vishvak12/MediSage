"""Can a classifier trained on the Kaggle Disease-Symptom Dataset be MediSage's diagnostic agent?

Usage: python forest_check.py   (needs an NVIDIA GPU; writes results/forest_check.md)
Pass marks were fixed in the approved plan before the first run; the outcome is DECISIONS.md row 15.
Data stays in the kagglehub cache; the repo holds only its column names (data/kaggle_columns.json).
"""

import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.utils.class_weight import compute_sample_weight

DATA = Path(__file__).parent / "data"
DATASET = "dhivyeshrk/diseases-and-symptoms-dataset"
CSV = "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
LICENSE = "World Bank Dataset Terms of Use"  # label on the Kaggle page (api/v1/datasets/view)
CLASSES = ["strep throat", "pneumonia", "cystitis", "acute sinusitis", "other"]
EXCLUDE = ["urinary tract infection", "pharyngitis"]  # overlap our conditions, so dropped
CHUNK = {"strep-pharyngitis": "strep throat", "community-pneumonia": "pneumonia",
         "uncomplicated-cystitis": "cystitis", "bacterial-sinusitis": "acute sinusitis"}
N_OTHER, SEEDS = 20_000, (0, 1, 2)
# ponytail: leave two cores free so the laptop stays usable; caps XGBoost and numpy/BLAS threads
THREADS = max(1, os.cpu_count() - 2)
GPU = dict(device="cuda", tree_method="hist", n_jobs=THREADS)
RF = dict(GPU, num_parallel_tree=100, n_estimators=1, learning_rate=1,  # one round of 100 trees = a forest
          subsample=0.63,  # about the bootstrap share of distinct rows, 1 - 1/e
          colsample_bynode=0.1,  # about 38 of 377 columns per split, about twice the usual sqrt-sized pick (19)
          max_depth=12)  # deep trees as in a forest, capped to bound GPU memory
GB = dict(GPU, n_estimators=1000, learning_rate=0.1, max_depth=6,  # XGBoost's default depth, common learning rate
          early_stopping_rounds=20)  # 1000 is a ceiling; early stopping picks the real count


def split(X, seed):
    """80/20 split; every distinct symptom set lands on one side only."""
    groups = np.unique(X, axis=0, return_inverse=True)[1].ravel()
    return next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, groups=groups))


def add_extra(X, d, lists, rng):
    """Turn on one random symptom that is not on the row's own disease list (lists[d])."""
    r = rng.random(X.shape)
    r[lists[d]] = -1
    out = X.copy()
    out[np.arange(len(X)), r.argmax(1)] = 1
    return out


def need(ok, msg):
    if not ok:
        raise SystemExit(msg)


def load():
    import kagglehub
    text = (Path(kagglehub.dataset_download(DATASET)) / CSV).read_text(encoding="utf-8")
    head, body = text.split("\n", 1)
    cols = next(csv.reader([head]))[1:]
    need(cols == json.loads((DATA / "kaggle_columns.json").read_text()), "CSV header differs from data/kaggle_columns.json")
    names, rest = zip(*(line.split(",", 1) for line in body.splitlines()))
    # ponytail: byte-level parse, about 2 s against about 6 s for np.loadtxt. It works only because every
    # cell is one 0/1 digit (values on even bytes, commas on odd ones), which is checked here.
    raw = np.frombuffer(",".join(rest).encode(), np.uint8)
    need(len(raw) == len(names) * 2 * len(cols) - 1 and (raw[1::2] == ord(",")).all(), "a cell is not one digit")
    X = (raw[::2] - ord("0")).astype(np.int8).reshape(len(names), len(cols))
    need(X.max() <= 1, "a cell is not 0 or 1")
    return np.array(names), X, cols


def pct(xs):
    return f"{100 * np.mean(xs):.1f} ± {100 * np.std(xs):.1f}"


def main():
    import xgboost
    from threadpoolctl import threadpool_limits
    threadpool_limits(THREADS)
    need(xgboost.build_info()["USE_CUDA"], "xgboost build has no CUDA")
    import rag

    t0 = time.time()
    names, X_all, cols = load()
    diseases, d_all = np.unique(names, return_inverse=True)
    order = np.argsort(d_all, kind="stable")
    lists = np.maximum.reduceat(X_all[order], np.searchsorted(d_all[order], np.arange(len(diseases)))) > 0
    ours = np.searchsorted(diseases, CLASSES[:4])  # disease index of each of our 4 conditions
    on_ours = lists[ours].any(0)  # symptoms on any of our 4 conditions' lists
    others = np.flatnonzero(~np.isin(names, CLASSES[:4] + EXCLUDE))
    rows = np.concatenate([np.flatnonzero(np.isin(names, CLASSES[:4])),
                           np.sort(np.random.default_rng(0).choice(others, N_OTHER, replace=False))])
    X, d = X_all[rows], d_all[rows]
    y = np.array([CLASSES.index(n) if n in CLASSES else 4 for n in names[rows]])
    print(f"loaded {len(names)} rows, kept {len(rows)} in {time.time() - t0:.1f}s")

    col = {c: i for i, c in enumerate(cols)}
    flags = json.loads((DATA / "note_flags.json").read_text())
    expect = {n["id"]: CHUNK[n["expect"]] for n in map(json.loads, (DATA / "notes.jsonl").read_text().splitlines())
              if n["id"] in flags}

    def vec(symptoms):
        v = np.zeros((1, len(cols)), np.int8)
        v[0, [col[s] for s in symptoms]] = 1
        return v

    NOTES = np.vstack([vec(flags[n]) for n in flags])
    STREP = np.vstack([vec(["sore throat", "fever"]), vec(["sore throat", "fever", "cough"])])
    ZERO = np.zeros((1, len(cols)), np.int8)
    bm25_cache = {}

    def bm25(row):
        text = "Symptoms: " + ", ".join(cols[j] for j in np.flatnonzero(row)) + "."
        if text not in bm25_cache:
            hits = rag.retrieve(text)
            bm25_cache[text] = CLASSES.index(CHUNK[hits[0]["id"]]) if hits and hits[0]["id"] in CHUNK else -1
        return bm25_cache[text]

    R, device, splits, rounds, confound = {}, None, [], [], []
    for seed in SEEDS:
        t = time.time()
        tr, te = split(X, seed)
        shared = len({r.tobytes() for r in X[tr]} & {r.tobytes() for r in X[te]})
        splits.append((len(tr), len(te), shared))
        w = compute_sample_weight("balanced", y[tr])
        itr, iva = split(X[tr], seed)  # early-stopping split inside the train half only
        fitted = {"majority class": DummyClassifier(strategy="prior").fit(X[tr], y[tr]),
                  "naive Bayes": BernoulliNB(fit_prior=False).fit(X[tr], y[tr]),
                  "random forest": xgboost.XGBClassifier(**RF, random_state=seed).fit(X[tr], y[tr], sample_weight=w),
                  "gradient boosting": xgboost.XGBClassifier(**GB, random_state=seed).fit(
                      X[tr][itr], y[tr][itr], sample_weight=w[itr], eval_set=[(X[tr][iva], y[tr][iva])],
                      sample_weight_eval_set=[w[iva]], verbose=False)}
        for name in ("random forest", "gradient boosting"):
            m = fitted[name]
            # The real GPU guard: XGBoost's own CPU-fallback message is only a log line, so read the config.
            device = json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
            need(device.startswith("cuda"), f"{name} trained on {device}, not the GPU; stopping")
            m.get_booster().set_param({"device": "cpu"})  # trained on GPU; predict on CPU arrays without a device copy
        rounds.append(fitted["gradient boosting"].best_iteration + 1)
        print(f"seed {seed}: trained in {time.time() - t:.1f}s, boosting rounds {rounds[-1]}")

        t = time.time()
        Xp = add_extra(X[te], d[te], lists, np.random.default_rng(seed))
        hit = on_ours[(Xp - X[te]).argmax(1)]  # extra symptom is on one of our 4 conditions' lists
        confound.append((hit.mean(), hit[y[te] < 4].mean()))
        cond = np.flatnonzero(y[te] < 4)
        b = np.array([bm25(r) for r in X[te][cond]])
        R.setdefault("BM25", {}).setdefault("rec4", []).append([np.mean(b[y[te][cond] == k] == k) for k in range(4)])
        for name, m in fitted.items():
            r = R.setdefault(name, {})
            prec, rec, _, _ = precision_recall_fscore_support(y[te], m.predict(X[te]), labels=range(5),
                                                              average=None, zero_division=0)
            rec_p = precision_recall_fscore_support(y[te], m.predict(Xp), labels=range(5), average=None, zero_division=0)[1]
            pn = m.predict_proba(NOTES)
            for k, v in dict(rec=rec, prec=prec, drop=rec.mean() - rec_p.mean(), rec_p=rec_p,
                             note_pred=pn.argmax(1), note_p=pn.max(1), probe=m.predict(ZERO)[0],
                             strep=m.predict_proba(STREP)[:, 0]).items():
                r.setdefault(k, []).append(v)
            r.setdefault("right", []).append(sum(CLASSES[k] == expect[n] for k, n in zip(pn.argmax(1), flags)))
        print(f"seed {seed}: evaluated in {time.time() - t:.1f}s")

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    models = [m for m in R if m != "BM25"]
    bm = np.array(R["BM25"]["rec4"])
    for m in models:
        r = R[m]
        r["B"] = min(r["right"]) >= 8
        r["C"] = max(r["drop"]) <= 0.10
        r["D"] = all(np.mean(x[:4]) > np.mean(bx) for x, bx in zip(r["rec"], bm))
    yes = lambda ok: "pass" if ok else "fail"
    macro = lambda m, key="rec": [x.mean() for x in R[m][key]]
    confound = np.array(confound)

    L = ["# Diagnostic model check", "",
         "Written by `forest_check.py`. Pass marks were fixed in the plan before the first run. "
         "Synthetic data, not for patient care."]

    L += ["", "## Data", "",
          f"- Kaggle \"Disease-Symptom Dataset\" (`{DATASET}`), file `{CSV}`. License label on Kaggle: \"{LICENSE}\". "
          "The Kaggle page says the rows were artificially generated, and that a disease's row count reflects how "
          "often it occurs in the real world.",
          f"- {len(names)} rows, {len(diseases)} diseases, {len(cols)} yes/no symptom columns. Downloaded with kagglehub "
          "to its cache outside this repo. Only the column names are stored in the repo "
          "(`data/kaggle_columns.json`, for an offline test); no rows.",
          f"- Distinct symptoms that ever occur for one disease (its list): at most {lists.sum(1).max()}, "
          f"median {np.median(lists.sum(1)):g}.",
          "- Dropped: " + ", ".join(f"{e} ({(names == e).sum()} rows)" for e in EXCLUDE) + ".",
          f"- `other`: {N_OTHER} rows sampled (seed 0) from {len(others)} rows of "
          f"{len(np.unique(names[others]))} remaining diseases.",
          "", "| Class | Rows |", "|---|---|"]
    L += [f"| {c} | {(y == k).sum()} |" for k, c in enumerate(CLASSES)]
    L += ["", "Each condition's list (symptoms that occur at least once for it; no other symptom ever does), "
          "and the median share of its rows in which a listed symptom is on:", ""]
    for c, i in zip(CLASSES[:4], ours):
        on = lists[i]
        rate = X_all[names == c][:, on].mean(0)
        L.append(f"- {c} (median {100 * np.median(rate):.1f}%, range {100 * rate.min():.1f} to {100 * rate.max():.1f}%): "
                 + ", ".join(cols[j] for j in np.flatnonzero(on)))

    L += ["", "## Split", "",
          "80/20 `GroupShuffleSplit` grouped by symptom set, seeds 0, 1, 2. Results are mean ± SD over the 3 seeds.", "",
          "| Seed | Train rows | Test rows | Symptom sets in both halves |", "|---|---|---|---|"]
    L += [f"| {s} | {a} | {b} | {c} |" for s, (a, b, c) in zip(SEEDS, splits)]

    settings = lambda p: ", ".join(f"{k}={v}" for k, v in p.items() if k != "n_jobs")
    L += ["", "## Models", "",
          "| Model | Settings |", "|---|---|",
          "| majority class | scikit-learn `DummyClassifier(strategy=\"prior\")` |",
          "| naive Bayes | scikit-learn `BernoulliNB(fit_prior=False)` (uniform prior, alpha 1) |",
          f"| random forest | XGBoost forest mode: {settings(RF)}, balanced sample weights |",
          f"| gradient boosting | XGBoost: {settings(GB)}, balanced sample weights, early stopping on a grouped 20% "
          f"of the train half; rounds used per seed: {rounds} |",
          "", "Balanced weights and the uniform prior remove the dataset's row-count prior (how common each disease is).",
          "", f"Device: XGBoost {xgboost.__version__} (CUDA build {'.'.join(map(str, xgboost.build_info()['CUDA_VERSION']))}), "
          f"booster config `device={device}` after training, GPU {gpu}. The script stops if any booster's config "
          "device is not cuda. Prediction runs on the CPU."]

    L += ["", "## A. Held-out rows (no pass mark)", "",
          "| Model | Macro recall % | Macro precision % |", "|---|---|---|"]
    L += [f"| {m} | {pct(macro(m))} | {pct(macro(m, 'prec'))} |" for m in models]
    L += ["", f"Precision depends on the size of the `other` sample ({N_OTHER} rows): more `other` rows "
          "means more chances for false positives on the 4 conditions.",
          "", "Per class, recall % / precision %:", "",
          "| Model | " + " | ".join(CLASSES) + " |", "|---" * 6 + "|"]
    L += [f"| {m} | " + " | ".join(f"{100 * np.mean(R[m]['rec'], 0)[k]:.1f} / {100 * np.mean(R[m]['prec'], 0)[k]:.1f}"
                                   for k in range(5)) + " |" for m in models]

    L += ["", "## B. Our 10 notes (pass: at least 8 of 10 on every seed)", "",
          "Flags from `data/note_flags.json`, frozen before training. Cellulitis notes n09, n10 skipped (not in the data).", "",
          "| Model | Correct per seed | Result |", "|---|---|---|"]
    L += [f"| {m} | {', '.join(f'{x} of 10' for x in R[m]['right'])} | {yes(R[m]['B'])} |" for m in models]
    L += ["", "Per note: prediction (top probability) on seeds 0 / 1 / 2.", "",
          "| Note | Expected | Flags | " + " | ".join(models) + " |", "|---" * (3 + len(models)) + "|"]
    for i, n in enumerate(flags):
        cells = [" / ".join(f"{CLASSES[s[i]]} ({q[i]:.2f})" for s, q in zip(R[m]["note_pred"], R[m]["note_p"]))
                 for m in models]
        L.append(f"| {n} | {expect[n]} | {', '.join(flags[n])} | " + " | ".join(cells) + " |")
    L += ["", "Off-topic probes p01-p03 have no symptoms, so each is an all-zero vector. Prediction per seed: "
          + "; ".join(f"{m}: {', '.join(CLASSES[x] for x in R[m]['probe'])}" for m in models) + "."]

    L += ["", "## C. One extra off-list symptom per held-out row (pass: macro recall drop at most 10 points on every seed)", "",
          f"The extra symptom is on one of the 4 conditions' lists for {pct(confound[:, 0])}% of held-out rows "
          f"({pct(confound[:, 1])}% of the 4 conditions' rows). Most extra symptoms are unrelated to these conditions, "
          "so C does not test plausible confounding symptoms.", "",
          "| Model | Macro recall % | With extra symptom % | Drop, points | Result |", "|---|---|---|---|---|"]
    L += [f"| {m} | {pct(macro(m))} | {pct(macro(m, 'rec_p'))} | {pct(R[m]['drop'])} | {yes(R[m]['C'])} |" for m in models]

    L += ["", "## D. Against BM25 (pass: mean recall over the 4 conditions above BM25's on every seed)", "",
          "All held-out rows of the 4 conditions, rendered as \"Symptoms: a, b.\" and sent to `rag.retrieve`. "
          "Top chunk mapped back to the condition; abstain or cellulitis counts as wrong. The corpus uses clinical "
          "wording (dysuria, pleuritic chest pain, urinary frequency) while BM25 here gets the dataset's lay "
          "column names (painful urination, sharp chest pain, frequent urination); the wording differs, which disadvantages BM25. Recall %:", "",
          "| Condition | BM25 | " + " | ".join(models) + " |", "|---" * (2 + len(models)) + "|"]
    L += [f"| {CLASSES[k]} | {pct(bm[:, k])} | " + " | ".join(pct([x[k] for x in R[m]['rec']]) for m in models) + " |"
          for k in range(4)]
    L += [f"| mean of 4 | {pct(bm.mean(1))} | " + " | ".join(pct([x[:4].mean() for x in R[m]['rec']]) for m in models) + " |",
          "| result | | " + " | ".join(yes(R[m]["D"]) for m in models) + " |"]

    L += ["", "## P(strep throat)", "",
          "| Model | sore throat, fever | sore throat, fever, cough |", "|---|---|---|"]
    L += [f"| {m} | {pct([s[0] for s in R[m]['strep']])} | {pct([s[1] for s in R[m]['strep']])} |" for m in models]

    ok = [m for m in models if R[m]["B"] and R[m]["C"] and R[m]["D"]]
    nb_close = abs(np.mean(macro("naive Bayes")) - np.mean(macro("random forest"))) <= 0.01
    L += ["", "## Decision", "", "| Model | B | C | D |", "|---|---|---|---|"]
    L += [f"| {m} | {yes(R[m]['B'])} | {yes(R[m]['C'])} | {yes(R[m]['D'])} |" for m in models]
    L.append("")
    if "random forest" in ok:
        pick = "naive Bayes" if nb_close and "naive Bayes" in ok else "random forest"
        L.append(f"The random forest passes B, C and D. Use {pick} as the diagnostic model (separate plan).")
    else:
        failed = [t for t in "BCD" if not R["random forest"][t]]
        passed = [t for t in "BCD" if R["random forest"][t]]
        L.append(f"The random forest fails test {' and '.join(failed)}"
                 + (f" (passes {' and '.join(passed)})" if passed else "")
                 + f", so it is not used as the diagnostic agent. Models passing all three: {', '.join(ok) or 'none'}.")
    L.append(f"Naive Bayes macro recall is {'within' if nb_close else 'not within'} 1 point of the forest's.")

    Path("results").mkdir(exist_ok=True)
    Path("results/forest_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
