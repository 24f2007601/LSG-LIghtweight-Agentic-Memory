"""
revision.py — Leakage-safe revised evaluation pipeline (P0/P1 fixes).

One script regenerates every number in the revised paper from one
prediction set:
  * source splits: Bitext train 1200 / calibration 400 / source-test 400
  * target splits: PersonaChat pool 200 (target adaptation/calibration only)
                   / test 1800 (untouched until evaluation)
  * stacking meta-learner trained on OUT-OF-FOLD base probabilities only
  * a single post-hoc calibration stage (none / Platt / isotonic /
    temperature), fit on the source calibration split (or, as a labelled
    variant, on the 200-turn target pool), never on the test split
  * real baselines only (no simulated SLM gates): always-store anchor,
    random-at-prevalence anchor, cosine novelty gate, TF-IDF+LR,
    SBERT+LR, each base learner solo, stacked LSG, multi-turn LSG
  * ablations (K, gamma, pooling form, metadata block + per-feature)
  * CORAL domain adaptation with unlabeled target samples
  * end-to-end batch=1 latency (encoder + metadata + classifier) and
    exact-scan vs FAISS-HNSW latency scaling
  * bootstrap CIs + paired bootstrap differences
Outputs (results2/revision/): revision_results.json,
revision_predictions.npz, tables/*.tex, figures built by make_figures().
"""
import warnings
warnings.filterwarnings("ignore")

import json
import os
import platform
import time

import numpy as np
import pandas as pd

SEED = 42
RESULTS_DIR = os.path.join("results2", "revision")
TABLES_DIR = os.path.join("paper_v2", "paper", "tables")
FIG_DIR = os.path.join("paper_v2", "paper", "figures")

# --------------------------------------------------------------------------
# Metrics (one shared implementation for every model/table/figure)
# --------------------------------------------------------------------------

def ece_bins(y, p, n_bins=10):
    """Return (ece, bin_mean_conf, bin_acc, bin_count) over equal-width bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    confs, accs, counts = [], [], []
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        counts.append(int(m.sum()))
        if m.any():
            c, a = float(p[m].mean()), float(y[m].mean())
            confs.append(c); accs.append(a)
            ece += m.mean() * abs(a - c)
        else:
            confs.append(np.nan); accs.append(np.nan)
    return float(ece), np.array(confs), np.array(accs), np.array(counts)


def _f1(p, r):
    return 2 * p * r / (p + r + 1e-9)


def metric_bundle(y, p, threshold=0.5):
    """Full metric set for one (y_true, probs) pair at a fixed threshold."""
    from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                                 brier_score_loss, log_loss, matthews_corrcoef,
                                 precision_recall_curve, precision_recall_fscore_support,
                                 roc_auc_score)
    y = np.asarray(y); p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y, pred, pos_label=1, average="binary", zero_division=0)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    pr_prec, pr_rec, _ = precision_recall_curve(y, p)
    out = {
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "write_rate": float(pred.mean()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "prevalence": float(y.mean()),
        "auprc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "ece": ece_bins(y, p)[0],
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)) if pred.sum() and pred.sum() < len(p) else 0.0,
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "f1_at_r85": float(_f1(pr_prec[np.argmin(np.abs(pr_rec - 0.85))],
                               pr_rec[np.argmin(np.abs(pr_rec - 0.85))])),
        "f1_at_p70": float(_f1(pr_prec[np.argmin(np.abs(pr_prec - 0.70))],
                               pr_rec[np.argmin(np.abs(pr_prec - 0.70))])),
    }
    # cost-sensitive utility per 1,000 turns: +1 per TP, -c_fp per FP, -c_fn per FN
    for ratio in (1, 2, 5, 10):
        out[f"utility_cfn{ratio}"] = float((tp - fp - ratio * fn) / len(y) * 1000)
    return out


def best_fbeta_threshold(y, p, beta=2.0):
    """Threshold maximising F_beta on a *validation* split (never test)."""
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y, p)
    b2 = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec + 1e-9)
    return float(thr[max(0, np.argmax(b2[:-1]))]) if len(thr) else 0.5


def bootstrap_auprc_ci(y, p, n=1000, seed=SEED):
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); idx0 = np.arange(len(y)); stats = []
    for _ in range(n):
        idx = rng.choice(idx0, len(idx0), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        stats.append(average_precision_score(y[idx], p[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, pa, pb, n=1000, seed=SEED):
    """Paired bootstrap CI for AUPRC(a) - AUPRC(b) on shared resamples."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); idx0 = np.arange(len(y)); diffs = []
    for _ in range(n):
        idx = rng.choice(idx0, len(idx0), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(average_precision_score(y[idx], pa[idx])
                     - average_precision_score(y[idx], pb[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def timer_median(fn, warmup=20, reps=200):
    """Median/p95 wall-clock ms for a callable, batch=1 streaming setting."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 95))


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------

def pooled_embeddings(emb, domains, K=2, gamma=0.5):
    """Normalised recency-weighted pooling over preceding rows of same domain.

    Row order is the dataset construction order (dialogue-adjacent for
    PersonaChat personas/utterances, instruction/response-adjacent for
    Bitext); there is no conversation id in either source dataset, so this
    is a row-order proxy and is ablated rather than assumed (see paper).
    """
    n, d = emb.shape
    out = np.zeros_like(emb)
    for i in range(n):
        idx = [i]
        j = i - 1
        while j >= 0 and len(idx) <= K and domains[j] == domains[i]:
            idx.append(j); j -= 1
        w = np.array([gamma ** k for k in range(len(idx))], dtype=np.float64)
        w /= w.sum()
        out[i] = (emb[idx] * w[:, None]).sum(axis=0)
    return out.astype(np.float32)


def concatdiff_embeddings(emb, domains):
    """[emb_t || emb_{t-1} || emb_t - emb_{t-1}] (zeros if no predecessor)."""
    n, d = emb.shape
    prev = np.zeros_like(emb)
    same = np.zeros(n, bool)
    same[1:] = domains[1:] == domains[:-1]
    prev[1:] = emb[:-1]
    prev[~same] = 0.0
    return np.hstack([emb, prev, emb - prev]).astype(np.float32)


# --------------------------------------------------------------------------
# Leakage-safe stacked ensemble + single calibration stage
# --------------------------------------------------------------------------

def make_bases():
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    lr = Pipeline([("sc", StandardScaler()),
                   ("clf", LogisticRegression(C=0.5, max_iter=2000,
                                              class_weight="balanced"))])
    xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                        eval_metric="logloss", tree_method="hist", device="cpu",
                        nthread=1, verbosity=0, random_state=SEED)
    mlp = Pipeline([("sc", StandardScaler()),
                    ("clf", MLPClassifier(hidden_layer_sizes=(256, 64),
                                          max_iter=400, alpha=1e-3,
                                          early_stopping=True,
                                          validation_fraction=0.1,
                                          random_state=SEED))])
    return {"lr": lr, "xgb": xgb, "mlp": mlp}


class LeakageSafeStack:
    """Bases -> OOF probs -> meta-LR. Calibration is a separate, later stage."""

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        self.bases = make_bases()
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        oof = np.zeros((len(y), 3))
        for tr, va in skf.split(X, y):
            for k, name in enumerate(self.bases):
                m = clone(self.bases[name]).fit(X[tr], y[tr])
                oof[va, k] = m.predict_proba(X[va])[:, 1]
        self.meta = LogisticRegression(C=1.0, max_iter=500).fit(oof, y)
        for name in self.bases:  # refit bases on all training data
            self.bases[name] = clone(self.bases[name]).fit(X, y)
        return self

    def base_proba(self, X):
        return np.column_stack([self.bases[n].predict_proba(X)[:, 1]
                                for n in ("lr", "xgb", "mlp")])

    def predict_proba(self, X):
        return self.meta.predict_proba(self.base_proba(X))[:, 1]


class Calibrator:
    """Single post-hoc calibrator: none | platt | isotonic | temperature."""

    def fit(self, p, y, method="platt"):
        from scipy.optimize import minimize_scalar
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        self.method = method
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        if method == "platt":
            self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
        elif method == "isotonic":
            self.iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        elif method == "temperature":
            def nll(T):
                q = 1 / (1 + np.exp(-z / T))
                q = np.clip(q, 1e-9, 1 - 1e-9)
                return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
            self.T = float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)
        return self

    def predict(self, p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        if self.method == "none":
            return p
        if self.method == "platt":
            z = np.log(p / (1 - p)).reshape(-1, 1)
            return self.lr.predict_proba(z)[:, 1]
        if self.method == "isotonic":
            return self.iso.predict(p)
        z = np.log(p / (1 - p))
        return 1 / (1 + np.exp(-z / self.T))


# --------------------------------------------------------------------------
# CORAL adaptation (replaces the untested affine section)
# --------------------------------------------------------------------------

def coral_transform(Xs, Xt, eps_frac=0.1):
    """Whiten source covariance, recolour with (shrunk) target covariance."""
    d = Xs.shape[1]
    def cov(X):
        C = np.cov(X.T) + eps_frac * np.eye(d)
        return C
    def msqrt(C, inv=False):
        w, V = np.linalg.eigh(C)
        w = np.clip(w, 1e-8, None)
        return V @ np.diag(w ** (-0.5 if inv else 0.5)) @ V.T
    Cs, Ct = cov(Xs), cov(Xt)
    A = msqrt(Cs, inv=True) @ msqrt(Ct)
    return (Xs - Xs.mean(0)) @ A + Xt.mean(0)


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def build_splits(y, domains):
    from sklearn.model_selection import train_test_split
    src = np.where(domains == "taskoriented")[0]
    pc = np.where(domains == "personachat")[0]
    tr, rest = train_test_split(src, test_size=800, random_state=SEED, stratify=y[src])
    cal, src_te = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=y[rest])
    pool, te = train_test_split(pc, train_size=200, random_state=SEED, stratify=y[pc])
    return {"src_tr": tr, "src_cal": cal, "src_te": src_te,
            "pc_pool": pool, "pc_te": te}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    from sklearn.metrics import cohen_kappa_score

    from lsg.data import extract_metadata_features, load_personachat, load_taskoriented
    from lsg.embeddings import encode

    print("Loading datasets (cached)...")
    df_src = load_taskoriented()
    df_pc = load_personachat()
    df = pd.concat([df_src, df_pc], ignore_index=True)
    texts = df["text"].tolist()
    y = df["gold_label"].values.astype(int)          # silver labels (see paper)
    y_stage1 = df["label"].values.astype(int)        # regex stage-1 labels
    domains = df["domain"].values
    meta = extract_metadata_features(texts, df["role"].tolist())

    kappa_all = float(cohen_kappa_score(y_stage1, y))
    lab_info = {
        "kappa_stage1_vs_silver": kappa_all,
        "changed_frac": float(np.mean(y_stage1 != y)),
        "per_domain": {},
    }
    for dom in ("taskoriented", "personachat"):
        m = domains == dom
        lab_info["per_domain"][dom] = {
            "kappa": float(cohen_kappa_score(y_stage1[m], y[m])),
            "changed_frac": float(np.mean(y_stage1[m] != y[m])),
            "prevalence_stage1": float(y_stage1[m].mean()),
            "prevalence_silver": float(y[m].mean()),
            "n": int(m.sum()),
        }
    print("Label provenance:", json.dumps(lab_info, indent=1))

    print("Encoding (disk-cached)...")
    emb = encode(texts).astype(np.float32)
    sp = build_splits(y, domains)
    tr, cal, ste, pool, te = sp["src_tr"], sp["src_cal"], sp["src_te"], sp["pc_pool"], sp["pc_te"]
    y_te, y_ste = y[te], y[ste]
    print(f"split sizes train={len(tr)} cal={len(cal)} src_test={len(ste)} "
          f"pool={len(pool)} target_test={len(te)} prevalence_test={y_te.mean():.4f}")

    def feats(idx, emb_mat, with_meta=True, drop_meta=None):
        X = emb_mat[idx]
        if with_meta:
            M = meta[idx].copy()
            if drop_meta is not None:
                M = np.delete(M, drop_meta, axis=1)
            X = np.hstack([X, M]).astype(np.float32)
        return X

    preds_target, preds_source, results = {}, {}, {}

    def record(name, p_te, p_ste=None, latency_ms=None):
        thr = best_fbeta_threshold(y[cal], p_cal[name]) if name in p_cal else 0.5
        m = metric_bundle(y_te, p_te, threshold=thr)
        m["threshold_val_f2"] = thr
        m["metrics_at_0.5"] = metric_bundle(y_te, p_te, threshold=0.5)
        if latency_ms is not None:
            m["latency_ms"] = latency_ms
        lo, hi = bootstrap_auprc_ci(y_te, p_te)
        m["auprc_ci95"] = [lo, hi]
        results[name] = m
        preds_target[name] = np.asarray(p_te)
        if p_ste is not None:
            preds_source[name] = np.asarray(p_ste)
        print(f"{name:38s} AUPRC={m['auprc']:.3f} [{lo:.3f},{hi:.3f}] "
              f"P={m['precision']:.3f} R={m['recall']:.3f} WR={m['write_rate']:.3f} "
              f"ECE={m['ece']:.3f} MCC={m['mcc']:.3f}")
        return m

    p_cal = {}

    # ---- anchors -----------------------------------------------------------
    prev = float(y_te.mean())
    p_const = np.full(len(y_te), prev)
    p_cal["Random (prevalence)"] = np.full(len(cal), float(y[cal].mean()))
    record("Random (prevalence)", p_const, np.full(len(ste), prev))

    # ---- cosine novelty gate (exact scan, streaming) -----------------------
    from lsg.baseline import StatisticalGate
    gate = StatisticalGate()
    # fit-free: run streaming over source-cal-ordered concatenation then test
    p_te_cos = gate.predict_proba(emb[te])
    p_cal["Cosine novelty gate"] = gate.predict_proba(emb[cal])
    record("Cosine novelty gate", p_te_cos, gate.predict_proba(emb[ste]))

    # ---- TF-IDF + LR ---------------------------------------------------------
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    vec = Pipeline([("tf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                           sublinear_tf=True)),
                    ("clf", LogisticRegression(C=1.0, max_iter=2000,
                                               class_weight="balanced"))])
    vec.fit([texts[i] for i in tr], y[tr])
    p_cal["TF-IDF + LR"] = vec.predict_proba([texts[i] for i in cal])[:, 1]
    record("TF-IDF + LR", vec.predict_proba([texts[i] for i in te])[:, 1],
           vec.predict_proba([texts[i] for i in ste])[:, 1])

    # ---- solo base learners (single-turn + metadata) ------------------------
    Xtr, Xte, Xste, Xcal = (feats(tr, emb), feats(te, emb),
                            feats(ste, emb), feats(cal, emb))
    bases = make_bases()
    solo_names = {"LR solo": "lr", "XGB solo": "xgb", "MLP solo": "mlp"}
    for disp, key in solo_names.items():
        m = bases[key].fit(Xtr, y[tr])
        p_cal[disp] = m.predict_proba(Xcal)[:, 1]
        record(disp, m.predict_proba(Xte)[:, 1], m.predict_proba(Xste)[:, 1])

    # ---- stacked LSG (single-turn + metadata), uncalibrated ----------------
    print("Training leakage-safe stack (single-turn + metadata)...")
    stack = LeakageSafeStack().fit(Xtr, y[tr])
    raw_te = stack.predict_proba(Xte); raw_ste = stack.predict_proba(Xste)
    raw_cal = stack.predict_proba(Xcal); raw_pool = stack.predict_proba(feats(pool, emb))
    p_cal["LSG stacked (uncalib.)"] = raw_cal
    record("LSG stacked (uncalib.)", raw_te, raw_ste)

    # ---- calibration variants (fit on source-cal; one on target pool) -----
    calib_rows = []
    calib_models = {}
    for method, fit_p, fit_y, fit_on, tag in [
            ("none", raw_cal, y[cal], "source-cal", "none"),
            ("platt", raw_cal, y[cal], "source-cal", "Platt (source-cal)"),
            ("isotonic", raw_cal, y[cal], "source-cal", "Isotonic (source-cal)"),
            ("temperature", raw_cal, y[cal], "source-cal", "Temperature (source-cal)"),
            ("platt", raw_pool, y[pool], "target-pool(200)", "Platt (target-pool)")]:
        c = Calibrator().fit(fit_p, fit_y, method)
        calib_models[tag] = c
        for split, yy, pp in (("source-test", y_ste, raw_ste), ("target-test", y_te, raw_te)):
            mb = metric_bundle(yy, c.predict(pp), threshold=0.5)
            calib_rows.append({"model": tag, "method": method, "fit_on": fit_on,
                               "split": split, "ece": mb["ece"], "brier": mb["brier"],
                               "log_loss": mb["log_loss"], "auprc": mb["auprc"]})
        if tag.startswith("Platt (source"):
            p_cal["LSG + Platt (source-cal)"] = c.predict(raw_cal)
            thr = best_fbeta_threshold(y[cal], p_cal["LSG + Platt (source-cal)"])
            m = metric_bundle(y_te, c.predict(raw_te), threshold=thr)
            m["threshold_val_f2"] = thr
            m["metrics_at_0.5"] = metric_bundle(y_te, c.predict(raw_te), 0.5)
            lo, hi = bootstrap_auprc_ci(y_te, c.predict(raw_te)); m["auprc_ci95"] = [lo, hi]
            results["LSG + Platt (source-cal)"] = m
            preds_target["LSG + Platt (source-cal)"] = c.predict(raw_te)
            preds_source["LSG + Platt (source-cal)"] = c.predict(raw_ste)
            print(f"MAIN calibrated row: AUPRC={m['auprc']:.3f} ECE={m['ece']:.3f}")

    # ---- multi-turn pooled LSG (K=2, gamma=0.5, normalised) ---------------
    print("Training multi-turn pooled stack...")
    emb_pool = pooled_embeddings(emb, domains, K=2, gamma=0.5)
    stack_mt = LeakageSafeStack().fit(feats(tr, emb_pool), y[tr])
    p_cal["LSG multi-turn (K=2)"] = stack_mt.predict_proba(feats(cal, emb_pool))
    record("LSG multi-turn (K=2)", stack_mt.predict_proba(feats(te, emb_pool)),
           stack_mt.predict_proba(feats(ste, emb_pool)))

    # ---- paired differences -------------------------------------------------
    paired = {}
    ref = preds_target["LSG stacked (uncalib.)"]
    for other in ["TF-IDF + LR", "Cosine novelty gate", "LR solo", "XGB solo", "MLP solo"]:
        d, lo, hi = paired_bootstrap_diff(y_te, ref, preds_target[other])
        paired[other] = {"mean_diff_lsg_minus_other": d, "ci95": [lo, hi]}
        print(f"paired AUPRC LSG - {other}: {d:+.3f} [{lo:+.3f},{hi:+.3f}]")
    d, lo, hi = paired_bootstrap_diff(y_te, preds_target["LSG multi-turn (K=2)"], ref)
    paired["LSG multi-turn (K=2) minus single-turn"] = {
        "mean_diff": d, "ci95": [lo, hi]}
    print(f"paired AUPRC multi-turn - single: {d:+.3f} [{lo:+.3f},{hi:+.3f}]")

    # ---- ablations (LR-only unless stated; AUPRC on target test) ------------
    print("Running ablations (LR-only)...")
    from sklearn.base import clone
    abl = []
    def lr_eval(name, Xtr_a, Xte_a, Xcal_a=None):
        m = make_bases()["lr"].fit(Xtr_a, y[tr])
        p = m.predict_proba(Xte_a)[:, 1]
        mb = metric_bundle(y_te, p, threshold=0.5)
        abl.append({"config": name, "auprc": mb["auprc"], "roc_auc": mb["roc_auc"],
                    "ece": mb["ece"], "f1_at_r85": mb["f1_at_r85"]})
        print(f"ablation {name:42s} AUPRC={mb['auprc']:.3f} ECE={mb['ece']:.3f}")
        return p

    for K in (0, 1, 2, 4):
        E = emb if K == 0 else pooled_embeddings(emb, domains, K=K, gamma=0.5)
        lr_eval(f"pooled K={K} gamma=0.5 +meta", feats(tr, E), feats(te, E))
    for g in (0.5, 0.7, 0.9, 1.0):
        E = pooled_embeddings(emb, domains, K=2, gamma=g)
        lr_eval(f"pooled K=2 gamma={g} +meta", feats(tr, E), feats(te, E))
    Ecd = concatdiff_embeddings(emb, domains)
    lr_eval("concat+diff [t||t-1||t-(t-1)] +meta", feats(tr, Ecd), feats(te, Ecd))
    lr_eval("current-turn only, NO metadata", feats(tr, emb, with_meta=False),
            feats(te, emb, with_meta=False))
    meta_names = ["role", "len", "is_question", "pronouns", "has_entity"]
    for j, mn in enumerate(meta_names):
        lr_eval(f"metadata minus {mn}", feats(tr, emb, drop_meta=j), feats(te, emb, drop_meta=j))
    # stacking on/off is in main table (LR solo vs LSG stacked)

    # ---- CORAL adaptation (LR, unlabeled target samples from pool) ----------
    print("Running CORAL adaptation sweep...")
    from sklearn.preprocessing import StandardScaler
    coral_rows = []
    Xtr_f, Xte_f = feats(tr, emb), feats(te, emb)
    sc = StandardScaler().fit(Xtr_f)
    Str, Ste = sc.transform(Xtr_f), sc.transform(Xte_f)
    pool_f = [feats(np.array([i]), emb)[0] for i in pool]
    rng_pool = np.random.default_rng(SEED)
    pool_perm = rng_pool.permutation(len(pool))
    for n_tgt in (0, 25, 50, 100, 200):
        if n_tgt == 0:
            Xtr_a = Str
        else:
            Xt = sc.transform(np.array(pool_f)[pool_perm[:n_tgt]])
            Xtr_a = coral_transform(Str, Xt)
        m = make_bases()["lr"].fit(Xtr_a, y[tr])
        mb = metric_bundle(y_te, m.predict_proba(Ste)[:, 1], threshold=0.5)
        coral_rows.append({"n_target_unlabeled": n_tgt, "auprc": mb["auprc"],
                           "roc_auc": mb["roc_auc"], "ece": mb["ece"]})
        print(f"CORAL N={n_tgt:3d} AUPRC={mb['auprc']:.3f} ECE={mb['ece']:.3f}")

    # ---- latency: end-to-end batch=1 -----------------------------------------
    print("Measuring end-to-end latency (batch=1)...")
    import torch
    torch.set_num_threads(1)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    te_texts = [texts[i] for i in te]
    sample = te_texts[:300]
    bins = np.random.default_rng(0)
    med_enc, p95_enc = timer_median(
        lambda: enc.encode(sample[bins.integers(0, len(sample))], batch_size=1,
                           show_progress_bar=False, convert_to_numpy=True),
        warmup=20, reps=200)
    med_meta, p95_meta = timer_median(
        lambda: extract_metadata_features([sample[bins.integers(0, len(sample))]]),
        warmup=20, reps=200)
    Xte_f = feats(te[:300], emb)
    med_clf, p95_clf = timer_median(
        lambda: stack.predict_proba(Xte_f[bins.integers(0, len(Xte_f))].reshape(1, -1)),
        warmup=20, reps=200)
    # TF-IDF+LR end-to-end classifier stage (tokenisation included)
    med_tf, p95_tf = timer_median(
        lambda: vec.predict_proba([sample[bins.integers(0, len(sample))]])[:, 1],
        warmup=10, reps=100)
    e2e = {"encoder_ms_median": med_enc, "encoder_ms_p95": p95_enc,
           "metadata_ms_median": med_meta, "metadata_ms_p95": p95_meta,
           "lsg_classifier_ms_median": med_clf, "lsg_classifier_ms_p95": p95_clf,
           "lsg_e2e_ms_median": med_enc + med_meta + med_clf,
           "lsg_e2e_ms_p95": p95_enc + p95_meta + p95_clf,
           "tfidf_lr_clf_ms_median": med_tf, "tfidf_lr_clf_ms_p95": p95_tf}
    print("E2E latency:", json.dumps(e2e, indent=1))
    results["LSG stacked (uncalib.)"]["latency_ms"] = e2e["lsg_e2e_ms_median"]
    results["LSG stacked (uncalib.)"]["latency_detail"] = e2e
    results["LSG multi-turn (K=2)"]["latency_ms"] = e2e["lsg_e2e_ms_median"]
    results["TF-IDF + LR"]["latency_ms"] = med_tf

    # ---- latency scaling: exact scan vs FAISS HNSW ---------------------------
    print("Measuring store-size scaling (exact vs HNSW)...")
    import faiss
    rng = np.random.default_rng(SEED)
    dim = emb.shape[1]
    scaling = []
    for N in (10, 100, 500, 1000, 1800, 10000):
        store = rng.normal(size=(N, dim)).astype(np.float32)
        store /= np.linalg.norm(store, axis=1, keepdims=True)
        q = rng.normal(size=(200, dim)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        # exact (numpy)
        t0 = time.perf_counter()
        for i in range(200):
            _ = store @ q[i]
        exact_ms = (time.perf_counter() - t0) / 200 * 1000
        # exact top10 for recall reference
        flat = faiss.IndexFlatIP(dim); flat.add(store)
        _, exact_top = flat.search(q, 10)
        # HNSW
        hnsw = faiss.IndexHNSWFlat(dim, 16)
        hnsw.hnsw.efConstruction = 40
        hnsw.add(store)
        hnsw.hnsw.efSearch = 32
        t0 = time.perf_counter()
        for i in range(200):
            _ = hnsw.search(q[i:i+1], 10)
        hnsw_ms = (time.perf_counter() - t0) / 200 * 1000
        _, hnsw_top = hnsw.search(q, 10)
        hits = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact_top, hnsw_top)])
        scaling.append({"N": N, "exact_ms": float(exact_ms), "hnsw_ms": float(hnsw_ms),
                        "hnsw_recall_at_10": float(hits),
                        "lsg_classifier_ms": med_clf,
                        "lsg_e2e_ms": e2e["lsg_e2e_ms_median"]})
        print(f"N={N:6d} exact={exact_ms:.3f}ms hnsw={hnsw_ms:.3f}ms "
              f"recall@10={hits:.3f} lsg_clf={med_clf:.3f}ms")
    results["Cosine novelty gate"]["latency_ms"] = (
        scaling[4]["exact_ms"] + med_enc)  # N=1800 store + encoding

    hardware = {
        "cpu_processor_env": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_threads": torch.get_num_threads(),
        "encoder_checkpoint": "sentence-transformers/all-MiniLM-L6-v2",
        "protocol": "batch=1 streaming; warmup>=20; median/p95 over >=200 reps",
    }

    payload = {
        "label_provenance": lab_info,
        "splits": {k: {"n": int(len(v)), "prevalence": float(y[v].mean())}
                   for k, v in sp.items()},
        "prevalence_target_test": float(y_te.mean()),
        "results": results,
        "calibration_comparison": calib_rows,
        "paired_bootstrap": paired,
        "ablations_lr": abl,
        "coral": coral_rows,
        "latency_e2e": e2e,
        "latency_scaling": scaling,
        "hardware": hardware,
        "notes": [
            "SLM/Entropy/Mem0 simulated keyword gates from the earlier draft "
            "were removed: no SLM inference was ever run in this repository.",
            "has_entity is a regex proper-noun/slot detector, not NER.",
            "Row-order pooling is a proxy: neither dataset ships conversation ids.",
        ],
    }
    with open(os.path.join(RESULTS_DIR, "revision_results.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "revision_predictions.npz"),
        y_target_test=y_te, y_source_test=y_ste,
        **{f"tgt::{k}": v for k, v in preds_target.items()},
        **{f"src::{k}": v for k, v in preds_source.items()})
    pd.DataFrame(calib_rows).to_csv(os.path.join(RESULTS_DIR, "calibration_comparison.csv"), index=False)
    pd.DataFrame(abl).to_csv(os.path.join(RESULTS_DIR, "ablations.csv"), index=False)
    pd.DataFrame(coral_rows).to_csv(os.path.join(RESULTS_DIR, "coral_adaptation.csv"), index=False)
    pd.DataFrame(scaling).to_csv(os.path.join(RESULTS_DIR, "latency_scaling.csv"), index=False)

    # 300-item human audit sheet (P0-5): silver labels pre-filled, human blank
    audit_idx = np.random.default_rng(SEED).choice(te, 300, replace=False)
    pd.DataFrame({
        "text": [texts[i] for i in audit_idx],
        "domain": [domains[i] for i in audit_idx],
        "silver_label": y[audit_idx],
        "annotator1_label": "", "annotator2_label": "", "adjudicated_label": "",
    }).to_csv(os.path.join(RESULTS_DIR, "human_audit_300.csv"), index=False)

    write_tables(payload, preds_target)
    make_figures(payload, preds_target, y_te)
    print(f"\nDone. Results in {RESULTS_DIR}/ ; tables in {TABLES_DIR}/")


# --------------------------------------------------------------------------
# Tables + figures generated from the same prediction set
# --------------------------------------------------------------------------

MAIN_ORDER = [
    ("Random (prevalence)", "Anchor"),
    ("Cosine novelty gate", "Heuristic"),
    ("TF-IDF + LR", "Lexical supervised"),
    ("LR solo", "Supervised (solo)"),
    ("XGB solo", "Supervised (solo)"),
    ("MLP solo", "Supervised (solo)"),
    ("LSG stacked (uncalib.)", "Supervised (stacked)"),
    ("LSG + Platt (source-cal)", "Supervised (stacked)"),
    ("LSG multi-turn (K=2)", "Supervised (stacked)"),
]


def _fmt(v, nd=3):
    return f"{v:.{nd}f}"


def write_tables(payload, preds):
    res = payload["results"]
    lines = []
    lines.append(r"\begin{table*}[!t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Zero-shot worth-storing evaluation on held-out PersonaChat "
                 f"(N={payload['results']['Cosine novelty gate']['tp']+payload['results']['Cosine novelty gate']['fp']+payload['results']['Cosine novelty gate']['fn']+payload['results']['Cosine novelty gate']['tn']}, "
                 f"STORE prevalence {payload['prevalence_target_test']:.3f}). "
                 r"Precision/recall/F1/write-rate at the $F_2$-optimal threshold chosen on the "
                 r"source-domain calibration split (never on test); ECE/Brier at probabilities "
                 r"as emitted. AUPRC 95\% CIs by bootstrap. Latency = measured end-to-end "
                 r"batch-1 median (encoder included) where measured; --- = not applicable.")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{@{}llccccccccccc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Model} & \textbf{Paradigm} & \textbf{P} & \textbf{R} & \textbf{F1} & \textbf{F1@R.85} & \textbf{F1@P.70} & \textbf{MCC} & \textbf{Write} & \textbf{AUPRC [95\% CI]} & \textbf{ROC-AUC} & \textbf{ECE} & \textbf{Lat. (ms)} \\")
    lines.append(r"\midrule")
    for name, par in MAIN_ORDER:
        if name not in res:
            continue
        m = res[name]
        if name == "Random (prevalence)":
            lines.append(rf"\textit{{{name}}} & {par} & --- & --- & --- & --- & --- & --- & --- & "
                         rf"{m['auprc']:.3f} & 0.500 & --- & --- \\")
            continue
        lat = f"{m['latency_ms']:.3f}" if "latency_ms" in m else "---"
        lo, hi = m["auprc_ci95"]
        bold = r"\textbf{" if name.startswith("LSG") else ""
        lines.append(
            rf"{bold}{name} & {par} & {_fmt(m['precision'])} & {_fmt(m['recall'])} & "
            rf"{_fmt(m['f1'])} & {_fmt(m['f1_at_r85'])} & {_fmt(m['f1_at_p70'])} & "
            rf"{_fmt(m['mcc'])} & {_fmt(m['write_rate'])} & "
            rf"{_fmt(m['auprc'])} [{lo:.3f},{hi:.3f}] & {_fmt(m['roc_auc'])} & "
            rf"{_fmt(m['ece'])} & {lat} \\" + (r"}" if bold else ""))
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table*}")
    with open(os.path.join(TABLES_DIR, "main_results.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # calibration comparison
    cal = pd.DataFrame(payload["calibration_comparison"])
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Calibration of the stacked LSG (single post-hoc stage) evaluated "
             r"on the held-out source test and on the zero-shot PersonaChat target test. "
             r"Calibrators fit on the 400-turn source calibration split unless stated.}",
             r"\label{tab:calibration}", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
             r"\textbf{Calibrator} & \textbf{Split} & \textbf{ECE}$\downarrow$ & \textbf{Brier}$\downarrow$ & \textbf{Log-loss}$\downarrow$ \\",
             r"\midrule"]
    for _, r in cal.iterrows():
        lines.append(rf"{r['model']} & {r['split']} & {_fmt(r['ece'])} & {_fmt(r['brier'])} & {_fmt(r['log_loss'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "calibration.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # ablations
    abl = payload["ablations_lr"]
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Ablations (LR-only heads on identical features unless stated; "
             r"AUPRC on the PersonaChat target test). Stacking on/off is in Table~\ref{tab:main_results}.}",
             r"\label{tab:ablations}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"\textbf{Configuration} & \textbf{AUPRC} & \textbf{ROC-AUC} & \textbf{ECE} \\", r"\midrule"]
    for a in abl:
        lines.append(rf"{a['config']} & {_fmt(a['auprc'])} & {_fmt(a['roc_auc'])} & {_fmt(a['ece'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "ablations.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # latency scaling
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Per-query store-lookup latency vs store size $N$ (median over 200 queries, "
             r"384-d unit vectors). The gate itself does not consult the store; exact/ANN rows "
             r"show what a retrieval-based gate would pay. HNSW recall@10 vs exact.",
             r"\label{tab:latency_scaling}", r"\begin{tabular}{@{}rcccc@{}}", r"\toprule",
             r"\textbf{$N$} & \textbf{Exact scan} & \textbf{FAISS-HNSW} & \textbf{HNSW recall@10} & \textbf{LSG clf. (indep.\ of $N$)} \\",
             r"\midrule"]
    for s in payload["latency_scaling"]:
        lines.append(rf"{s['N']} & {s['exact_ms']:.3f} & {s['hnsw_ms']:.3f} & {s['hnsw_recall_at_10']:.3f} & {s['lsg_classifier_ms']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "latency_scaling.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # CORAL
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{CORAL domain adaptation (LR head; source train recoloured with "
             r"covariance of $N$ unlabeled target-pool samples).}",
             r"\label{tab:coral}", r"\begin{tabular}{@{}rccc@{}}", r"\toprule",
             r"\textbf{$N$ target} & \textbf{AUPRC} & \textbf{ROC-AUC} & \textbf{ECE} \\", r"\midrule"]
    for c in payload["coral"]:
        lines.append(rf"{c['n_target_unlabeled']} & {_fmt(c['auprc'])} & {_fmt(c['roc_auc'])} & {_fmt(c['ece'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(TABLES_DIR, "coral.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("Tables written.")


def make_figures(payload, preds, y_te):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = payload["results"]
    os.makedirs(FIG_DIR, exist_ok=True)

    # Fig 1: AUPRC vs measured end-to-end latency (from the same predictions)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    lat_map = {
        "Cosine novelty gate": res["Cosine novelty gate"].get("latency_ms"),
        "TF-IDF + LR": res["TF-IDF + LR"].get("latency_ms"),
        "LSG stacked (uncalib.)": payload["latency_e2e"]["lsg_e2e_ms_median"],
        "LSG multi-turn (K=2)": payload["latency_e2e"]["lsg_e2e_ms_median"],
    }
    for name, lat in lat_map.items():
        if lat is None or name not in res:
            continue
        m = res[name]
        lo, hi = m["auprc_ci95"]
        ax.errorbar(lat, m["auprc"], yerr=[[m["auprc"] - lo], [hi - m["auprc"]]],
                    fmt="o", capsize=3, label=name)
        # keep labels inside the axes for far-right points
        if lat > 10:
            ax.annotate(name, (lat, m["auprc"]), fontsize=8, ha="right",
                        xytext=(-6, 4), textcoords="offset points")
        else:
            ax.annotate(name, (lat, m["auprc"]), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
    ax.axhline(payload["prevalence_target_test"], ls="--", color="gray", lw=1)
    ax.text(0.98, payload["prevalence_target_test"] + 0.004,
            f"random AUPRC = prevalence ({payload['prevalence_target_test']:.3f})",
            ha="right", fontsize=8, color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("Measured end-to-end latency per turn, batch=1 (ms, log scale)")
    ax.set_ylabel("AUPRC (PersonaChat target test)")
    ax.set_title("Ranking quality vs measured end-to-end latency")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    fig.tight_layout()
    p1 = os.path.join(FIG_DIR, "pareto_frontier.png")
    fig.savefig(p1, dpi=300, bbox_inches="tight"); plt.close(fig)
    print("saved", p1)

    # Fig 2: reliability before/after calibration + bin counts (same bins)
    raw = preds["LSG stacked (uncalib.)"]
    platt_src = preds.get("LSG + Platt (source-cal)", raw)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    counts_ref = None
    for name, p, mk in [("LSG stacked (uncalibrated)", raw, "o-"),
                        ("LSG + Platt (source-cal)", platt_src, "s-")]:
        _, conf, acc, counts = ece_bins(y_te, p)
        ok = ~np.isnan(conf)
        ax.plot(conf[ok], acc[ok], mk, lw=1.8, ms=5, label=name)
        if counts_ref is None:
            counts_ref = counts
    ax.set_ylabel("Empirical STORE frequency")
    ax.set_title("Reliability diagram (10 equal-width bins) with bin occupancy")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, ls=":", alpha=0.5)
    ax2 = axes[1]
    edges = np.linspace(0, 1, 11)
    ax2.bar(edges[:-1], counts_ref, width=0.09, align="edge", color="#7aa6c2")
    ax2.set_xlabel("Mean predicted confidence (bin)")
    ax2.set_ylabel("Bin count $n$")
    ax2.grid(True, ls=":", alpha=0.5)
    fig.tight_layout()
    p2 = os.path.join(FIG_DIR, "calibration_curve.png")
    fig.savefig(p2, dpi=300, bbox_inches="tight"); plt.close(fig)
    print("saved", p2)


if __name__ == "__main__":
    main()
