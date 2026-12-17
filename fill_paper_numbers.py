"""Fill @@TOKENS@@ in paper_v2/paper/main.tex.new from revision results.

Reads results2/revision/revision_results.json (and bert_baseline.json if
present), writes paper_v2/paper/main.tex. Fails loudly on leftover tokens.
"""
import json
import os
import re

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "paper_v2", "paper", "main.tex.new")
DST = os.path.join(BASE, "paper_v2", "paper", "main.tex")
RES = os.path.join(BASE, "results2", "revision", "revision_results.json")
BERT = os.path.join(BASE, "results2", "revision", "bert_baseline.json")


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def ci(m):
    lo, hi = m["auprc_ci95"]
    return f"[{lo:.3f}, {hi:.3f}]"


def main():
    with open(RES) as fh:
        P = json.load(fh)
    R = P["results"]
    lsg = R["LSG stacked (uncalib.)"]
    tfidf = R["TF-IDF + LR"]
    cos = R["Cosine novelty gate"]
    mt = R["LSG multi-turn (K=2)"]
    prev = P["prevalence_target_test"]
    cal = {(r["model"], r["split"]): r for r in P["calibration_comparison"]}
    lat = P["latency_e2e"]
    sc10k = next(s for s in P["latency_scaling"] if s["N"] == 10000)
    abl = {a["config"]: a for a in P["ablations_lr"]}
    solos = [R[k]["auprc"] for k in ("LR solo", "XGB solo", "MLP solo") if k in R]

    paired_parts = []
    for other, d in P["paired_bootstrap"].items():
        lo, hi = d["ci95"]
        paired_parts.append(
            f"LSG$-${other} {d['mean_diff_lsg_minus_other']:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]")
    paired_txt = "; ".join(paired_parts)
    _d = P["paired_bootstrap"]["TF-IDF + LR"]
    paired_tfidf_txt = (f"LSG$-$TF-IDF {_d['mean_diff_lsg_minus_other']:+.3f} "
                        f"[{_d['ci95'][0]:+.3f}, {_d['ci95'][1]:+.3f}])")
    # multi-turn vs single-turn paired diff, recomputed (seeded) from predictions
    _z = np.load(os.path.join(BASE, "results2", "revision", "revision_predictions.npz")) \
        if os.path.exists(os.path.join(BASE, "results2", "revision", "revision_predictions.npz")) else None
    if _z is not None:
        from lsg.revision import paired_bootstrap_diff
        _m, _lo, _hi = paired_bootstrap_diff(
            _z["y_target_test"], _z["tgt::LSG multi-turn (K=2)"],
            _z["tgt::LSG stacked (uncalib.)"])
        paired_mt_txt = (f"multi$^+$$-$single $+{_m:.3f}$ "
                         f"[{_lo:+.3f}, {_hi:+.3f}]")
    else:
        paired_mt_txt = "unavailable"

    coral = P["coral"]
    coral_txt = ("AUPRC " + ", ".join(
        f"$N={c['n_target_unlabeled']}$: {c['auprc']:.3f}" for c in coral)
        + f" (best {max(c['auprc'] for c in coral):.3f} vs unadapted "
          f"{coral[0]['auprc']:.3f})")

    if os.path.exists(BERT):
        with open(BERT) as fh:
            B = json.load(fh)
        bm = B["metrics_target_test"]
        bert_sent = (f"Fine-tuned {B['model']} on the same source split attains "
                     f"AUPRC {bm['auprc']:.3f} at {B['batch1_latency_ms_median']:.1f}~ms "
                     f"batch-1 latency (supplementary results), i.e. encoder-classifier "
                     f"fine-tuning does not rescue ranking quality here.")
        limit_bert = ("Fine-tuned DistilBERT is included as a supplementary baseline; "
                      "larger fine-tuned encoders were not swept.")
    else:
        bert_sent = (f"A fine-tuned DistilBERT baseline was not run in this "
                     f"environment; TF-IDF+LR and SBERT+LR bound the cheap-supervised "
                     f"range and a fine-tuned encoder is future work.")
        limit_bert = "Fine-tuned BERT-family classifiers were not evaluated."

    repl = {
        "NTEST": str(P["splits"]["pc_te"]["n"]),
        "PREV": f3(prev),
        "AUPRC_LSG": f3(lsg["auprc"]),
        "CI_LSG": ci(lsg),
        "AUPRC_TFIDF": f3(tfidf["auprc"]),
        "LIFT": f"+{lsg['auprc'] - prev:.3f}",
        "E2E": f2(lat["lsg_e2e_ms_median"]),
        "E2E_P95": f2(lat["lsg_e2e_ms_p95"]),
        "CLF": f3(lat["lsg_classifier_ms_median"]),
        "ENC": f2(lat["encoder_ms_median"]),
        "META": f3(lat["metadata_ms_median"]),
        "EXACT10K": f2(sc10k["exact_ms"]),
        "HNSW10K": f2(sc10k["hnsw_ms"]),
        "HNSWREC": f3(sc10k["hnsw_recall_at_10"]),
        "ECE_RAW_TGT": f3(cal[("none", "target-test")]["ece"]),
        "ECE_RAW_SRC": f3(cal[("none", "source-test")]["ece"]),
        "ECE_PLATT_TGT": f3(cal[("Platt (source-cal)", "target-test")]["ece"]),
        "ECE_PLATT_SRC": f3(cal[("Platt (source-cal)", "source-test")]["ece"]),
        "ECE_ISO_TGT": f3(cal[("Isotonic (source-cal)", "target-test")]["ece"]),
        "ECE_TEMP_TGT": f3(cal[("Temperature (source-cal)", "target-test")]["ece"]),
        "ECE_PLATT_TGT200": f3(cal[("Platt (target-pool)", "target-test")]["ece"]),
        "KAPPA": f2(P["label_provenance"]["kappa_stage1_vs_silver"]),
        "KAPPA_SRC": f2(P["label_provenance"]["per_domain"]["taskoriented"]["kappa"]),
        "KAPPA_TGT": f2(P["label_provenance"]["per_domain"]["personachat"]["kappa"]),
        "COS_WR": f3(cos["write_rate"]),
        "COS_REC": f3(cos["recall"]),
        "COS_F1P70": f3(cos["f1_at_p70"]),
        "AUPRC_COS": f3(cos["auprc"]),
        "AUC_COS": f3(cos["roc_auc"]),
        "AUC_LSG": f3(lsg["roc_auc"]),
        "LSG_P": f3(lsg["precision"]),
        "LSG_R": f3(lsg["recall"]),
        "LSG_WR": f3(lsg["write_rate"]),
        "LSG_F1P70": f3(lsg["f1_at_p70"]),
        "AUPRC_BESTSOLO": f3(max(solos)) if solos else "---",
        "TFIDF_LAT": f2(lat["tfidf_lr_clf_ms_median"]),
        "PAIRED": paired_txt,
        "PAIRED_TFIDF": paired_tfidf_txt,
        "PAIRED_MT": paired_mt_txt,
        "MULTITURN_TXT": (
            f"The multi-turn pooled variant (normalised $K=2$, $\\gamma=0.5$) attains "
            f"AUPRC {mt['auprc']:.3f} (paired vs single-turn {paired_mt_txt}) with "
            f"write rate {mt['write_rate']:.3f} at the validation threshold "
            f"(precision {mt['precision']:.3f}, recall {mt['recall']:.3f}, "
            f"ECE {mt['ece']:.3f} vs {lsg['ece']:.3f} single-turn): better ranking, "
            f"worse calibration and a more pass-through operating point."),
        "UTILITY_TXT": (
            f"at $c_{{FN}}/c_{{FP}}=5$, utility per 1,000 turns is "
            f"LSG {lsg['utility_cfn5']:.0f}, TF-IDF+LR {tfidf['utility_cfn5']:.0f}, "
            f"cosine {cos['utility_cfn5']:.0f}"),
        "ABL_K": (
            "AUPRC by $K$ ("
            + ", ".join(f"$K={k}$: {abl[f'pooled K={k} gamma=0.5 +meta']['auprc']:.3f}"
                        for k in (0, 1, 2, 4)) + ")"),
        "ABL_CONCAT": (
            f"{abl['concat+diff [t||t-1||t-(t-1)] +meta']['auprc']:.3f} for "
            f"concat/difference features"),
        "ABL_META": (
            f"dropping the metadata block gives AUPRC "
            f"{abl['current-turn only, NO metadata']['auprc']:.3f} for the LR head; "
            f"per-feature drops are in Table~\\ref{{tab:ablations}}"),
        "CORAL_TXT": coral_txt,
        "BERT_SENTENCE": bert_sent,
        "LIMIT_BERT": limit_bert,
        "HARDWARE": (f"{P['hardware']['cpu_processor_env']}, "
                     f"torch threads={P['hardware']['torch_threads']}, "
                     f"{P['hardware']['platform'].split('-')[0]}"),
    }

    with open(SRC, encoding="utf-8") as fh:
        tex = fh.read()
    tex = tex.replace(").matched-operating-point analysis",
                      "). Matched-operating-point analysis")
    for k, v in repl.items():
        tex = tex.replace(f"@@{k}@@", v)
    left = re.findall(r"@@[A-Z_0-9]+@@", tex)
    if left:
        raise SystemExit(f"Unfilled tokens: {sorted(set(left))}")
    with open(DST, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"Wrote {DST} ({len(repl)} tokens filled)")


if __name__ == "__main__":
    main()
