"""Classification by observed vital status. See docs/classification.md."""
import argparse
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


IDENTITY = ["patient_id", "cohort", "split", "event"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "auc"]
NAN = float("nan")


def read(path, rule):
    df = pd.read_csv(path, sep="\t", dtype=str, na_filter=False)
    required = ["sample_id", *IDENTITY, "risk_score"]
    if rule == "recorded":
        required.append("predicted")
    if not set(required).issubset(df.columns) or df.empty:
        raise ValueError(f"{path}: expected rows with columns {required}")
    if df.sample_id.duplicated().any():
        raise ValueError(f"{path}: duplicate sample_id")
    for col in required:
        if ((df[col].str.strip() != df[col]) | df[col].eq("")).any():
            raise ValueError(f"{path}: missing or padded {col}")
    for col in ["event"] + (["predicted"] if rule == "recorded" else []):
        if not df[col].isin(["0", "1"]).all():
            raise ValueError(f"{path}: {col} must be 0 or 1")
        df[col] = df[col].astype(int)
    if not df.split.isin(["train", "val", "test", "external"]).all():
        raise ValueError(f"{path}: unknown split")
    df["risk_score"] = pd.to_numeric(df.risk_score, errors="raise")
    if not df.risk_score.between(0, 1).all():
        raise ValueError(f"{path}: expected risk_score in [0,1]")
    return df.set_index("sample_id")


def auc_components(y, score):
    """Empirical AUC and DeLong structural components with half-credit for ties."""
    pos, neg = np.sort(score[y == 1]), np.sort(score[y == 0])
    if not len(pos) or not len(neg):
        return NAN, NAN
    def share_lower(reference, values):
        left = np.searchsorted(reference, values, "left")
        right = np.searchsorted(reference, values, "right")
        return (left + right) / (2.0 * len(reference))
    v10 = share_lower(neg, pos)
    auc = v10.mean()
    if min(len(pos), len(neg)) < 2:
        return auc, NAN
    v01 = 1 - share_lower(pos, neg)
    return auc, np.sqrt(v10.var(ddof=1)/len(pos) + v01.var(ddof=1)/len(neg))


def roc_counts(y, score):
    """Thresholds descend. Equal scores enter together."""
    order = np.argsort(-score, kind="stable")
    last = np.r_[np.diff(score[order]) != 0, True]
    tp = y[order].cumsum()[last]
    fp = (1-y[order]).cumsum()[last]
    return score[order][last], tp, fp


def youden(df):
    train = df[df.split == "train"]
    if train.event.nunique() != 2:
        raise ValueError("train-youden needs both classes in the training split")
    thresholds, tp, fp = roc_counts(train.event.to_numpy(), train.risk_score.to_numpy())
    # Use integers for exact ties and choose the highest observed maximizing cutoff.
    return thresholds[np.argmax(tp * fp[-1] - fp * tp[-1])]


def metrics(y, labels, s):
    tn, fp, fn, tp = np.bincount(2*y + labels, minlength=4)
    def divide(a, b):
        return a / b if b else NAN
    auc, se = auc_components(y, s)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(y),
                precision=divide(tp, tp+fp), recall=divide(tp, tp+fn),
                specificity=divide(tn, tn+fp), f1=divide(2*tp, 2*tp+fp+fn),
                auc=auc, auc_se=se)


def evaluate(df, rule, threshold, out, prefix=""):
    df = df.copy()
    if rule == "train-youden":
        threshold = youden(df)
    df["rule"] = rule
    if rule == "recorded":
        df["threshold_used"] = NAN
    else:
        df["threshold_used"] = threshold
    df["evaluation_group"] = np.where(df.split == "external", "external/" + df.cohort, df.split)
    if rule == "cohort-median":
        df["threshold_used"] = df.groupby("evaluation_group").risk_score.transform("median")
    if rule != "recorded":
        df["predicted"] = (df.risk_score >= df.threshold_used).astype(int)

    results, curves = [], []
    for key, g in df.groupby("evaluation_group", sort=False):
        y, score = g.event.to_numpy(), g.risk_score.to_numpy()
        m = metrics(y, g.predicted.to_numpy(), score)
        repeated = g.patient_id.duplicated().any()
        if repeated:
            m["auc_se"] = NAN
        width = NormalDist().inv_cdf(0.975) * m["auc_se"]
        results.append(dict(evaluation_group=key, rule=rule, threshold_used=g.threshold_used.iloc[0],
                            n=len(g), n_patients=g.patient_id.nunique(), n0=len(g)-y.sum(), n1=y.sum(),
                            predicted1=g.predicted.sum(), **m,
                            auc_ci_low=np.maximum(0, m["auc"]-width),
                            auc_ci_high=np.minimum(1, m["auc"]+width)))
        if np.isfinite(m["auc"]):
            cuts, tp, fp = roc_counts(y, score)
            curves.append(pd.DataFrame(dict(evaluation_group=key, threshold=np.r_[np.inf, cuts],
                                             fpr=np.r_[0, fp/fp[-1]], tpr=np.r_[0, tp/tp[-1]])))
    roc = pd.concat(curves) if curves else pd.DataFrame(columns=["evaluation_group", "threshold", "fpr", "tpr"])
    for name, frame in [("classified", df.reset_index()), ("classification", pd.DataFrame(results)),
                        ("roc", roc)]:
        frame.to_csv(out / f"{prefix}{name}.tsv", sep="\t", index=False, float_format="%.17g")
    return df


def paired(a, b, repeats, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in a.groupby("evaluation_group", sort=False):
        other = b.loc[g.index]
        groups = list(g.groupby("patient_id", sort=False).indices.values())
        y = g.event.to_numpy()
        p1, s1 = g.predicted.to_numpy(), g.risk_score.to_numpy()
        p2, s2 = other.predicted.to_numpy(), other.risk_score.to_numpy()
        m1, m2 = metrics(y, p1, s1), metrics(y, p2, s2)
        draws = np.empty((repeats, len(METRICS)))
        for i in range(repeats):
            selected = rng.integers(len(groups), size=len(groups))
            ix = np.concatenate([groups[k] for k in selected])
            first = metrics(y[ix], p1[ix], s1[ix])
            second = metrics(y[ix], p2[ix], s2[ix])
            draws[i] = [first[k] - second[k] for k in METRICS]
        for j, k in enumerate(METRICS):
            valid = draws[:, j][np.isfinite(draws[:, j])]
            lo, hi = NAN, NAN
            if len(valid) >= max(20, 0.9*repeats) and len(groups) > 1:
                lo, hi = np.quantile(valid, [0.025, 0.975])
            rows.append(dict(evaluation_group=name, metric=k, first=m1[k], second=m2[k],
                             delta=m1[k]-m2[k], ci_low=lo, ci_high=hi,
                             requested=repeats, valid=len(valid), seed=seed))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rule", required=True, choices=["fixed", "recorded", "cohort-median", "train-youden"])
    p.add_argument("--threshold", type=float)
    p.add_argument("--compare", type=Path)
    p.add_argument("--bootstrap", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if (args.rule == "fixed") != (args.threshold is not None):
        p.error("specify --threshold exactly when --rule fixed")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        p.error("--threshold must be in [0,1]")
    if args.seed < 0 or args.bootstrap < 0 or (args.bootstrap and not args.compare):
        p.error("use a nonnegative seed and nonnegative --bootstrap count with --compare")
    try:
        a = read(args.predictions, args.rule)
        if args.compare:
            b = read(args.compare, args.rule)
            if set(a.index) != set(b.index) or not a[IDENTITY].equals(b.loc[a.index, IDENTITY]):
                raise ValueError("paired comparison requires identical samples, patients, cohorts, splits and labels")
            b = b.loc[a.index]
        args.out.mkdir(parents=True, exist_ok=True)
        a = evaluate(a, args.rule, args.threshold, args.out)
        if args.compare:
            b = evaluate(b, args.rule, args.threshold, args.out, "comparison_")
            paired(a, b, args.bootstrap, args.seed).to_csv(
                args.out / "classification_comparison.tsv", sep="\t", index=False, float_format="%.17g")
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
