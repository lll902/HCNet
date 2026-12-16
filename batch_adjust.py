"""Partition-local parametric ComBat. No covariates. Check docs/pipeline.md."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd


def eb_block(x, labels):
    """Empirical Bayes location/scale adjustment of a complete genes x samples block.
    Each gene has positive within-batch variance in every group.
    Reference: Johnson et al. 2007, doi:10.1093/biostatistics/kxj037.
    """
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    mu = x.mean(axis=1, keepdims=True)
    var = sum(((x[:, s] - x[:, s].mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
              for s in groups)[:, None] / x.shape[1]
    z = (x - mu) / np.sqrt(var)
    corrected = np.empty_like(z)
    for s in groups:
        n = len(s)
        y = z[:, s]
        gh, dh = y.mean(axis=1), y.var(axis=1, ddof=1)
        gbar, t2 = gh.mean(), gh.var(ddof=1)
        m, v = dh.mean(), dh.var(ddof=1)
        if min(t2, v) <= 1e-14:
            raise ArithmeticError("degenerate_prior")
        a, b = 2 + m*m/v, m + m*m*m/v
        g, delta = gh, dh
        for _ in range(1000):
            next_g = (t2*n*gh + delta*gbar) / (t2*n + delta)
            next_d = (0.5*((y-next_g[:, None])**2).sum(axis=1) + b) / (0.5*n+a-1)
            change = max(np.max(np.abs(next_g-g) / np.maximum(np.abs(g), 1e-8)),
                         np.max(np.abs(next_d-delta) / np.maximum(delta, 1e-8)))
            g, delta = next_g, next_d
            if change < 1e-4:
                break
        else:
            raise RuntimeError("ComBat failed to converge. Check the input scale.")
        corrected[:, s] = (y - g[:, None]) / np.sqrt(delta[:, None])
    return corrected * np.sqrt(var) + mu


def sva_block(x, labels):
    """Optional direct R implementation. Requires Rscript and Bioconductor sva."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td)
        np.savetxt(path / "x.tsv", x, delimiter="\t")
        np.savetxt(path / "groups.txt", np.unique(labels, return_inverse=True)[1], fmt="%d")
        command = (
            "x <- as.matrix(read.delim('x.tsv', header=FALSE));"
            "b <- factor(scan('groups.txt',quiet=TRUE));"
            "y <- sva::ComBat(dat=x,batch=b,mod=NULL,par.prior=TRUE,prior.plots=FALSE);"
            "write.table(y,'y.tsv',sep='\\t',col.names=FALSE,row.names=FALSE,quote=FALSE)"
        )
        subprocess.run(["Rscript", "--vanilla", "-e", command], cwd=path, check=True)
        return np.loadtxt(path / "y.tsv", delimiter="\t", ndmin=2)


def adjust(x, batches, backend):
    """Fit only on measured values. Batch adjustment cannot use zero-filled inputs."""
    batches = np.asarray(batches)
    if backend not in {"numpy", "sva", "none"}:
        raise ValueError("Unknown ComBat backend")
    if x.ndim != 2 or x.shape[1] != len(batches) or np.isinf(x).any():
        raise ValueError("Invalid expression block")
    out = x.copy().astype(float)
    mask = np.isfinite(x)
    status = np.full(len(x), "not_measured", dtype=object)
    if backend == "none":
        status[mask.any(axis=1)] = "disabled"
        return out, status
    # No imputation before estimating batch effects. Group genes by observed columns.
    _, membership = np.unique(np.packbits(mask, axis=1), axis=0, return_inverse=True)
    membership = membership.reshape(-1)
    order = np.argsort(membership)
    for rows in np.split(order, np.flatnonzero(np.diff(membership[order])) + 1):
        cols = np.flatnonzero(mask[rows[0]])
        if not len(cols):
            continue
        labels = batches[cols]
        levels, counts = np.unique(labels, return_counts=True)
        if len(levels) < 2 or min(counts) < 2 or len(rows) < 3:
            status[rows] = ("one_batch" if len(levels) == 1 else
                            "singleton_batch" if min(counts) < 2 else "small_block")
            continue
        keep = np.ones(len(rows), dtype=bool)
        for k in levels:
            y = x[np.ix_(rows, cols[labels == k])]
            keep &= (np.ptp(y, axis=1) > 0)
        status[rows[~keep]] = "constant_in_batch"
        rows = rows[keep]
        if len(rows) < 3:
            status[rows] = "small_block"
            continue
        block = x[np.ix_(rows, cols)]
        try:
            adjusted = (eb_block if backend == "numpy" else sva_block)(block, labels)
        except ArithmeticError as err:
            if str(err) != "degenerate_prior":
                raise
            status[rows] = "degenerate_prior"
            continue
        if adjusted.shape != block.shape or not np.isfinite(adjusted).all():
            raise ValueError("Invalid adjusted expression values")
        out[np.ix_(rows, cols)] = adjusted
        status[rows] = "adjusted"
    return out, status


def standardize(x, meta, genes, backend):
    """Fit per partition then apply training statistics directly to external data."""
    y = np.zeros_like(x, dtype=float)
    stats, summary = [], []
    for part in ["train", "val", "test", "external"]:
        ids = np.flatnonzero(meta.split.to_numpy() == part)
        if not len(ids):
            continue
        values = x[:, ids]
        if part != "external":
            values, state = adjust(values, meta.batch.to_numpy()[ids], backend)
            panel = pd.DataFrame(values)
            mean = panel.mean(axis=1).to_numpy()
            sd = panel.std(axis=1, ddof=1).to_numpy()
            ok = np.isfinite(sd) & (sd > 0) & (np.ptp(np.nan_to_num(values), axis=1) > 0)
            # Constant observed values, even when some measurements are absent.
            ok &= panel.max(axis=1).to_numpy() > panel.min(axis=1).to_numpy()
            if part == "train":
                fitted = (mean.copy(), sd.copy(), ok.copy())
            stats.append(pd.DataFrame(dict(split=part, gene_id=genes, n_measured=panel.count(axis=1),
                                           mean=mean, sd=sd, usable=ok, combat=state)))
        else:
            mean, sd, ok = fitted
            state = np.full(len(genes), "external_no_adjustment")
        observed = np.isfinite(values)
        scaled = np.zeros_like(values)
        np.divide(values - mean[:, None], sd[:, None], out=scaled, where=ok[:, None] & observed)
        if not np.isfinite(scaled).all():
            raise ValueError("Non-finite standardization")
        y[:, ids] = scaled
        for cohort, jj in meta.iloc[ids].groupby("cohort", sort=True).indices.items():
            obs = observed[:, jj]
            summary.append(dict(split=part, cohort=cohort, n_profiles=len(jj),
                n_layout_genes=len(genes), never_measured=int((~obs.any(axis=1)).sum()),
                sometimes_missing=int((obs.any(axis=1) & ~obs.all(axis=1)).sum()),
                measured_unscalable_genes=int((obs.any(axis=1) & ~ok).sum()),
                n_measured_cells=int(obs.sum()), n_missing_cells=int((~obs).sum()),
                n_adjusted_genes_measured=int((obs.any(axis=1) & (state=="adjusted")).sum())))
    return y, pd.concat(stats, ignore_index=True), pd.DataFrame(summary)
