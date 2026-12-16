"""Reconstructed HCNet input adapter. See docs/expression.md for the data contract."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


MODES = {"counts", "tpm", "rma", "normalized", "log2_ratio"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def table(path: Path, required: list[str]) -> pd.DataFrame:
    # Inspect the raw header because pandas silently renames duplicate columns.
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f, delimiter="\t"), [])
    if (not header or len(header) != len(set(header))
            or any(not h.strip() or h.strip() != h for h in header)):
        raise ValueError(f"{path}: empty, padded or repeated column name")
    missing = set(required).difference(header)
    
    return 

def to_tpm(values: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Length normalization uses the entire supplied gene count matrix before filtering."""
    if "length_bp" not in mapping:
        raise ValueError("counts requires length_bp in the mapping")
    if values.isna().any().any() or (values.to_numpy() % 1 != 0).any():
        raise ValueError("counts requires complete integer gene counts")
    lengths = mapping[["feature_id", "length_bp"]].copy()
    lengths["length_bp"] = pd.to_numeric(lengths["length_bp"], errors="raise")
    lengths = lengths.drop_duplicates().set_index("feature_id")["length_bp"]
    if not lengths.index.is_unique:
        raise ValueError("conflicting lengths for the same count feature")
    lengths = lengths.reindex(values.index)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("all count features require a finite positive gene length in bp")
    rates = values.div(lengths, axis=0)
    totals = rates.sum(axis=0)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("invalid total length-normalized abundance in count sample")
    return rates.div(totals, axis=1) * 1e6


def convert(source: str, mode: str, matrix_file: Path, mapping_file: Path):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, expected {sorted(MODES)}")
    raw = table(matrix_file, ["feature_id"])
    if (raw.columns[0] != "feature_id" or raw.shape[1] < 2
            or "gene_id" in raw.columns or raw["feature_id"].duplicated().any()):
        raise ValueError("first column must be unique feature_id, followed by sample IDs other than gene_id")
    raw = raw.set_index("feature_id")
    values = raw.replace({"": np.nan, "NA": np.nan}).astype("float64")
    if np.isinf(values.to_numpy()).any():
        raise ValueError("infinite expression values")
    if mode in {"counts", "tpm"} and (values < 0).any().any():
        raise ValueError("negative counts or TPM")
    mapping = table(mapping_file, ["feature_id"])
    

    pairs = mapping.loc[~mapping.gene_id.isin(["", "NA"]), ["feature_id", "gene_id"]]
    pairs = pairs.drop_duplicates()
    candidates = pairs.groupby("feature_id").size().reindex(values.index, fill_value=0)
    unique = pairs.loc[~pairs.feature_id.duplicated(keep=False)].set_index("feature_id").gene_id
    gene = unique.reindex(values.index)
    keep = candidates.eq(1)
    audit = pd.DataFrame({
        "source": source, "gene_id": gene, "n_candidates": candidates,
        "decision": np.select([keep, candidates.gt(1)], ["used", "ambiguous"], "unmapped")
    }).reset_index()
    if not keep.any():
        raise ValueError("no unambiguous feature mappings")
    if mode in {"counts", "tpm"} and gene[keep].duplicated().any():
        raise ValueError("counts/tpm require one input feature per mapped gene, supply gene-level abundance")
    # Probe sets are averaged within sample, skipping missing values only.
    mapped = values.loc[keep].groupby(gene[keep], sort=False).mean()
    mapped.index.name = "gene_id"
    
    
    return mapped, audit


def prepare(manifest: Path, out: Path) -> None:
    records = table(manifest, ["source", "mode", "matrix", "mapping"])
    if records.source.duplicated().any():
        raise ValueError("each source must be unique")
    matrices, audits, summaries = [], [], []
    samples = set()
    for row in records.itertuples(index=False):
        try:
            frame, audit, info = convert(row.source, row.mode,
                                         manifest.parent / row.matrix, manifest.parent / row.mapping)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{row.source}: {exc}") from exc
        overlap = samples.intersection(frame.columns)
        if overlap:
            raise ValueError(f"{row.source}: duplicate sample IDs across sources {sorted(overlap)[:5]}")
        samples.update(frame.columns)
        matrices.append(frame)
        audits.append(audit)
        summaries.append(info)

    combined = pd.concat(matrices, axis=1, join="outer", sort=False)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(audits, ignore_index=True).to_csv(out / "feature_audit.tsv", sep="\t", index=False)
    pd.DataFrame(summaries).to_csv(out / "sources_audit.tsv", sep="\t", index=False)
    combined.to_csv(out / "expression.tsv", sep="\t", na_rep="", float_format="%.17g")
    print(f"Retained {len(combined)} unique genes and {len(samples)} samples from {len(records)} sources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare(args.manifest, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
