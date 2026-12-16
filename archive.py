"""Build private metadata from the development archive, or verify its partition keys."""
import argparse
import csv
import hashlib
import math
import re
from collections import Counter
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "reference" / "development_splits.tsv"
SPLITS = {"train": 539, "val": 154, "test": 77}
PROFILE = re.compile(r"([01])_(GSE[0-9]+|E_TABM_36)_(.+)\.npy")
# SHA-256 of each known GSE54236 technical replicate and its corresponding original.
REPLICATES = {
    "32793c485e18ff377edc09bf657923779afda3f5c7b2c24d1c01b1678a82d06b":
        "9ce7822f74a75a5796feaf2bd75811ba4d17bdde2621a4c9d2c351c3b5ef8be6",
    "c70259837803941ce066f8936633de5459d6a2719b908d8a77d35933729a7dc3":
        "3f036cb02b3e81171f6e435079fd40ff40fe2f933432e8f455d20d449732508c",
    "55da6704ba9170d929e3e7bdfc3caf933beac0c74729da804a074869580e9c29":
        "f09f4fc59ed4c0feb8abd7348e25cf758d34daa47f31f34bf4ef673f18fe1f4a",
}


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_rows(path, delimiter="\t"):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f, delimiter=delimiter)


def verify(rows):
    """Verify the full set of (profile hash, original cohort, split) tuples."""
    reference = list(read_rows(REFERENCE))
    keys = {r["sample_sha256"]: (r["cohort"], r["split"]) for r in reference}
    if (len(keys) != len(reference) or Counter(x[1] for x in keys.values()) != SPLITS
            or any(not re.fullmatch("[a-f0-9]{64}", k) for k in keys)):
        raise ValueError("Invalid reference key file or unexpected split sizes")
    seen = {}
    for r in rows:
        if r["split"] == "external":
            continue
        key = digest(r["sample_id"])
        if key in seen:
            raise ValueError("Duplicate sample identifier in development rows")
        seen[key] = (r["cohort"], r["split"])
    missing = len(keys.keys() - seen.keys())
    unknown = len(seen.keys() - keys.keys())
    wrong = sum(keys[k] != seen[k] for k in keys.keys() & seen.keys())
    if missing or unknown or wrong:
        raise ValueError(f"Split mismatch: missing={missing}, extra={unknown}, wrong cohort or split={wrong}")
    print("All 770 profile, cohort and split keys match the reference (539/154/77).")


def array_records(path):
    # The SDRF contains repeated unit-column headers. Match the field adjacent
    # to the OS delay by column position, never by the last occurrence of 'Unit'.
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter="\t")
        h = next(reader)
        array = h.index("Array Data File")
        event = h.index("Characteristics [overall survival]")
        delay = h.index("Characteristics [overall survival delay]")
        if not h[delay + 1].startswith("Unit"):
            raise ValueError("Missing SDRF survival delay unit")
        disease = h.index("Factor Value [DiseaseState]")
        design = h.index("Array Design REF")
        src = h.index("Source Name")
        records = {}
        for row in reader:
            stem = re.sub(r"\.CEL$", "", row[array].strip(), flags=re.I)
            if not stem or stem in records:
                raise ValueError("Ambiguous Array Data File in SDRF")
            records[stem] = (row[event], row[delay], row[delay + 1],
                             row[disease], row[design], row[src])
    return records


def import_archive(folder, sdrf, time_unit):
    arrays = array_records(sdrf)
    sources = set()
    result = []
    for split in SPLITS:
        path = folder / split / "test_predictions_final_merged.csv"
        for n, r in enumerate(read_rows(path, ","), start=2):
            location = f"{split} line {n}"
            match = PROFILE.fullmatch(r["File"])
            if not match or match[1] != r["True"]:
                raise ValueError(f"{location}: filename and archived class mismatch")
            label, source, sid = match.groups()
            source = source.replace("_", "-")
            stage = ""
            if source == "E-TABM-36":
                if sid not in arrays:
                    raise ValueError(f"{location}: no matching SDRF array")
                event, delay, unit, disease, design, bio = arrays[sid]
                if (disease != "HCC tumor" or design != "A-AFFY-33" or unit != "month"
                        or not bio or bio in sources or event != label):
                    raise ValueError(f"{location}: check diagnosis, array, source, event and units")
                sources.add(bio)
                months = float(delay)
            else:
                if (not re.fullmatch(r"GSM[0-9]+", sid) or sid != r["V1"]
                        or r["source_file"] != source + "_clinical.csv"
                        or r.get("Tissue", "").strip().lower() not in {"", "tumor"}):
                    raise ValueError(f"{location}: check clinical linkage and tissue")
                if source == "GSE54236":
                    # Keep only the historical classification label for this source.
                    event, months = "", None
                else:
                    if float(r["OS"]) != int(label):
                        raise ValueError(f"{location}: archived OS disagrees with label")
                    event = label
                    months = float(r["OS.time"]) * (12 if time_unit == "years" else 1)
                    stage = r.get("Stage", "").strip()
            if months is not None and (not math.isfinite(months) or months <= 0):
                raise ValueError(f"{location}: invalid follow-up")
            key = digest(sid)
            result.append(dict(
                sample_id=sid, patient_id=source + ":" + REPLICATES.get(key, key),
                cohort=source, batch=source,
                tissue="paired_ratio" if source == "GSE27150" else "hcc",
                vital_status="dead" if label == "1" else "alive",
                time_months="" if months is None else format(months, ".12g"),
                survival_event=event, split=split, stage=stage,
                label_verified=int(source != "GSE54236")))
    verify(result)
    if len(sources) != 39:
        raise ValueError("Unexpected E-TABM-36 archive count")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--folder", type=Path, help="Local root of the development archive")
    modes.add_argument("--verify-clinical", type=Path, help="Verify a complete development manifest only")
    parser.add_argument("--sdrf", type=Path, help="E-TABM-36.sdrf.txt, with original header")
    parser.add_argument("--time-unit", choices=("years","months"), help="Unit of GEO OS.time")
    parser.add_argument("--out", type=Path, help="New private output directory")
    args = parser.parse_args()
    if args.verify_clinical:
        if args.sdrf or args.out or args.time_unit:
            parser.error("Use --verify-clinical alone")
        verify(read_rows(args.verify_clinical))
        return
    if not (args.sdrf and args.out and args.time_unit):
        parser.error("With --folder, supply --sdrf, --time-unit and --out")
    rows = import_archive(args.folder, args.sdrf, args.time_unit)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "clinical.tsv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Private clinical.tsv created. Do not publish row-level data.")
    print("GSE54236 archived labels are unverified. OS time and survival event left blank.")
    print("Proxy patient IDs group three known technical repeats, two across train and val.")


if __name__ == "__main__":
    main()
