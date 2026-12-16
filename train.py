"""Reconstructed HCNet training and prediction. See docs/training.md."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random

import numpy as np
import pandas as pd
import torch

from hcnet import HCNet


VIEWS = ("asymmetric", "weak-weak", "strong-weak", "shared-geometry",
         "non-geometric", "none")
FILES = ("samples.tsv", "images.npy", "gene_order.tsv")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_data(folder):
    # Read as strings to preserve identifiers, the original row order and blank OS fields.
    records = pd.read_csv(folder / "samples.tsv", sep="\t", dtype=str, keep_default_na=False)
    fields = {"sample_id", "patient_id", "cohort", "split", "batch", "event",
              "time_months", "survival_event"}
    if fields - set(records.columns):
        raise ValueError(f"Missing sample columns: {sorted(fields - set(records.columns))}")
    if "risk_score" in records.columns:
        raise ValueError("samples.tsv already contains risk_score")
    if records.sample_id.duplicated().any() or records.sample_id.str.strip().eq("").any():
        raise ValueError("sample_id must be unique and non-empty")
    if not records.split.isin(["train", "val", "test", "external"]).all():
        raise ValueError("Unknown split")
    for column in ("event", "time_months", "survival_event"):
        values = pd.to_numeric(records[column].replace("", np.nan), errors="raise")
        if not np.isfinite(values.dropna()).all():
            raise ValueError(f"Nonfinite {column}")
        if column == "time_months":
            if (values.dropna() < 0).any():
                raise ValueError("Negative observation time")
        elif not values.dropna().isin([0, 1]).all():
            raise ValueError(f"Expected 0 or 1 in {column}")
    array = np.load(folder / "images.npy", allow_pickle=False)
    if (array.dtype != np.float32 or array.ndim != 4 or array.shape[:2] != (len(records), 1)
            or array.shape[2] < 11 or array.shape[3] != 100 or not len(records)
            or not np.isfinite(array).all()):
        raise ValueError("Expected finite float32 images of shape (n_samples, 1, H>=11, 100)")
    genes = pd.read_csv(folder / "gene_order.tsv", sep="\t", dtype=str, keep_default_na=False)
    if math.ceil(len(genes) / 100) != array.shape[2]:
        raise ValueError("Image height does not match gene_order.tsv")
    return records, torch.from_numpy(array)


def geometry(x, strong, rng):
    
    return 


def corrupt(x, rng, noise):
    """Strong-view noise followed by occasional rectangular erasure."""
    y = x + 0.03 * torch.randn(x.shape, dtype=x.dtype, generator=noise)
    if rng.random() < 0.5:
        h, w = x.shape[-2:]
        # Match the array's aspect ratio approximately. Bound area after rounding.
        scale = math.sqrt(rng.uniform(0.02, 0.15))
        rh = max(1, round(h * scale))
        min_w, max_w = math.ceil(.02*h*w/rh), min(w, int(.15*h*w/rh))
        rw = min(max_w, max(min_w, round(w * scale)))
        top, left = rng.randint(0, h-rh), rng.randint(0, w-rw)
        y[..., top:top+rh, left:left+rw] = 0
    return y


def paired_views(x, mode, rng, noise):
    """Input and output stay on CPU until batched. Same sample in both branches."""
    if mode == "none":
        return x, x
    if mode == "non-geometric":
        return x, corrupt(x, rng, noise)
    student = geometry(x, mode == "strong-weak", rng)
    if mode == "shared-geometry":
        return student, corrupt(student, rng, noise)
    teacher = geometry(x, mode == "asymmetric", rng)
    if mode == "strong-weak":
        student = corrupt(student, rng, noise)
    elif mode == "asymmetric":
        teacher = corrupt(teacher, rng, noise)
    return student, teacher


def harrell_c(time, status, risk):
    """Higher risk should rank earlier deaths first. Tied scores get half credit."""
    credit, count = 0.0, 0
    for i in np.flatnonzero(status == 1):
        others = (time > time[i]) | ((time == time[i]) & (status == 0))
        scores = risk[others]
        credit += np.sum(risk[i] > scores) + .5 * np.sum(risk[i] == scores)
        count += len(scores)
    if count == 0:
        raise ValueError("No comparable validation survival pairs. Check the event and time fields.")
    return float(credit / count)


@torch.no_grad()
def score(model, images, device, batch_size):
    model.eval()
    y = torch.cat([model(x.to(device)).softmax(1)[:, 1].cpu()
                   for x in images.split(batch_size)]).numpy()
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite student predictions")
    return y


def fit(args, rows, images, hashes):
    labels = pd.to_numeric(rows.event.replace("", np.nan)).to_numpy(dtype=float)
    followup = pd.to_numeric(rows.time_months.replace("", np.nan)).to_numpy(dtype=float)
    status = pd.to_numeric(rows.survival_event.replace("", np.nan)).to_numpy(dtype=float)
    train = np.flatnonzero(rows.split.eq("train").to_numpy())
    valid = rows.split.eq("val").to_numpy()
    val = np.flatnonzero(valid & (followup > 0) & np.isfinite(status))
    if set(labels[train]) != {0, 1}:
        raise ValueError("Training requires both event classes and no missing training labels")
    # Check the validation set before starting the expensive training loop.
    harrell_c(followup[val], status[val], np.zeros(len(val)))
    print(f"Training N={len(train)}. Validation OS N={len(val)} of {int(valid.sum())}.")
    print(f"Focal class weights (0, 1): {args.alpha0}, {args.alpha1}. Views: {args.views}.")
    config = dict(ema_decay=args.ema, consistency_weight=args.consistency_weight,
                  gamma=args.gamma, alpha=(args.alpha0, args.alpha1),
                  reduction=16, dropout=0.3, attention=not args.no_attention)
    model = HCNet(**config).to(args.device)
    optimizer = torch.optim.AdamW(model.student.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    order = np.random.default_rng(args.seed)
    rng = random.Random(args.seed)
    noise = torch.Generator().manual_seed(args.seed)
    best, best_epoch = -math.inf, 0
    with (args.out / "history.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["epoch", "learning_rate", "total", "focal", "mse", "val_c_index",
                         "n_val_used", "new_best"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = np.zeros(3)
            indices = order.permutation(train)
            for start in range(0, len(train), args.batch_size):
                batch = indices[start:start+args.batch_size]
                pairs = [paired_views(images[i], args.views, rng, noise) for i in batch]
                weak, strong = (torch.stack(xs).to(args.device) for xs in zip(*pairs))
                targets = torch.as_tensor(labels[batch], dtype=torch.long, device=args.device)
                optimizer.zero_grad(set_to_none=True)
                result = model.loss(weak, strong, targets)
                if not torch.isfinite(result["total"]).item():
                    raise ValueError(f"Nonfinite training loss in epoch {epoch}")
                result["total"].backward()
                optimizer.step()
                model.update_teacher()
                losses += len(batch) * np.array([result[k].item() for k in
                                                 ("total", "classification", "consistency")])
            predictions = score(model, images[val], args.device, args.batch_size)
            val_c = harrell_c(followup[val], status[val], predictions)
            new_best = val_c > best
            writer.writerow([epoch, optimizer.param_groups[0]["lr"], *(losses / len(train)),
                             val_c, len(val), int(new_best)])
            f.flush()
            if new_best:
                best, best_epoch = val_c, epoch
                # Opening the stream in Python supports non-ASCII Windows directories.
                with (args.out / "best.pt").open("wb") as stream:
                    torch.save({"config": config, "weights": model.state_dict(),
                                "epoch": epoch, "validation_c_index": val_c,
                                "gene_order_sha256": hashes["gene_order.tsv"]}, stream)
            print(f"Epoch {epoch} | val C={val_c:.5f} | best epoch={best_epoch}", flush=True)
            schedule.step()
            if epoch - best_epoch >= args.patience:
                break
    return args.out / "best.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared data directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Skip training and score with this best.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha0", type=float, help="Focal weight for label 0. Required for training.")
    parser.add_argument("--alpha1", type=float, help="Focal weight for label 1. Required for training.")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--consistency-weight", type=float, default=1.0)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--views", choices=VIEWS, default="asymmetric")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.patience) < 1 or args.seed < 0:
        parser.error("Epochs, batch size, threads and patience must be positive. Seed must be >= 0.")
    if not args.checkpoint:
        if any(a is None or a <= 0 for a in (args.alpha0, args.alpha1)):
            parser.error("Provide positive --alpha0 and --alpha1 explicitly for training.")
        if any(not math.isfinite(v) for v in vars(args).values() if isinstance(v, float)):
            parser.error("Parameters must be finite.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    args.out.mkdir(parents=True, exist_ok=True)
    rows, images = load_data(args.data)
    hashes = {name: digest(args.data / name) for name in FILES}
    run = {"mode": "inference" if args.checkpoint else "training",
           "reference_implementation": True, "arguments": vars(args),
           "python": platform.python_version(), "torch": str(torch.__version__),
           "numpy": np.__version__, "pandas": pd.__version__, "input_sha256": hashes,
           "source_sha256": {name: digest(Path(__file__).with_name(name))
                             for name in ("hcnet.py", "train.py")}}
    path = args.checkpoint or fit(args, rows, images, hashes)
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if hashes["gene_order.tsv"] != state["gene_order_sha256"]:
        raise ValueError("The gene order file differs from the checkpoint. Reuse the training map.")
    model = HCNet(**state["config"])
    model.load_state_dict(state["weights"], strict=True)
    rows["risk_score"] = score(model.to(args.device), images, args.device, args.batch_size)
    diagnostics = []
    for (part, source), sub in rows.groupby(["split","cohort"]):
        scores = sub.risk_score.to_numpy()
        magnitude = images[sub.index.to_numpy()].abs().numpy()
        extreme = float(np.mean((scores <= 1e-6) | (scores >= 1-1e-6)))
        flag = len(scores)>1 and (len(np.unique(scores))<2 or extreme >= 0.95)
        if flag:
            print(f"WARNING {part}/{source}: near-boundary or constant scores. "
                  "Check gene units, scale and preprocessing before interpreting results.")
        diagnostics.append(dict(split=part, cohort=source, n=len(sub),
                 abs_input_p99=np.quantile(magnitude,.99), abs_input_max=magnitude.max(),
                 distinct_scores=len(np.unique(scores)), min_score=scores.min(),
                 max_score=scores.max(), fraction_near_boundary=extreme, check_scale=flag))
    pd.DataFrame(diagnostics).to_csv(args.out/"score_checks.tsv",sep="\t",index=False)
    rows.to_csv(args.out / "predictions.tsv", sep="\t", index=False, float_format="%.9g")
    run.update(checkpoint_sha256=digest(path), best_epoch=state["epoch"],
               validation_c_index=state["validation_c_index"], model=state["config"])
    manifest = "inference.json" if args.checkpoint else "training.json"
    (args.out / manifest).write_text(json.dumps(run, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} continuous scores. Checkpoint: {path}.")


if __name__ == "__main__":
    main()
