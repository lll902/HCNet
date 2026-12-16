"""Exercise the pipeline with artificial expression data. No research data needed."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def simulated_data(folder, stress_scales=False):
    rng = np.random.default_rng(2026)
    folder.mkdir(parents=True)
    genes = np.array([f"SYN{i:05d}" for i in range(1237)])
    gene_table = pd.DataFrame(dict(gene_id=genes,chromosome=rng.choice(["1","2","4","X"],len(genes)),
                                   start=np.arange(1,len(genes)+1)*257))
    gene_table.sample(frac=1,random_state=17).to_csv(folder/"genes.tsv",sep="\t",index=False)
    samples, sources = [], []
    for h, (source,mode) in enumerate([("Cohort_A","rma"),("Cohort_B","log2_ratio"),
                                        ("External_C","counts"),("External_D","tpm")]):
        ids, events = [], []
        for part,n in ([("train",42),("val",12),("test",6)] if h < 2 else [("external",32)]):
            for i in range(n):
                sid = f"{source}_{part}_{i:03d}"
                y = int(i%2==1)
                months = (8+2*(i%20) if y else 65+i%11)
                ids.append(sid)
                events.append(y)
                samples.append(dict(sample_id=sid,patient_id="P_"+sid,cohort=source,
                    batch=source,split=part,tissue="paired_ratio" if h==1 else "hcc",
                    vital_status="dead" if y else "alive",time_months=months,
                    survival_event=y,stage=["I","II","III","IV"][(i//2)%4]))
        subset = genes[h*13:len(genes)-h*2]
        if h==0:
            subset = np.append(subset, subset[:6])  # multiple probe sets
        # Include off-panel transcription in the library denominator. The selected
        # genes form a subset of a simulated assay, not an entire transcriptome.
        n_panel = len(subset)
        if h>=2 and not stress_scales:
            subset = np.append(subset, [f"OFFPANEL{i:05d}" for i in range(1536)])
        feature = [f"F{i:05d}" for i in range(len(subset))]
        pd.DataFrame(dict(feature_id=feature,gene_id=subset,
                          length_bp=rng.integers(400,4100,len(feature)))).to_csv(
                            folder/f"{source}_map.tsv",sep="\t",index=False)
        a = rng.normal(size=(len(subset),len(ids)))
        a[40:100] += np.array(events)*0.6
        a[n_panel:] += 4.8  # synthetic high-abundance background, outside the layout
        if mode=="rma":
            a += 6.0
        if mode=="counts":
            a = np.rint(np.exp(a+3))
        if mode=="tpm":
            a = np.exp(a)
            a *= 1e6 / a.sum(axis=0)
        if h==1:
            a[200,2] = np.nan
        f = pd.DataFrame(a,columns=ids)
        f.insert(0,"feature_id",feature)
        f.to_csv(folder/f"{source}.tsv",sep="\t",index=False,float_format="%.10g")
        sources.append(dict(source=source,mode=mode,matrix=f"{source}.tsv",mapping=f"{source}_map.tsv"))
    pd.DataFrame(samples).to_csv(folder/"clinical.tsv",index=False,sep="\t")
    pd.DataFrame(sources).to_csv(folder/"sources.tsv",index=False,sep="\t")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--rscript", default=shutil.which("Rscript"))
    ap.add_argument("--python-only", action="store_true", help="Skip optional R survival and benchmark checks")
    ap.add_argument("--combat", choices=["numpy","sva"],default="numpy")
    ap.add_argument("--stress-scales",action="store_true",
                    help="Use a small RNA library denominator to illustrate scale mismatch")
    a = ap.parse_args()
    if not a.python_only and not a.rscript:
        ap.error("Supply --rscript with the path to Rscript or use --python-only")
    w = a.out.resolve()
    if w.exists() and any(w.iterdir()):
        ap.error("Choose a new or empty destination")
    w.mkdir(parents=True, exist_ok=True)
    raw, mapped, data, run = w/"source", w/"mapped", w/"prepared", w/"run"
    simulated_data(raw,a.stress_scales)
    commands = []

    def step(script, *args):
        exe = a.rscript if script.endswith(".R") else sys.executable
        # Keep all R arguments relative on Windows, including on a non-ASCII user path.
        if script.endswith(".R"):
            shutil.copyfile(ROOT/script, w/script)
            cmd = [str(exe),"--vanilla", script,
                   *(str(v.relative_to(w)) if isinstance(v,Path) else str(v) for v in args)]
        else:
            cmd = [str(exe),str(ROOT/script),*map(str,args)]
        commands.append(cmd)
        print("Running",script,flush=True)
        subprocess.run(cmd,check=True,cwd=w if script.endswith(".R") else ROOT)

    step("prepare_expression.py","--manifest",raw/"sources.tsv","--out",mapped)
    step("build_inputs.py","--expression",mapped/"expression.tsv","--clinical",raw/"clinical.tsv",
         "--genes",raw/"genes.tsv","--layout","genius","--combat",a.combat,"--split","fixed","--out",data)
    images = np.load(data/"images.npy",allow_pickle=False)
    obs = np.load(data/"measured.npy",allow_pickle=False)
    arr = images.reshape(len(images),-1)
    assert images.shape==(184,1,13,100)
    assert not arr[:,1237:].any() and not arr[:,:1237][~obs].any()
    assert np.isfinite(arr).all()
    audit = pd.read_csv(data/"parameters.tsv",sep="\t")
    assert audit.groupby("split").combat.apply(lambda x: (x=="adjusted").sum()).min()>1000
    step("train.py","--data",data,"--out",run,"--alpha0",0.75,"--alpha1",0.25,
         "--device","cpu","--epochs",2,"--batch-size",16,"--seed",42)
    step("train.py","--data",data,"--out",w/"replay","--checkpoint",run/"best.pt","--batch-size",16)
    assert (run/"predictions.tsv").read_bytes() == (w/"replay"/"predictions.tsv").read_bytes()
    if not a.stress_scales:
        check = pd.read_csv(run/"predictions.tsv",sep="\t")
        assert check.groupby(["split","cohort"]).risk_score.nunique().min() > 1
    step("evaluate.py","--predictions",run/"predictions.tsv","--out",w/"classification","--rule","cohort-median")
    with (w/"classification"/"classification.tsv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f,delimiter="\t")))==5
    if not a.python_only:
        step("survival_analysis.R",run/"predictions.tsv",w/"survival",0)
        step("benchmarks.R",data,w/"benchmark_check",42,"--check-inputs")
        assert (w/"survival"/"km.pdf").stat().st_size>1000
    (w/"commands.json").write_text(json.dumps(commands,indent=2)+"\n",encoding="utf-8")
    print("PASS: simulated data only. These are not manuscript results.")


if __name__ == "__main__":
    main()
