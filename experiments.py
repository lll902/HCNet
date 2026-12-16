"""Run new repeated-split, order, component, or held-out-cohort analyses.

All configurations are prospective. Pass a fresh directory for each invocation.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd
from build_inputs import clinical

ROOT = Path(__file__).resolve().parent


def designs(a):
    if a.study=="components":
        for key, opts in [("full", []), ("no_consistency", ["--consistency-weight","0"]),
                          ("no_attention",["--no-attention"]), ("weak_weak",["--views","weak-weak"]),
                          ("reversed",["--views","strong-weak"]), ("same_geometry",["--views","shared-geometry"]),
                          ("noise_erasure",["--views","non-geometric"]), ("no_augmentation",["--views","none"])]:
            yield key, a.seed, [], opts
    elif a.study=="orders":
        yield "full", a.seed, [], []
        for v in a.seeds:
            yield f"order_{v}", a.seed, ["--shuffle-order",str(v)], []
    elif a.study=="splits":
        for v in a.seeds:
            yield f"split_{v}", v, [], []
    else:
        records = clinical(a.clinical)
        if (records.split=="external").any():
            raise ValueError("Prepare only the intended development cohorts for leave-one-dataset-out runs")
        for i, label in enumerate(sorted(set(records.cohort))):
            yield f"fold_{i+1:02d}", a.seed, ["--holdout",label], []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["expression","clinical","genes","out"]:
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--study",choices=["components","orders","splits","lodo"],required=True)
    p.add_argument("--layout", choices=["genius","listed"],required=True)
    p.add_argument("--combat", choices=["numpy","sva","none"],required=True)
    p.add_argument("--split", choices=["fixed","grouped"],required=True)
    p.add_argument("--alpha0",required=True,type=float)
    p.add_argument("--alpha1",required=True,type=float)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--seeds",nargs="+",type=int)
    p.add_argument("--device",default="cpu")
    p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--rule",choices=["fixed","train-youden","cohort-median"],required=True)
    p.add_argument("--threshold",type=float)
    p.add_argument("--rscript",default=shutil.which("Rscript"))
    p.add_argument("--bootstrap",type=int,default=0,help="Survival bootstrap draws for each run")
    p.add_argument("--plan-only",action="store_true")
    a=p.parse_args()
    if (a.rule=="fixed")!=(a.threshold is not None):
        p.error("Give a threshold only for the fixed rule")
    if a.study in ["splits","lodo"] and a.split!="grouped":
        p.error("Splits and leave-one-dataset-out require grouped partitions")
    if (a.study in ["splits","orders"]) != bool(a.seeds) or len(set(a.seeds or []))!=len(a.seeds or []):
        p.error("Give distinct --seeds for splits/orders only")
    if not a.rscript and not a.plan_only:
        p.error("Supply a valid --rscript path")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("Choose a fresh output directory")
    a.out.mkdir(parents=True,exist_ok=True)
    classification, survival = [], []
    plan = {}
    for name, seed, build, options in designs(a):
        path = a.out/name
        data = a.out/("common" if a.study=="components" else name)/"prepared"
        train = path/"training"
        todo = []
        def add(script, *args):
            todo.append([sys.executable,str(ROOT/script),*map(str,args)])
        if a.study!="components" or name=="full":
            add("build_inputs.py","--clinical",a.clinical,"--genes",a.genes,"--layout",a.layout,
                "--expression",a.expression,"--split",a.split,"--combat",a.combat,"--seed",seed,
                "--out",data,*build)
        add("train.py","--data",data,"--seed",seed,"--epochs",a.epochs,"--device",a.device,
            "--alpha0",a.alpha0,"--alpha1",a.alpha1,"--out",train,*options)
        add("evaluate.py","--predictions",train/"predictions.tsv","--out",path/"classification",
            "--rule",a.rule,*(["--threshold",a.threshold] if a.threshold is not None else []))
        todo.append([str(a.rscript or "Rscript"),"--vanilla","survival_analysis.R",
                     "training/predictions.tsv","survival",str(a.bootstrap)])
        plan[name]=todo
    (a.out/"plan.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf-8")
    if a.plan_only:
        print("Planned",len(plan),"runs. The final R step runs inside each run directory.")
        return
    for name,todo in plan.items():
        path = a.out/name
        path.mkdir(exist_ok=True)
        print("Starting",name,flush=True)
        for command in todo[:-1]:
            subprocess.run(command, check=True)
        shutil.copyfile(ROOT/"survival_analysis.R",path/"survival_analysis.R")
        subprocess.run(todo[-1],cwd=path,check=True)
        for kind, file, coll in [("classification","classification.tsv",classification),
                                 ("survival","metrics.tsv",survival)]:
            frame=pd.read_csv(path/kind/file,sep="\t")
            frame.insert(0,"run",name)
            if a.study=="lodo":
                line=todo[0]
                frame.insert(1,"held_out",line[line.index("--holdout")+1])
            coll.append(frame)
            pd.concat(coll,ignore_index=True).to_csv(a.out/(kind+"_all.tsv"),index=False,
                                                      sep="\t",float_format="%.12g")
    print("All runs complete. For leave-one-dataset-out evaluation use only each test group.")


if __name__=="__main__":
    main()
