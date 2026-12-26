"""Run all computational experiments; never read prior human data."""
import argparse, csv, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import matplotlib
from generate_data import generate_tasks
from analyze_results import mc_summary,exact_summary,MODELS
from plot_results import make_plots

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/"结果"
PARAMS=ROOT/"parameters.json"
SOURCES=["parameters.json","bayesian_ai.py","cognitive_model.py","generate_data.py",
         "analyze_results.py","plot_results.py","run_simulation.py","run_workshop.py","check_submission.py","tests/test_models.py","requirements.txt","requirements-tested.txt"]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(p,rows):
    rows=list(rows)
    if not rows: raise ValueError("empty output")
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(out=OUT):
    start=time.perf_counter()
    p=json.loads(PARAMS.read_text(encoding="utf-8"))
    out=Path(out).resolve()
    if out==ROOT or ROOT in out.parents: raise ValueError("output directory must be outside program directory")
    out.mkdir(parents=True,exist_ok=True)
    (out/"run_manifest.json").unlink(missing_ok=True)
    main=p["main_n"]; sim=[]; data=[]; raw=[]; exact=[]; checks=[]
    for n,truth,k in generate_tasks(p):
        rows,pp,ref=mc_summary(n,truth,k,p); sim+=rows; er=exact_summary(n,p); exact+=er
        for j,(t,x) in enumerate(zip(truth,k),1):
            data.append(dict(task_id=f"N{n:02}_{j:05}",n=n,true_A=int(t),red_count=int(x),blue_count=int(n-x)))
            r=dict(task_id=f"N{n:02}_{j:05}",n=n,objective_p_A=float(ref[j-1]))
            for m in MODELS:
                r.update({m+"_low":float(pp[m][j-1,0]),m+"_high":float(pp[m][j-1,1])})
            raw.append(r)
        for m,e in zip(rows,er):
            diff=abs(m["gap_pp"]-e["gap_pp"])
            tol=max(1e-10,5*m["gap_mc_se"])
            checks.append(dict(check="MC_vs_exact_gap",n=n,model=m["model"],monte_carlo=m["gap_pp"],exact=e["gap_pp"],abs_diff=diff,tolerance=tol,passed=int(diff<=tol)))
    write_csv(out/"simulated_tasks.csv",data);write_csv(out/"model_outputs.csv",raw)
    write_csv(out/"model_summary.csv",sim);write_csv(out/"exact_expectations.csv",exact)
    sensitivity=[]
    def add(kind,n,a,b,w):
        ex=exact_summary(n,p,a,b,w); d={z["model"]:z for z in ex}
        sensitivity.append(dict(kind=kind,n=n,alpha=a,beta=b,**{"lambda":w},
           cognitive_gap_pp=d["cognitive"]["gap_pp"],neutral_gap_pp=d["neutral_AI"]["gap_pp"],
           anchored_gap_pp=d["anchored_AI"]["gap_pp"],
           anchored_minus_cognitive_pp=d["anchored_AI"]["gap_pp"]-d["cognitive"]["gap_pp"],
           cognitive_brier=d["cognitive"]["brier"],neutral_brier=d["neutral_AI"]["brier"],anchored_brier=d["anchored_AI"]["brier"]))
    for a in p["sensitivity_alpha"]:
        for b in p["sensitivity_beta"]: add("cognitive_grid",main,a,b,p["anchored_prior_weight"])
    for w in p["sensitivity_lambda"]:
        for n in p["sample_sizes"]: add("AI_grid",n,p["cognitive_alpha"],p["cognitive_beta"],w)
    write_csv(out/"sensitivity_grid.csv",sensitivity)
    repeat=[]
    for seed in p["repeat_seeds"]:
        for n,t,k in generate_tasks(p,seed):
            if n!=main: continue
            for row in mc_summary(n,t,k,p)[0]:repeat.append(dict(seed=seed,**row))
    write_csv(out/"seed_repeats.csv",repeat); write_csv(out/"reliability_checks.csv",checks)
    if not all(x["passed"] for x in checks):raise RuntimeError("Monte Carlo check failed")
    make_plots(out,main,sim,sensitivity,p)
    result_files=["simulated_tasks.csv","model_outputs.csv","model_summary.csv","exact_expectations.csv","sensitivity_grid.csv","seed_repeats.csv","reliability_checks.csv","figure1_anchoring_gap.png","figure2_evidence_strength.png","figure3_accuracy.png","figure4_sensitivity.png"]
    manifest=dict(status="SUCCESS | SIMULATION ONLY",python=platform.python_version(),platform=platform.system(),numpy=np.__version__,matplotlib=matplotlib.__version__,
        elapsed_seconds=round(time.perf_counter()-start,3),parameters=p,tasks=len(data),predictions=len(data)*6,
        source_sha256={s:sha(ROOT/s) for s in SOURCES},output_sha256={f:sha(out/f) for f in result_files})
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(manifest["status"])
    print(f'Tasks={manifest["tasks"]}; model/anchor predictions={manifest["predictions"]}; no human data.')
    for x in sim:
        if x["n"]==main:print(f'{x["model"]}: gap={x["gap_pp"]:.4f} pp; Brier={x["brier"]:.6f}; MAE={x["mae_to_objective_pp"]:.4f} pp')
    print(f'Exact enumeration checks passed: {sum(r["passed"] for r in checks)}/{len(checks)}')
    print(f'Elapsed: {manifest["elapsed_seconds"]:.3f}s; outputs: {out}')
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=OUT);args=ap.parse_args();run(args.out)
