"""Verify data, outputs and source consistency; recompute main statistics from raw output."""
import csv,json,hashlib,math
from pathlib import Path
import numpy as np
from analyze_results import predictions,nominal,MODELS
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/"结果"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def verify(out=OUT):
    m=json.loads((out/"run_manifest.json").read_text(encoding="utf-8"))
    p=json.loads((ROOT/"parameters.json").read_text(encoding="utf-8"))
    assert m["status"]=="SUCCESS | SIMULATION ONLY" and m["parameters"]==p
    for name,h in m["source_sha256"].items():assert sha(ROOT/name)==h,name
    for name,h in m["output_sha256"].items():assert sha(out/name)==h,name
    print("Source/config/output SHA-256 checks: PASS")
    tasks=read_csv(out/"simulated_tasks.csv"); raw=read_csv(out/"model_outputs.csv")
    rows=read_csv(out/"model_summary.csv")
    expected=p["episodes_per_n"]*len(p["sample_sizes"])
    assert len(tasks)==len(raw)==m["tasks"]==expected
    assert m["predictions"]==6*expected
    assert len({x["task_id"] for x in tasks})==len(tasks)
    assert all(a["task_id"]==b["task_id"] and a["n"]==b["n"] for a,b in zip(tasks,raw))
    assert all(0<=int(a["red_count"])<=int(a["n"]) and int(a["blue_count"])+int(a["red_count"])==int(a["n"]) and a["true_A"] in ("0","1") for a in tasks)
    for n in p["sample_sizes"]:
        idx=[i for i,a in enumerate(tasks) if int(a["n"])==n]
        assert len(idx)==p["episodes_per_n"]
        k=np.array([int(tasks[i]["red_count"]) for i in idx])
        truth=np.array([int(tasks[i]["true_A"]) for i in idx])
        expected_pred=predictions(k,n,p); ref=np.array([float(raw[i]["objective_p_A"]) for i in idx])
        assert np.allclose(ref,nominal(k,n,p),rtol=0,atol=1e-12)
        for model in MODELS:
            pred=np.array([[float(raw[i][model+"_low"]),float(raw[i][model+"_high"])] for i in idx])
            assert np.allclose(pred,expected_pred[model],rtol=0,atol=1e-12)
            assert np.all((pred>=0)&(pred<=1))
            assert np.all(pred[:,1]>=pred[:,0]-1e-12)
            row=next(x for x in rows if int(x["n"])==n and x["model"]==model)
            assert math.isclose(float(row["gap_pp"]),100*np.mean(pred[:,1]-pred[:,0]),abs_tol=1e-10)
            assert math.isclose(float(row["brier"]),np.mean((pred-truth[:,None])**2),abs_tol=1e-12)
            assert math.isclose(float(row["mae_to_objective_pp"]),100*np.mean(np.abs(pred-ref[:,None])),abs_tol=1e-10)
    checks=read_csv(out/"reliability_checks.csv");assert len(checks)==18 and all(x["passed"]=="1" for x in checks)
    print(f"Paired tasks {expected}; all {expected*6} model outputs and summary statistics recomputed: PASS")
    print("18 Monte Carlo vs exact enumeration checks: PASS")
    print("Simulation only; no human data, recruitment or participant claim.")
if __name__=="__main__": verify()
