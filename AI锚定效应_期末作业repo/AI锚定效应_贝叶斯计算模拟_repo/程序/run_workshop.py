"""One-command test, run and check; store actual local execution logs."""
from pathlib import Path
import subprocess,sys,os,time
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent/"结果"
def call(args,filename):
    start=time.perf_counter()
    r=subprocess.run([sys.executable,"-B",*args],cwd=ROOT,capture_output=True,encoding="utf-8",errors="replace",env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    s=f"Elapsed seconds: {time.perf_counter()-start:.3f}\nExit code: {r.returncode}\n{r.stdout}\n{r.stderr}"
    (OUT/filename).write_text(s,encoding="utf-8");print(s)
    if r.returncode:sys.exit(r.returncode)
if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    call(["-m","unittest","discover","-s","tests","-v"],"程序测试日志.txt")
    call(["run_simulation.py"],"正式运行日志.txt")
    call(["check_submission.py"],"提交核查.txt")
