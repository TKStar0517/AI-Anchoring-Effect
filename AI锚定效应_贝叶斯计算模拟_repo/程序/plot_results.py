"""Publication-friendly labels in English for portability (no Chinese font dependency)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from analyze_results import MODELS
LABEL={"cognitive":"Cognitive model","neutral_AI":"Neutral-prior AI","anchored_AI":"Anchored-prior AI"}
COLORS={"cognitive":"#536982","neutral_AI":"#168780","anchored_AI":"#bd6544"}

def make_plots(out,main,mc,sensitivity,params):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":160,"savefig.dpi":220})
    def save(fig,name):
        fig.tight_layout(pad=1.2); fig.savefig(out/name,bbox_inches="tight"); plt.close(fig)
    rows=[r for r in mc if r["n"]==main]
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),gridspec_kw={"width_ratios":[1.15,1]})
    for i,r in enumerate(rows):
        c=COLORS[r["model"]]
        axs[0].plot([0,1],[r["mean_low_pct"],r["mean_high_pct"]],"o-",color=c,lw=2.4,label=LABEL[r["model"]])
        axs[1].bar(i,r["gap_pp"],color=c,width=.65)
        axs[1].text(i,r["gap_pp"]+1.2,f'{r["gap_pp"]:.2f}',ha="center",fontsize=10)
    axs[0].set(xticks=[0,1],xticklabels=["Low anchor (25%)","High anchor (75%)"],ylabel="Mean estimated P(A) (%)",title="Identical evidence, different anchors")
    axs[0].legend(frameon=False,fontsize=9,loc="upper left")
    axs[1].set(xticks=range(3),xticklabels=["Cognitive","Neutral AI","Anchored AI"],ylabel="High − low (percentage points)",title="Anchoring gap")
    axs[1].set_ylim(0,max(r["gap_pp"] for r in rows)*1.2+2)
    fig.suptitle(f"Simulated decisions | n={main} draws, {params['episodes_per_n']:,} paired tasks",fontweight="bold")
    save(fig,"figure1_anchoring_gap.png")

    fig,ax=plt.subplots(figsize=(8.2,4.6))
    for m in MODELS:
        r=[x for x in mc if x["model"]==m]
        ax.plot([i["n"] for i in r],[i["gap_pp"] for i in r],"o-",lw=2.2,color=COLORS[m],label=LABEL[m])
    ax.set(xlabel="Number of draws (evidence)",ylabel="Anchoring gap (percentage points)",title="Effect of accumulating evidence")
    ax.set_xticks(params["sample_sizes"]);ax.legend(frameon=False)
    save(fig,"figure2_evidence_strength.png")

    fig,axs=plt.subplots(1,2,figsize=(10.4,4.1))
    labels=["Cognitive","Neutral AI","Anchored AI"]
    for ax,key,title,yl in [(axs[0],"brier","Predictive error","Brier score (lower is better)"),(axs[1],"mae_to_objective_pp","Deviation from objective posterior","Mean absolute deviation (pp)")]:
        vals=[r[key] for r in rows]
        ax.bar(range(3),vals,color=[COLORS[r["model"]] for r in rows],width=.67)
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.035+.000001,f"{v:.4f}" if key=="brier" else f"{v:.2f}",ha="center",fontsize=10)
        ax.set(xticks=range(3),xticklabels=labels,title=title,ylabel=yl)
        ax.set_ylim(0,max(vals)*1.24+.000001)
    fig.suptitle(f"Judgment accuracy | {main} observed draws",fontweight="bold")
    save(fig,"figure3_accuracy.png")

    fig,axs=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw={"width_ratios":[1,1.12]})
    aa=params["sensitivity_alpha"]; bb=params["sensitivity_beta"]
    d={(r["alpha"],r["beta"]):r["anchored_minus_cognitive_pp"] for r in sensitivity if r["kind"]=="cognitive_grid"}
    arr=np.array([[d[a,b] for a in aa] for b in bb]); lim=max(abs(arr.min()),abs(arr.max()),.001)
    im=axs[0].imshow(arr,aspect="auto",origin="lower",cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
    for i in range(len(bb)):
        for j in range(len(aa)):axs[0].text(j,i,f"{arr[i,j]:.1f}",ha="center",va="center",fontsize=8,color="white" if abs(arr[i,j])>lim*.55 else "#111111")
    axs[0].set(xticks=range(len(aa)),xticklabels=[str(x) for x in aa],yticks=range(len(bb)),yticklabels=[str(x) for x in bb],xlabel="Cognitive anchor weight (alpha)",ylabel="Evidence weight (beta)",title=f"Anchored AI − cognitive gap (n={main})")
    fig.colorbar(im,ax=axs[0],label="Difference (pp)",shrink=.83)
    ll=params["sensitivity_lambda"]; nn=params["sample_sizes"]
    q={(r["lambda"],r["n"]):r["anchored_gap_pp"] for r in sensitivity if r["kind"]=="AI_grid"}
    arr2=np.array([[q[w,n] for n in nn] for w in ll])
    im2=axs[1].imshow(arr2,aspect="auto",origin="lower",cmap="YlOrRd",vmin=0)
    axs[1].set(xticks=range(len(nn)),xticklabels=nn,yticks=range(len(ll)),yticklabels=[str(x) for x in ll],xlabel="Number of draws",ylabel="AI anchor weight (lambda)",title="AI sensitivity to prior and evidence")
    fig.colorbar(im2,ax=axs[1],label="Gap (pp)",shrink=.83)
    fig.suptitle("Sensitivity analysis | exact expected values",fontweight="bold")
    save(fig,"figure4_sensitivity.png")
