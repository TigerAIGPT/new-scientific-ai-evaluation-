import json, numpy as np
from rev_common import agg, ACTIONS, BUDGETS
d = json.load(open("results/rev_main.json"))
S = [str(s) for s in d["meta"]["seeds"]]
names = ["random","fixed-grid","uncertainty","uncertainty-snr","static-single","static-eig","info-gain"]
rng = np.random.default_rng(7)
def de(s,n,b): return np.array([r["depth_error"] for r in d["test"][s][n]["records"][str(b)]])
out = {"seed0": {}, "across": {}, "paired": {}, "hist": {}, "single_test": {}, "cost": {}}
print("== seed 20261207 full table")
for b in BUDGETS:
    for n in names:
        a = agg(d["test"][S[0]][n]["records"][str(b)]); out["seed0"][f"{b}|{n}"] = a
        print(b, f"{n:16s}", " ".join(f"{k}={v:.2f}" for k,v in a.items()))
print("== across 4 seeds: mean of per-seed means ± sd(ddof=1)")
for n in names:
    row = {}
    for b in BUDGETS:
        v = [de(s,n,b).mean() for s in S]; row[b] = (float(np.mean(v)), float(np.std(v,ddof=1)), [float(x) for x in v])
    out["across"][n] = row
    print(f"{n:16s}", {b:(round(row[b][0],2), round(row[b][1],2)) for b in BUDGETS}, [round(x,2) for x in row[25][2]])
print("== coverage/width across seeds at B=25")
for n in names:
    A=[agg(d["test"][s][n]["records"]["25"]) for s in S]
    out["across"][n]["cal25"]={k:float(np.mean([a[k] for a in A])) for k in ("dcov","rcov","width","res","median","postmean")}
    print(f"{n:16s}", {k:round(v,2) for k,v in out["across"][n]["cal25"].items()})
print("== paired bootstrap (pooled 480 scenarios; resample scenarios within seed), diff = A - B in mean depth error")
def paired(a,b,B=10000):
    diffs=[de(s,a,bud)-de(s,b,bud) for s in S for bud in [0]]
pairs=[("info-gain","random"),("info-gain","fixed-grid"),("info-gain","uncertainty-snr"),("info-gain","static-single"),("info-gain","static-eig"),("static-single","random"),("uncertainty-snr","static-single"),("fixed-grid","random")]
for a,b_ in pairs:
    for bud in BUDGETS:
        per=[de(s,a,bud)-de(s,b_,bud) for s in S]
        boots=[]
        for _ in range(10000):
            boots.append(np.mean([x[rng.integers(len(x),size=len(x))].mean() for x in per]))
        lo,hi=np.percentile(boots,[2.5,97.5]); m=float(np.mean([x.mean() for x in per]))
        out["paired"][f"{a}|{b_}|{bud}"]=(m,float(lo),float(hi))
        print(f"{a:16s} - {b_:16s} B={bud}: {m:+.2f} [{lo:+.2f},{hi:+.2f}]")
print("== action histograms, seed0 (3000 picks) and pooled")
for n in ["uncertainty","uncertainty-snr","info-gain","static-eig"]:
    for label,ss in (("seed0",S[:1]),("pooled",S)):
        acts=np.concatenate([np.array(d["test"][s][n]["actions"]).ravel() for s in ss]); c=np.bincount(acts,minlength=16)
        out["hist"][f"{n}|{label}"]=c.tolist()
        print(n,label,{f"{int(ACTIONS[i][0])}m/{int(ACTIONS[i][1])}Hz":(int(c[i]),round(100*c[i]/c.sum(),1)) for i in np.argsort(-c) if c[i]>0})
print("== single-action repeat, B=25: test (seed0) vs train")
for i in range(16):
    t=agg(d["test"][S[0]][f"single:{i}"]["records"]["25"]); out["single_test"][i]=t
    print(i,ACTIONS[i],"test %.2f (dcov %.2f, width %.1f)  train %.2f"%(t["mean"],t["dcov"],t["width"],d["single_action_train_B25"][f"single:{i}"]))
for n in names: out["cost"][n]=float(np.mean([d["test"][s][n]["wall_per_episode"] for s in S])); 
print({n:round(v,4) for n,v in out["cost"].items()})
out["static_eig_sequence"]=d["static_eig_sequence"]; out["static_single"]=d["static_single_train_choice"]
json.dump(out,open("results/analysis_main.json","w"),indent=1)
