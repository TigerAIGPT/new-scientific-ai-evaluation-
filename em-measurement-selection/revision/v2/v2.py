"""Task version 2: absolute noise floor + extended action space.
noise sd per component = sqrt((eta*|y|)^2 + s0^2)/sqrt(2); 36 actions (6 offsets x 6 frequencies).
Question: with a floor, does the best configuration depend on the target, and does adapting to data pay?"""
import sys, json, time
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", ".."))
from em_env import AIR_RES, WEATHERED_RES, HOST_RES, BASEMENT_RES, WEATHERED_THICK, TARGET_THICK, forward
OFF = [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]; FRQ = [100.0, 400.0, 1600.0, 6400.0, 25600.0, 102400.0]
ACT = [(o, f) for f in FRQ for o in OFF]; NA = len(ACT); offs = [a[0] for a in ACT]; frs = [a[1] for a in ACT]
DG = np.arange(20.0, 92.5, 2.5); RG = np.geomspace(1.0, 30.0, 12); NC = len(DG) * len(RG)
ETA = 0.03; S0 = float(sys.argv[1]) if len(sys.argv) > 1 else 5e-9; TAG = sys.argv[2] if len(sys.argv) > 2 else "floor"
def resp(d, r): return forward([0.0, WEATHERED_THICK, d, d + TARGET_THICK], [AIR_RES, WEATHERED_RES, HOST_RES, r, BASEMENT_RES], offs, frs)
T = np.array([resp(float(d), float(r)) for d in DG for r in RG])                    # (NC, NA)
def var(y): return (ETA * np.abs(y)) ** 2 + S0 ** 2
def draw(mu, rng): return mu + np.sqrt(var(mu) / 2) * (rng.standard_normal(np.shape(mu)) + 1j * rng.standard_normal(np.shape(mu)))
def post(chi): w = np.exp(-0.5 * (chi - chi.min(axis=-1, keepdims=True))); return w / w.sum(axis=-1, keepdims=True)
def ent(chi): p = post(chi); return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=-1)
FAM = {"train": ((25, 55), (1, 7)), "dev": ((25, 55), (7, 20)), "test": ((55, 90), (7, 20)), "shallow-weak-deep-mix": ((25, 90), (7, 20))}
def scen(seed, fam, n=120):
    rng = np.random.default_rng(seed); (d0, d1), (r0, r1) = FAM[fam]
    return [(float(rng.uniform(d0, d1)), float(np.exp(rng.uniform(np.log(r0), np.log(r1))))) for _ in range(n)]
def batch_seq(Tn=25, n_mc=400, seed=4242):
    rng = np.random.default_rng(seed); th = rng.integers(NC, size=n_mc); chi = np.zeros((n_mc, NC)); seq = []
    def sim(a): y = draw(T[th, a], rng); return np.abs(T[None, :, a] - y[:, None]) ** 2 / var(y)[:, None]
    for _ in range(Tn):
        a = int(np.argmin([np.mean([ent(chi + sim(a)).mean() for _ in range(2)]) for a in range(NA)])); chi = chi + sim(a); seq.append(a)
    return seq
def episode(sc, pol, i, seq=None, n_mc=24):
    rn = np.random.default_rng(1000 + i); rp = np.random.default_rng(5000 + i)
    truth = resp(*sc); chi = np.zeros(NC); acts = []; out = {}
    for t in range(1, 26):
        if pol == "random": a = int(rp.integers(NA))
        elif pol == "seq": a = seq[(t - 1) % len(seq)]
        else:
            p = post(chi)
            if pol == "var-norm":
                ez = p @ T; v = np.maximum(p @ (np.abs(T) ** 2) - np.abs(ez) ** 2, 0); a = int(np.argmax(v / var(ez)))
            else:                                                                   # greedy information gain
                th = rp.choice(NC, size=n_mc, p=p); y = draw(T[th], rp)             # (n_mc, NA)
                c = chi[None, None, :] + np.abs(T.T[None, :, :] - y[:, :, None]) ** 2 / var(y)[:, :, None]   # (n_mc, NA, NC)
                a = int(np.argmin(ent(c).mean(axis=0)))
        y = draw(truth[a], rn); chi = chi + np.abs(T[:, a] - y) ** 2 / var(y); acts.append(a)
        if t in (10, 15, 25):
            p = post(chi).reshape(len(DG), len(RG)); k = np.unravel_index(np.argmax(p), p.shape); pd = p.sum(1); c = np.cumsum(pd)
            lo, hi = DG[min(int(np.searchsorted(c, 0.05)), len(DG) - 1)], DG[min(int(np.searchsorted(c, 0.95)), len(DG) - 1)]
            out[t] = dict(err=abs(DG[k[0]] - sc[0]), cov=bool(lo <= sc[0] <= hi), w=float(hi - lo))
    return out, acts
def run(scs, pol, seq=None):
    R = [episode(sc, pol, i, seq) for i, sc in enumerate(scs)]
    return {b: dict(err=float(np.mean([r[0][b]["err"] for r in R])), cov=float(np.mean([r[0][b]["cov"] for r in R])), w=float(np.mean([r[0][b]["w"] for r in R])),
                    errs=[r[0][b]["err"] for r in R]) for b in (10, 15, 25)}, [r[1] for r in R]
if __name__ == "__main__":
    t0 = time.time(); res = {"s0": S0, "actions": ACT, "single": {}}
    for fam in ("train", "dev", "test"):
        scs = scen(20261207, fam)
        res["single"][fam] = [run(scs, "seq", [a])[0][25]["err"] for a in range(NA)]
        o = np.argsort(res["single"][fam])[:4]; print(fam, "best single:", [(ACT[k], round(res["single"][fam][k], 2)) for k in o], flush=True)
    a_train = int(np.argmin(res["single"]["train"])); bs = batch_seq(); res["static_single"] = a_train; res["batch_seq"] = bs
    print("train-chosen single", ACT[a_train], "| batch design uses", sorted({ACT[a] for a in bs}), round(time.time() - t0), "s", flush=True)
    res["runs"] = {}
    for seed in (20261207, 20261208, 20261209, 20261210):
        for fam in ("train", "dev", "test"):
            scs = scen(seed, fam); row = {}
            for name, pol, seq in (("random", "random", None), ("static-single", "seq", [a_train]), ("static-batch", "seq", bs), ("var-norm", "var-norm", None), ("info-gain", "ig", None)):
                r, acts = run(scs, pol, seq); row[name] = r
                if name in ("info-gain", "var-norm"): row[name + "_actions"] = acts
            res["runs"][f"{seed}|{fam}"] = row
            print(seed, fam, {n: tuple(round(v[b]["err"], 2) for b in (10, 15, 25)) for n, v in row.items() if not n.endswith("_actions")}, round(time.time() - t0), "s", flush=True)
            json.dump(res, open(f"v2_{TAG}.json", "w"))
