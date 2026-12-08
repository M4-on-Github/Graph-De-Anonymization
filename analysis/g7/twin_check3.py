# Check of G7 (1c): why do the two-feature twin rows F110000 / F011000 give different anchor lists?
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from src.baselines import composite_centrality as cc
pair = Path("runs/sweep_nominal/cit-HepTh_b10_s0")
Ga, Gu, truth, stats = cc.load_pair(pair)
na, nu = sorted(Ga.nodes()), sorted(Gu.nodes())
Fa = cc.fingerprint_cached(Ga, na, pair / "G1.edgelist", verbose=False, label="G1")
Fu = cc.fingerprint_cached(Gu, nu, pair / "G2.edgelist", verbose=False, label="G2")
print("dtype", Fa.dtype, "deg==ego columns bit-equal:", bool((Fa[:,0]==Fa[:,2]).all() and (Fu[:,0]==Fu[:,2]).all()))
n_anch = cc.DATASETS["hepth"]["n_anch"]; k = cc.DEFAULTS["csls_k"]
ia, iu = cc.top_degree(Ga, na, n_anch), cc.top_degree(Gu, nu, n_anch)
print("pool", len(ia), len(iu), "csls_k", k)
def anchors(cols, dtype):
    s = cc.csls_matrix(torch.as_tensor(Fa[ia][:, cols].astype(dtype)), torch.as_tensor(Fu[iu][:, cols].astype(dtype)), k)
    return s, set(cc.mutual_anchors(s))
for dtype in (np.float32, np.float64):
    s1, a1 = anchors([0, 1], dtype); s2, a2 = anchors([1, 2], dtype)
    d = (s1 - s2).abs()
    print(dtype.__name__, "anchors %d vs %d, only-in-first %d, only-in-second %d; entries differing %d of %d, max |diff| %.2e"
          % (len(a1), len(a2), len(a1 - a2), len(a2 - a1), int((d > 0).sum()), d.numel(), d.max().item()))
# ties: in float64, how many pool rows have their best and second-best score within 1e-6?
s, a = anchors([0, 1], np.float64)
top2 = s.topk(2, dim=1).values
print("float64 rows whose best and 2nd-best CSLS differ by < 1e-6: %d of %d" % (int(((top2[:,0]-top2[:,1]) < 1e-6).sum()), s.shape[0]))
# distinct (degree, clustering) rows in the pool
ua = np.unique(Fa[ia][:, [0, 1]], axis=0).shape[0]; uu = np.unique(Fu[iu][:, [0, 1]], axis=0).shape[0]
print("distinct (degree, clustering) rows in pool: G1 %d of %d, G2 %d of %d" % (ua, len(ia), uu, len(iu)))
# recorded anchors of the two rows
for row in ("F110000", "F011000"):
    f = pair / "g7_seeds" / (row + ".txt")
    rec = set(tuple(l.split()) for l in f.read_text().splitlines() if l.strip() and not l.startswith("#"))
    cols = [0, 1] if row == "F110000" else [1, 2]
    s, a = anchors(cols, np.float32)
    mine = set((str(na[ia[i]]), str(nu[iu[j]])) for i, j in a)
    print(row, "recorded seed file %d anchors; recomputed here %d; same set: %s" % (len(rec), len(mine), rec == mine))
