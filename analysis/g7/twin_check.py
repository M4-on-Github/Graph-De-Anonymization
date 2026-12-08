import numpy as np, sys
for pair in ["cit-HepTh_b50_s1","cit-HepTh_b10_s0","cit-HepTh_b30_s0"]:
    for g in ["G1","G2"]:
        z=np.load("runs/sweep_nominal/%s/composite_fingerprint_%s.npz"%(pair,g))
        k=[n for n in z.files]
        X=z[k[0]] if len(k)==1 else z[[n for n in k if z[n].ndim==2][0]]
        d,e=X[:,0],X[:,2]
        diff=np.abs(d-e)
        print(pair,g,X.dtype,X.shape,"cols 0 vs 2: bit-equal rows %d / %d, max abs diff %.3e"%(int((d==e).sum()),len(d),diff.max()))
