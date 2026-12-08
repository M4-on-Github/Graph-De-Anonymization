import numpy as np, torch
p="runs/sweep_nominal/cit-HepTh_b50_s1/composite_fingerprint_%s.npz"
def load(g):
    z=np.load(p%g); return z[[n for n in z.files if z[n].ndim==2][0]]
Fa,Fu=load("G1"),load("G2")
ia=np.argsort(-Fa[:,0])[:1000]; iu=np.argsort(-Fu[:,0])[:1000]
def sim(cols):
    a=torch.as_tensor(Fa[ia][:,cols]); u=torch.as_tensor(Fu[iu][:,cols])
    a=a/a.norm(dim=1,keepdim=True); u=u/u.norm(dim=1,keepdim=True)
    return a@u.T
for c1,c2,name in [([0,1,5],[1,2,5],"F110001 vs F011001"),([0,1,3],[1,2,3],"F110100 vs F011100")]:
    s1,s2=sim(c1),sim(c2)
    d=(s1-s2).abs()
    print(name,": entries differing %d of %d, max abs diff %.2e; row argmax differs on %d of 1000 rows"%(int((d>0).sum()),d.numel(),d.max().item(),int((s1.argmax(1)!=s2.argmax(1)).sum())))
