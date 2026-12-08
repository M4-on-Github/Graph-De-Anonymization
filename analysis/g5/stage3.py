from common import *
exec(open('tables.py').read().split("out=open('tables_per_pair.md'")[0].split('from common import *')[1])
G5=[p for p in GP if '_b50_' in p]
def V(side,row,p,st=1): return vals(IDX[(side,st,row,p)])
c0=[V('C','C0',p)['corr'] for p in G5]; m0=sum(c0)/3.
print('C0 correct',c0,'mean %.4f'%m0,[V('C','C0',p)['rid'] for p in G5])
res=[]
for i in range(1,14):
    r='C%d'%i
    c=[V('C',r,p)['corr'] for p in G5]; m=sum(c)/3.
    # ignition diff
    ign=[]
    for p in HP:
        x=V('C',r,p,2)['chi']>=0.10; y=chiC0[p]>=0.10
        if x!=y: ign.append((p,round(V('C',r,p,2)['chi'],4),V('C',r,p,2)['rid']))
    res.append((r,c,m,(m-m0)/m0,ign))
    print(r,c,'mean %.2f'%m,'signed share %+.4f'%((m-m0)/m0),'abs>=10%%: %s'%(abs((m-m0)/m0)>=0.10),'ignition diff:',ign,[V('C',r,p)['rid'] for p in G5])
print('rank by abs share:',[(r[0],round(abs(r[3]),4)) for r in sorted(res,key=lambda x:-abs(x[3]))])
print('rank by decrease:',[(r[0],round(-r[3],4)) for r in sorted(res,key=lambda x:x[3])])
print('rank by increase:',[(r[0],round(r[3],4)) for r in sorted(res,key=lambda x:-x[3])])
print('B3-B6 on gplus b50: correct vs B0, ratio')
for r in ['B3','B4','B5','B6']:
    print(r,[(V('B',r,p)['corr'],V('B','B0',p)['corr'],round(V('B',r,p)['corr']/V('B','B0',p)['corr'],4),V('B',r,p)['rid']) for p in G5],[V('B',r,p)['sc'] for p in G5],[V('B',r,p)['sf'] for p in G5])
# stage1 vs stage2 consistency
bad=0
for (s,st,r,p),e in IDX.items():
    if st==2 and (s,1,r,p) in IDX:
        a=IDX[(s,1,r,p)]
        for k in('anchors_found','anchors_correct'):
            if g(a,k)!=g(e,k): bad+=1; print('stage1/2 mismatch',s,r,p,k,g(a,k),g(e,k))
print('stage1 vs stage2 mismatches',bad)
