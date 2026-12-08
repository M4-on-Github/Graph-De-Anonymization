import json,glob,re,os
def ranks(x):
    o=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x); i=0
    while i<len(o):
        j=i
        while j+1<len(o) and x[o[j+1]]==x[o[i]]: j+=1
        for k in range(i,j+1): r[o[k]]=(i+j)/2.0+1
        i=j+1
    return r
def pearson(a,b):
    n=len(a); ma=sum(a)/n; mb=sum(b)/n
    sa=sum((x-ma)**2 for x in a)**.5; sb=sum((y-mb)**2 for y in b)**.5
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/(sa*sb)
def spearman(a,b): return pearson(ranks(a),ranks(b))
rows=[]
for d in sorted(glob.glob('results/runs/*gplus_combined_b50_s*')):
    try: rec=json.load(open(d+'/record.json'))
    except Exception: continue
    k=rec.get('kind'); m=rec.get('metrics') or {}
    if k not in ('ours_composite_centrality','ours_composite_centrality_ablation'): continue
    if m.get('chi') is None: continue
    if rec.get('status_exit')!='ok': continue
    row='C0' if k=='ours_composite_centrality' else rec.get('ablation_row')
    rows.append((row,rec['pair'],os.path.basename(d),m['anchors_found'],m['anchors_correct'],m['chi'],rec.get('beta'),rec.get('note','')[:60]))
for r in rows: print(r)
print('----')
ig=[r for r in rows if r[5]>=0.10]
print(len(ig), sorted(set(r[0] for r in ig)))
found=[r[3] for r in ig]; corr=[r[4] for r in ig]; chi=[r[5] for r in ig]
wrong=[f-c for f,c in zip(found,corr)]; prec=[c/f for f,c in zip(found,corr)]
print('wrong %.3f correct %.3f precision %.3f found %.3f'%(spearman(chi,wrong),spearman(chi,corr),spearman(chi,prec),spearman(chi,found)))
print('pearson wrong %.3f correct %.3f prec %.3f'%(pearson(chi,wrong),pearson(chi,corr),pearson(chi,prec)))
# per row means
import collections
g=collections.defaultdict(list)
for r in ig: g[r[0]].append(r)
for k in ['C12','C0','C2','C4','C6','C5','C13']:
    v=g[k]; n=len(v)
    print(k, 'correct %.1f wrong %.1f prec %.4f chi %.4f'%(sum(x[4] for x in v)/n, sum(x[3]-x[4] for x in v)/n, sum(x[4]/x[3] for x in v)/n, sum(x[5] for x in v)/n), 'chi range %.4f-%.4f'%(min(x[5] for x in v),max(x[5] for x in v)),'wrong range',min(x[3]-x[4] for x in v),max(x[3]-x[4] for x in v),'corr range',min(x[4] for x in v),max(x[4] for x in v))
print('ties in correct:', [c for c in set(corr) if corr.count(c)>1], 'ties wrong', [c for c in set(wrong) if wrong.count(c)>1], 'ties prec',[c for c in set(prec) if prec.count(c)>1])
def ordranks(x,rev=False):
    o=sorted(range(len(x)),key=lambda i:x[i],reverse=rev); r=[0]*len(x)
    for p,i in enumerate(o): r[i]=p+1
    return r
print('ordinal correct', pearson(ordranks(chi),ordranks(corr)))
# alternative tie order: reverse stable
idx=list(range(len(corr)))
o=sorted(idx,key=lambda i:(corr[i],-i)); r=[0]*len(corr)
for p,i in enumerate(o): r[i]=p+1
print('ordinal correct alt', pearson(ordranks(chi),r))
n=21
d2=sum((a-b)**2 for a,b in zip(ranks(chi),ranks(corr)))
print('1-6d2 formula avg ranks', 1-6*d2/(n*(n*n-1)))
