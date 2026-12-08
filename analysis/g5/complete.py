import sys;sys.path.insert(0,'.')
from load import *
L=load()
C1=['C%d'%i for i in range(14)]; B1=['B0','B3','B4','B5','B6']
exp={}
hp=[('cit-HepTh_b%d_s%d'%(b,s)) for b in (10,20,30,40,50) for s in (0,1,2)]
gp=[('gplus_combined_b%d_s%d'%(b,s)) for b in (10,50) for s in (0,1,2)]
exp[('C',1,'hepth')]=(C1,hp);exp[('C',1,'gplus')]=(C1,gp)
exp[('B',1,'hepth')]=(B1,hp);exp[('B',1,'gplus')]=(B1,gp)
exp[('C',2,'hepth')]=(C1[1:],hp);exp[('B',2,'hepth')]=(['B%d'%i for i in range(1,9)],hp)
cnt=collections.defaultdict(list)
for e in L: cnt[(e['side'],e['stage'],e['ds'],e['row'],e['pair'])].append(e['run_id'])
for k,(rows,pairs) in sorted(exp.items()):
    miss=[];dup=[];n=0
    for r in rows:
        for p in pairs:
            v=cnt.get((k[0],k[1],k[2],r,p),[])
            n+=len(v)
            if len(v)==0: miss.append((r,p))
            if len(v)>1: dup.append((r,p,v))
    print(k,'expected',len(rows)*len(pairs),'found',n,'missing',miss,'dup',dup)
extra=[k for k in cnt if (k[0],k[1],k[2]) not in exp or k[3] not in exp[(k[0],k[1],k[2])][0] or k[4] not in exp[(k[0],k[1],k[2])][1]]
print('unexpected',extra)
# records per row
for k in sorted(exp):
    print(k,{r:sum(len(v) for kk,v in cnt.items() if kk[:4]==(k[0],k[1],k[2],r)) for r in exp[k][0]})
