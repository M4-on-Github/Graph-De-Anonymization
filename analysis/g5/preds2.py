from common import *
exec(open('tables.py').read().split("out=open('tables_per_pair.md'")[0].split('from common import *')[1])
def V(side,row,p,st=1): return vals(IDX[(side,st,row,p)])
print('== (3) C11 vs C0: found, precision')
ok3=ok3b=True
for p in ALL:
    a=V('C','C0',p);b=V('C','C11',p)
    print(p,'found',a['found'],b['found'],'corr',a['corr'],b['corr'],'prec %.4f %.4f'%(a['prec'],b['prec']),b['rid'])
    ok3&=b['found']>=a['found']; ok3b&=b['prec']<a['prec']
print('found>=all',ok3,'prec lower all',ok3b)
print('== (4) C7 vs C0 correct')
for p in ALL:
    a=V('C','C0',p);b=V('C','C7',p); print(p,a['corr'],b['corr'],b['found'],'%.4f'%b['prec'],b['rid'], b['corr']<a['corr'])
print('== (5) B1 anchors vs round0 of refine_scored (B0 stage1 record) and old record')
ok=True
for p in ALL:
    b0=IDX[('B',1,'B0',p)]; r0=b0['refine_scored'][0]
    e=IDX.get(('B',2,'B1',p))
    s='%s R0 %s/%s'%(p,r0['anchors'],r0['correct'])
    if e: s+=' B1 %s/%s %s'%(g(e,'anchors_found'),g(e,'anchors_correct'),e['run_id']); ok&=(g(e,'anchors_found'),g(e,'anchors_correct'))==(r0['anchors'],r0['correct'])
    else: s+=' B1 missing'
    print(s)
print('all equal (HepTh only has B1)',ok)
print('== (6) HepTh b10-30: chi B1 vs B0 (existing)')
for p in HP:
    if any('_b%d_'%b in p for b in (10,20,30)):
        e=IDX[('B',2,'B1',p)]
        print(p,'B1 %.4f B0 %.4f diff %.4f'%(g(e,'chi'),chiB0[p],g(e,'chi')-chiB0[p]),e['run_id'],ridB0[p])
print('== (7) B3 final correct vs B0 (stage1) on HepTh b10-30')
for p in HP:
    a=V('B','B0',p);b=V('B','B3',p)
    print(p,a['corr'],b['corr'],'%.2f%%'%(100*(b['corr']-a['corr'])/a['corr']),b['rid'])
print('== (8) B4,B5,B6 final correct (stage1)')
ok=True
for p in ALL:
    c=[V('B',r,p)['corr'] for r in('B4','B5','B6')]
    mono=c[0]>=c[1]>=c[2]; ok&=mono
    print(p,c,'nonincreasing' if mono else 'VIOLATION',[V('B',r,p)['rid'] for r in('B4','B5','B6')],' B0 ',V('B','B0',p)['corr'])
print('all',ok)
