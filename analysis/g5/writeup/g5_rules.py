from g5_load import *
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from g5_tables import baseB,baseC,pairs_of,G50
V=lambda s,st,r,p:get(s,st,r,p)['met']
print('== (a) share of C0 correct per row on gplus b50 mean (verify Notes)')
c0=[V('C',1,'C0',p)['anchors_correct'] for p in G50]; m0=mean(c0); print('C0',c0,round(m0,1))
for i in range(1,14):
    r='C%d'%i; c=[V('C',1,r,p)['anchors_correct'] for p in G50]; print(r,round(mean(c),1),'%+.1f%%'%(100*(mean(c)-m0)/m0))
print('== (a2) rows beyond 10% of C0 correct, on how many of 21 pairs (excluding C0)')
for i in range(1,14):
    r='C%d'%i; bad=[p for p in ALL if abs(V('C',1,r,p)['anchors_correct']/V('C',1,'C0',p)['anchors_correct']-1)>0.10]
    rat=[V('C',1,r,p)['anchors_correct']/V('C',1,'C0',p)['anchors_correct'] for p in ALL]
    print(r,len(bad),'min ratio %.3f max ratio %.3f'%(min(rat),max(rat)))
print('== B3-B6 final correct / B0 on gplus b50')
for r in ('B3','B4','B5','B6'):
    x=[V('B',1,r,p)['anchors_correct']/V('B',1,'B0',p)['anchors_correct'] for p in G50]; print(r,['%.3f'%v for v in x])
print('== ignition differences vs C0 on HepTh stage 2')
for i in range(1,14):
    r='C%d'%i
    d=[(p,round(V('C',2,r,p)['chi'],4),round(baseC(p)[1]['metrics']['chi'],4)) for p in HP if (V('C',2,r,p)['chi']>=0.1)!=(baseC(p)[1]['metrics']['chi']>=0.1)]
    if d: print(r,d)
print('C0 HepTh chi by pair',[(p[-6:],round(baseC(p)[1]['metrics']['chi'],4)) for p in HP])
print('== B rows: ignition differences vs B0 on HepTh')
for i in range(1,9):
    r='B%d'%i
    d=[(p,round(V('B',2,r,p)['chi'],4),round(baseB(p)[1]['metrics']['chi'],4)) for p in HP if (V('B',2,r,p)['chi']>=0.1)!=(baseB(p)[1]['metrics']['chi']>=0.1)]
    print(r,d)
print('== B7 - B0 chi, B8 - C0 chi, per pair: HepTh stage 2 and gplus b50 stage3')
for p in HP:
    d7=V('B',2,'B7',p)['chi']-baseB(p)[1]['metrics']['chi']; d8=V('B',2,'B8',p)['chi']-baseC(p)[1]['metrics']['chi']; d8b=V('B',2,'B8',p)['chi']-baseB(p)[1]['metrics']['chi']
    print(p,'B7-B0 %+.4f'%d7,'B8-C0 %+.4f'%d8,'B8-B0 %+.4f'%d8b)
for p in G50:
    d7=V('B',3,'B7',p)['chi']-baseB(p)[1]['metrics']['chi']; d8=V('B',3,'B8',p)['chi']-baseC(p)[1]['metrics']['chi']; d8b=V('B',3,'B8',p)['chi']-baseB(p)[1]['metrics']['chi']
    print(p,'B7-B0 %+.4f'%d7,'B8-C0 %+.4f'%d8,'B8-B0 %+.4f'%d8b, 'B-C %+.4f'%(baseB(p)[1]['metrics']['chi']-baseC(p)[1]['metrics']['chi']))
print('== B1 vs B0 on HepTh b40 b50')
for p in HP[9:]:
    print(p,'B1 %.4f B2 %.4f B0 %.4f'%(V('B',2,'B1',p)['chi'],V('B',2,'B2',p)['chi'],baseB(p)[1]['metrics']['chi']),'B1 final corr',V('B',2,'B1',p)['anchors_correct'],'B0',V('B',1,'B0',p)['anchors_correct'])
print('== candidate recall HepTh b50 B0 vs C0 (mean)')
print('B7 candidate recall = C0 recall? ',[ (V('B',3,'B7',p)['candidate_recall_all'],V('C',1,'C0',p)['candidate_recall_all']) for p in G50])
print('B8 recall vs B0',[ (V('B',3,'B8',p)['candidate_recall_all'],V('B',1,'B0',p)['candidate_recall_all']) for p in G50])
print('B1 recall vs B0',[ (V('B',3,'B1',p)['candidate_recall_all'],V('B',1,'B0',p)['candidate_recall_all']) for p in G50])
print('== B1 on HepTh b30,b50 where drops: B1 anchors correct vs B0')
for p in HP:
    if '_b30_' in p or '_b40_' in p or '_b50_' in p: print(p,'B1',V('B',2,'B1',p)['anchors_correct'],V('B',2,'B1',p)['anchors_found'],'B0',V('B',1,'B0',p)['anchors_correct'],'chi B1 %.4f B0 %.4f'%(V('B',2,'B1',p)['chi'],baseB(p)[1]['metrics']['chi']))
print('C9 C11 gplus b50 chi? only stage 1 (no chi)')
print('== C8 stage2 chi vs C0 HepTh max abs diff')
for r in ('C8','C9','C10','C11','C12','C13','C1','C3'):
    d=[V('C',2,r,p)['chi']-baseC(p)[1]['metrics']['chi'] for p in HP]; print(r,'%+.4f..%+.4f'%(min(d),max(d)))
