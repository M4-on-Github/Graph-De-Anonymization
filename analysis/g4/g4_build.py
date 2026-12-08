# Builds exp_G4.tex from exp_G4.orig.tex. Every number is computed from results/runs records.
from g4_data import *
import statistics as st
def f4(x): return '%.4f'%x
def n(x): return '{:,}'.format(x).replace(',','{,}')
def n1(x): return '{:,.1f}'.format(x).replace(',','{,}')
def sg(x): return ('$+$' if x>=0 else '$-$')+'%.4f'%abs(x)
KIND={'A':'adv_gd','B':'adv_gd_w_control','C':'ours_composite_centrality'}
G3={'C':{0:'20261123T0436Z_gplus_combined_b50_s0_86eccf4f',1:'20261123T0436Z_gplus_combined_b50_s1_f11bf1bb',2:'20261123T0436Z_gplus_combined_b50_s2_213d8b7b'},
    'B':{0:'20261124T0305Z_gplus_combined_b50_s0_34bfcf13',1:'20261124T1035Z_gplus_combined_b50_s1_a91a30a1',2:'20261124T1042Z_gplus_combined_b50_s2_54cad061'},
    'A':{0:'20261123T0436Z_gplus_combined_b50_s0_87f3fc67',1:'20261124T0306Z_gplus_combined_b50_s1_becd0c78',2:'20261124T0452Z_gplus_combined_b50_s2_1d0a3c9c'}}
R50={(p,s):rec(G3[p][s]) for p in 'ABC' for s in range(3)}
for (p,s),r in R50.items(): assert r['kind']==KIND[p] and r['pair']=='gplus_combined_b50_s%d'%s and r['status_exit']=='ok'
def chi(p,b,s):
    if b==50: return R50[(p,s)]['metrics']['chi']
    v=out.get((b,s,KIND[p])); return v['m']['chi'] if v else None
T=lambda: 'TODO: missing'
# ---- Table G4.1
L=[]
for b in (60,70,80):
  for s in (0,1,2):
    v=out[(b,s,'perturbation')]; ps=v['ps']
    L.append('\\texttt{gplus\\_combined\\_b%d\\_s%d} & %s & %s & %s & %s \\\\'%(b,s,f4(ps['overlap_ratio']),n(ps['matchable_nodes']),n(ps['isolated_dropped_a']),n(ps['isolated_dropped_u'])))
    L.append('%% source: REC %s pair_stats'%v['rid'])
G41='\n'.join(L)
# ---- Table G4.2
L=[]
for b in (60,70,80):
  for s in (0,1,2):
    c=out[(b,s,KIND['C'])]; cm=c['m']; a=out.get((b,s,KIND['A'])); bb=out.get((b,s,KIND['B']))
    A=f4(a['m']['chi']) if a else T(); B=f4(bb['m']['chi']) if bb else T()
    BC=sg(bb['m']['chi']-cm['chi']) if bb else T()
    BA='%s / %s'%(n(bb['m']['anchors_correct']),n(bb['m']['anchors_found'])) if bb else T()
    L.append('\\texttt{b%d\\_s%d} & %s & %s & %s & %s & %s / %s & %s \\\\'%(b,s,A,B,f4(cm['chi']),BC,n(cm['anchors_correct']),n(cm['anchors_found']),BA))
    src='%% source: REC %s (C)'%c['rid']
    if a: src+='; REC %s (A)'%a['rid']
    if bb: src+='; REC %s (B)'%bb['rid']
    L.append(src+'; metrics.chi, anchors\\_correct, anchors\\_found')
G42='\n'.join(L)
# ---- Table G4.3
L=[]
for b in (60,70,80):
  for s in (0,1,2):
    for p in 'ABC':
      v=out.get((b,s,KIND[p]))
      if not v: continue
      m=v['m']
      L.append('\\texttt{b%d\\_s%d} & %s & %s / %s (%s) & %s & %s & %s & %s \\\\'%(b,s,p,n(m['anchors_correct']),n(m['anchors_found']),f4(m['anchor_precision']),n(m['mapped']),f4(m['gamma']),n1(v['sec']),v['host']))
      L.append('%% source: REC %s metrics, seconds; env.host'%v['rid'])
G43='\n'.join(L)
# ---- Table G4.4
L=[]
for s in range(3):
    row=[chi('C',50,s),chi('C',60,s),chi('C',70,s),chi('C',80,s),chi('B',50,s),chi('B',60,s),chi('A',50,s),chi('A',60,s)]
    L.append('\\texttt{s%d} & %s \\\\'%(s,' & '.join(f4(x) for x in row)))
    L.append('%% source: REC %s (C 0.5); REC %s, %s, %s (C 0.6, 0.7, 0.8); REC %s (B 0.5); REC %s (B 0.6); REC %s (A 0.5); REC %s (A 0.6); metrics.chi'%(G3['C'][s],out[(60,s,KIND['C'])]['rid'],out[(70,s,KIND['C'])]['rid'],out[(80,s,KIND['C'])]['rid'],G3['B'][s],out[(60,s,KIND['B'])]['rid'],G3['A'][s],out[(60,s,KIND['A'])]['rid']))
mean=lambda xs: sum(xs)/len(xs)
M={k:mean([chi(*k_,s) for s in range(3)]) for k,k_ in {'C50':('C',50),'C60':('C',60),'C70':('C',70),'C80':('C',80),'B50':('B',50),'B60':('B',60),'A50':('A',50),'A60':('A',60)}.items()}
L.append('mean & %s \\\\'%' & '.join(f4(M[k]) for k in ('C50','C60','C70','C80','B50','B60','A50','A60')))
L.append('% source: arithmetic, mean of the three rows above')
G44='\n'.join(L)
ST=dict(C=[M['C50']-M['C60'],M['C60']-M['C70'],M['C70']-M['C80']],B=M['B50']-M['B60'])
print('steps C',[f4(x) for x in ST['C']],'B',f4(ST['B']))
# useful numbers
cc=lambda b,k:[out[(b,s,KIND['C'])]['m'][k] for s in range(3)]
print('C correct',[cc(b,'anchors_correct') for b in (60,70,80)],'prec',[[f4(x) for x in cc(b,'anchor_precision')] for b in (60,70,80)])
print('mapped mean C',[mean(cc(b,'mapped')) for b in (60,70,80)])
print('B-C',[f4(chi('B',60,s)-chi('C',60,s)) for s in range(3)],'B-A',[f4(chi('B',60,s)-chi('A',60,s)) for s in range(3)])
print('B seed correct',[out[(60,s,KIND['B'])]['m']['seed_anchors_correct'] for s in range(3)],[f4(out[(60,s,KIND['B'])]['m']['seed_anchor_precision']) for s in range(3)])
print('A b60 anchors',[(out[(60,s,KIND['A'])]['m']['anchors_correct'],out[(60,s,KIND['A'])]['m']['anchors_found']) for s in range(3)])
print('seconds C',{b:[out[(b,s,KIND['C'])]['sec'] for s in range(3)] for b in (60,70,80)})
print('overlap max dev',max(abs(out[(b,s,'perturbation')]['ps']['overlap_ratio']-(1-b/100.)**2) for b in (60,70,80) for s in range(3)))
for b in (60,70,80):
  print('matchable',b,[out[(b,s,'perturbation')]['ps']['matchable_nodes'] for s in range(3)])
print('step ratio',mean(cc(60,'anchors_correct')),mean(cc(70,'anchors_correct')),mean(cc(80,'anchors_correct')))
print('chi drop pct 60->70',1-M['C70']/M['C60'])
open('g4_sections.json','w').write(json.dumps(dict(G41=G41,G42=G42,G43=G43,G44=G44)))
