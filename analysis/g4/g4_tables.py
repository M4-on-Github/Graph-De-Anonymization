from g4_data import *
def f4(x): return '%.4f'%x
def n(x): return '{:,}'.format(x).replace(',','{,}')
def sg(x): return ('$+$' if x>=0 else '$-$')+'%.4f'%abs(x)
def us(s): return s.replace('_','\\_')
G3={'C':{0:'20261123T0436Z_gplus_combined_b50_s0_86eccf4f',1:'20261123T0436Z_gplus_combined_b50_s1_f11bf1bb',2:'20261123T0436Z_gplus_combined_b50_s2_213d8b7b'},
    'B':{0:'20261124T0305Z_gplus_combined_b50_s0_34bfcf13',1:'20261124T1035Z_gplus_combined_b50_s1_a91a30a1',2:'20261124T1042Z_gplus_combined_b50_s2_54cad061'},
    'A':{0:'20261123T0436Z_gplus_combined_b50_s0_87f3fc67',1:'20261124T0306Z_gplus_combined_b50_s1_becd0c78',2:'20261124T0452Z_gplus_combined_b50_s2_1d0a3c9c'}}
K={'A':'adv_gd','B':'adv_gd_w_control','C':'ours_composite_centrality'}
print('=== G4.1')
for b in (60,70,80):
  for s in (0,1,2):
    v=out[(b,s,'perturbation')]; ps=v['ps']
    print('\\texttt{gplus\\_combined\\_b%d\\_s%d} & %.4f & %s & %s & %s \\\\'%(b,s,ps['overlap_ratio'],n(ps['matchable_nodes']),n(ps['isolated_dropped_a']),n(ps['isolated_dropped_u'])))
    print('%% source: REC '+v['rid']+' pair_stats')
print('=== G4.2')
for b in (60,70,80):
  for s in (0,1,2):
    c=out[(b,s,'ours_composite_centrality')]; cm=c['m']
    a=out.get((b,s,'adv_gd')); bb=out.get((b,s,'adv_gd_w_control'))
    A=f4(a['m']['chi']) if a else 'TODO: missing'
    B=f4(bb['m']['chi']) if bb else 'TODO: missing'
    BC=sg(bb['m']['chi']-cm['chi']) if bb else 'TODO: missing'
    BA='%s / %s'%(n(bb['m']['anchors_correct']),n(bb['m']['anchors_found'])) if bb else 'TODO: missing'
    print('\\texttt{b%d\\_s%d} & %s & %s & %s & %s & %s / %s & %s \\\\'%(b,s,A,B,f4(cm['chi']),BC,n(cm['anchors_correct']),n(cm['anchors_found']),BA))
    src='%% source: REC %s (C)'%c['rid']
    if a: src+='; REC %s (A)'%a['rid']
    if bb: src+='; REC %s (B)'%bb['rid']
    print(src+'; metrics.chi, anchors\\_correct, anchors\\_found')
print('=== G4.3')
for b in (60,70,80):
  for s in (0,1,2):
    for p in 'ABC':
      v=out.get((b,s,K[p]))
      if not v: continue
      m=v['m']
      print('\\texttt{b%d\\_s%d} & %s & %s / %s (%s) & %s & %s & %s & %s \\\\'%(b,s,p,n(m['anchors_correct']),n(m['anchors_found']),f4(m['anchor_precision']),n(m['mapped']),f4(m['gamma']),'{:,.1f}'.format(v['sec']).replace(',','{,}'),v['host']))
      print('%% source: REC %s metrics, seconds; env.host'%v['rid'])
print('=== G4.4 compare b50 (G3 records) vs b60-b80 for C; chi')
import statistics as st
recs={}
for p in 'ABC':
  for s in (0,1,2): recs[(p,50,s)]=rec(G3[p][s])
for s in (0,1,2):
  print(s,'C chi', [f4(recs[('C',50,s)]['metrics']['chi'])]+[f4(out[(b,s,'ours_composite_centrality')]['m']['chi']) for b in (60,70,80)],
   'C correct',[recs[('C',50,s)]['metrics']['anchors_correct']]+[out[(b,s,'ours_composite_centrality')]['m']['anchors_correct'] for b in (60,70,80)],
   'C prec',[f4(recs[('C',50,s)]['metrics']['anchor_precision'])]+[f4(out[(b,s,'ours_composite_centrality')]['m']['anchor_precision']) for b in (60,70,80)],
   'gam',[f4(recs[('C',50,s)]['metrics']['gamma'])]+[f4(out[(b,s,'ours_composite_centrality')]['m']['gamma']) for b in (60,70,80)],
   'B50',f4(recs[('B',50,s)]['metrics']['chi']),'B60',f4(out[(60,s,'adv_gd_w_control')]['m']['chi']),'A50',f4(recs[('A',50,s)]['metrics']['chi']),'A60',f4(out[(60,s,'adv_gd')]['m']['chi']),
   'matchable50',recs[('C',50,s)]['matchable_nodes'])
mc=[st.mean([recs[('C',50,s)]['metrics']['chi'] for s in range(3)])]+[st.mean([out[(b,s,'ours_composite_centrality')]['m']['chi'] for s in range(3)]) for b in (60,70,80)]
print('C mean chi',[f4(x) for x in mc],'steps',[f4(mc[i]-mc[i+1]) for i in range(3)])
mb=[st.mean([recs[('B',50,s)]['metrics']['chi'] for s in range(3)]),st.mean([out[(60,s,'adv_gd_w_control')]['m']['chi'] for s in range(3)])]
print('B mean',[f4(x) for x in mb],'step',f4(mb[0]-mb[1]))
print('B-C b60',[f4(out[(60,s,'adv_gd_w_control')]['m']['chi']-out[(60,s,'ours_composite_centrality')]['m']['chi']) for s in range(3)])
print('b50 B-C',[f4(recs[('B',50,s)]['metrics']['chi']-recs[('C',50,s)]['metrics']['chi']) for s in range(3)])
print('mapped b50 C',[recs[('C',50,s)]['metrics']['mapped'] for s in range(3)])
print('A b60 prec',[ (out[(60,s,'adv_gd')]['m']['anchors_correct'],out[(60,s,'adv_gd')]['m']['anchors_found']) for s in range(3)])
for s in range(3): print('B b50 final prec',f4(recs[('B',50,s)]['metrics']['anchor_precision']),'seedcorrect',recs[('B',50,s)]['metrics'].get('seed_anchors_correct'))
