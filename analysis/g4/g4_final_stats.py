# numbers for the final G4 entry; JSON parsing only
from g4_data import *
import statistics as st
K={'A':'adv_gd','B':'adv_gd_w_control','C':'ours_composite_centrality'}
G3={'C':{0:'20261123T0436Z_gplus_combined_b50_s0_86eccf4f',1:'20261123T0436Z_gplus_combined_b50_s1_f11bf1bb',2:'20261123T0436Z_gplus_combined_b50_s2_213d8b7b'},
    'B':{0:'20261124T0305Z_gplus_combined_b50_s0_34bfcf13',1:'20261124T1035Z_gplus_combined_b50_s1_a91a30a1',2:'20261124T1042Z_gplus_combined_b50_s2_54cad061'},
    'A':{0:'20261123T0436Z_gplus_combined_b50_s0_87f3fc67',1:'20261124T0306Z_gplus_combined_b50_s1_becd0c78',2:'20261124T0452Z_gplus_combined_b50_s2_1d0a3c9c'}}
def chi(p,b,s): return rec(G3[p][s])['metrics']['chi'] if b==50 else out[(b,s,K[p])]['m']['chi']
def M(p,b,s): return out[(b,s,K[p])]['m']
if __name__=='__main__':
  print('ignited flag vs chi>=0.10 mismatches:',[(k,v['m'].get('ignited'),v['m']['chi']) for k,v in out.items() if k[2]!='perturbation' and v['m'].get('ignited') is not None and bool(v['m']['ignited'])!=(v['m']['chi']>=0.10)])
  for p in 'ABC':
    for b in (50,60,70,80):
      c=[chi(p,b,s) for s in range(3)]
      print(p,b,['%.4f'%x for x in c],'mean %.4f'%st.mean(c),'ignite',sum(x>=.1 for x in c))
  for p in 'ABC':
    ms=[st.mean([chi(p,b,s) for s in range(3)]) for b in (50,60,70,80)]
    print(p,'steps',['%.4f'%(ms[i]-ms[i+1]) for i in range(3)])
  for b in (60,70,80):
    print('B-C',b,['%.4f'%(chi('B',b,s)-chi('C',b,s)) for s in range(3)],'B-A',['%.4f'%(chi('B',b,s)-chi('A',b,s)) for s in range(3)])
  print('C frac drop 0.6->0.7', 1-st.mean([chi('C',70,s) for s in range(3)])/st.mean([chi('C',60,s) for s in range(3)]))
  for b in (60,70,80):
    for s in range(3):
      ps=out[(b,s,'perturbation')]['ps']; mt=ps['matchable_nodes']
      print(b,s,'matchable',mt,' '.join('%s corr/found %d/%d prec %.4f mapped %d (%.4f of matchable) gamma %.4f chi %.4f'%(p,M(p,b,s)['anchors_correct'],M(p,b,s)['anchors_found'],M(p,b,s)['anchor_precision'],M(p,b,s)['mapped'],M(p,b,s)['mapped']/mt,M(p,b,s)['gamma'],M(p,b,s)['chi']) for p in 'ABC'))
      assert abs(M('B',b,s)['correct']/mt-M('B',b,s)['chi'])<1e-3, (b,s)
  for b in (70,80):
    for s in range(3):
      assert (M('B',b,s)['seed_anchors_correct'],M('B',b,s)['seed_anchors_found'])==(M('C',b,s)['anchors_correct'],M('C',b,s)['anchors_found'])
  print('B seed==C anchors ok')
  secs={p:{b:[out[(b,s,K[p])]['sec'] for s in range(3)] for b in (60,70,80)} for p in 'ABC'}
  print(secs)
  print('pair secs',[out[(b,s,'perturbation')]['sec'] for b in (60,70,80) for s in range(3)])
  print('B mean anchors correct',[st.mean([M('B',b,s)['anchors_correct'] for s in range(3)]) for b in (60,70,80)])
  print('C mean anchors correct',[st.mean([M('C',b,s)['anchors_correct'] for s in range(3)]) for b in (60,70,80)])
