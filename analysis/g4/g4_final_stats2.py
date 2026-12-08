from g4_final_stats import *
print('A anchors by cell')
for b in (50,60,70,80):
  for s in range(3):
    m=rec(G3['A'][s])['metrics'] if b==50 else M('A',b,s)
    print(b,s,'%d/%d prec %.4f chi %.4f mapped %d'%(m['anchors_correct'],m['anchors_found'],m['anchor_precision'],m['chi'],m['mapped']))
print('B b50', [(rec(G3['B'][s])['metrics']['anchors_correct'],rec(G3['B'][s])['metrics']['anchors_found'],round(rec(G3['B'][s])['metrics']['anchor_precision'],4)) for s in range(3)])
gpu=sum(out[(b,s,K[p])]['sec'] for p in 'AB' for b in (60,70,80) for s in range(3))
cpu=sum(out[(b,s,K['C'])]['sec'] for b in (60,70,80) for s in range(3))
pr=sum(out[(b,s,'perturbation')]['sec'] for b in (60,70,80) for s in range(3))
print('GPU-h',gpu/3600,'A',sum(out[(b,s,K['A'])]['sec'] for b in (60,70,80) for s in range(3))/3600,'B',sum(out[(b,s,K['B'])]['sec'] for b in (60,70,80) for s in range(3))/3600,'CPU-h C',cpu/3600,'pairs',pr/3600)
