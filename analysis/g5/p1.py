from common import *
print('=== C0 vs old C (kind ours_composite_centrality): found/correct/precision')
for p in ALL:
    e=IDX[('C',1,'C0',p)]
    for d,r in OLD[('ours_composite_centrality',p)]:
        m=r['metrics']
        print(p,e['run_id'],'|',d['run_id'],d['status'][:4],'| found',g(e,'anchors_found'),m['anchors_found'],'correct',g(e,'anchors_correct'),m['anchors_correct'],'prec',g(e,'anchor_precision')==m['anchor_precision'],'OK' if (g(e,'anchors_found'),g(e,'anchors_correct'))==(m['anchors_found'],m['anchors_correct']) else 'DIFF')
print('=== B0 vs old B')
for p in ALL:
    e=IDX[('B',1,'B0',p)]; m=e['met']
    rs=[x['correct'] for x in e['refine_scored']]; ra=[x['anchors'] for x in e['refine_scored']]
    sf=[o['path'] for o in e['rec']['outputs'] if 'seed_anchors' in o['path']]
    ssha=[o['sha256'] for o in e['rec']['outputs'] if 'seed_anchors' in o['path']]
    for d,r in OLD[('adv_gd_w_control',p)]:
        mo=r['metrics']
        ors=[(x['anchors'],x['correct']) for x in r['refine_scored']]
        nrs=[(x['anchors'],x['correct']) for x in e['refine_scored']]
        osha=[o['sha256'] for o in r['outputs'] if 'seed_anchors' in o['path']]
        same=(m['seed_anchors_found'],m['seed_anchors_correct'],m['anchors_found'],m['anchors_correct'])==(mo['seed_anchors_found'],mo['seed_anchors_correct'],mo['anchors_found'],mo['anchors_correct'])
        print(p,e['run_id'],'|',d['run_id'],d['status'][:4],'| seed',(m['seed_anchors_found'],m['seed_anchors_correct']),(mo['seed_anchors_found'],mo['seed_anchors_correct']),'final',(m['anchors_found'],m['anchors_correct']),(mo['anchors_found'],mo['anchors_correct']),'refine_same',ors==nrs,'seedsha_same',ssha==osha,'ALLSAME' if same and ors==nrs else 'DIFF', 'newrs',nrs if ors!=nrs else '', 'oldrs',ors if ors!=nrs else '')
