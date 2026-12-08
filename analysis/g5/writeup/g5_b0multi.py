from g5_load import *
for p in ('cit-HepTh_b10_s0','cit-HepTh_b30_s0'):
    b0=get('B',1,'B0',p)
    print(p,'B0',b0['run_id'],b0['host'],b0['rec']['env']['cuda'].get('device'),[(x['anchors'],x['correct']) for x in b0['rs']])
    for d,r in sorted(OLDB[p],key=lambda t:t[0]['run_id']):
        m=r['metrics']
        print('  old',d['run_id'],d['status'],r['env']['host'],r['env']['cuda'].get('device'),r['git']['head'],'seed',m['seed_anchors_found'],m['seed_anchors_correct'],'final',m['anchors_found'],m['anchors_correct'],'chi',f4(m['chi']),'gamma',f4(m['gamma']),'seconds',r['seconds'],'note',d['note'][:70])
        print('     rs',[(x['anchors'],x['correct']) for x in r['refine_scored']])
# all pairs: number of earlier B records
print({p:len(OLDB[p]) for p in ALL})
print({p:len(OLDC[p]) for p in ALL})
