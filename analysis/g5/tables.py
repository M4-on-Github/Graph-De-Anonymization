from common import *
import statistics as st
def mean(x):
    x=[v for v in x if v is not None]; return sum(x)/len(x) if x else None
# baselines for chi
oldC={p:OLD[('ours_composite_centrality',p)][0] for p in HP}
def oldB(p):
    e=IDX[('B',1,'B0',p)]
    for d,r in OLD[('adv_gd_w_control',p)]:
        m=r['metrics']
        if [(x['anchors'],x['correct']) for x in r['refine_scored']]==[(x['anchors'],x['correct']) for x in e['refine_scored']]: return d,r
    return None,None
chiC0={p:oldC[p][1]['metrics']['chi'] for p in HP}; gC0={p:oldC[p][1]['metrics']['gamma'] for p in HP}
chiB0={};gB0={};ridB0={}
for p in HP:
    d,r=oldB(p); chiB0[p]=r['metrics']['chi'];gB0[p]=r['metrics']['gamma'];ridB0[p]=d['run_id']
def rec(side,row,p,stage):
    return IDX.get((side,stage,row,p))
def vals(e):
    if e is None: return dict()
    m=e['met']
    return dict(found=m.get('anchors_found'),corr=m.get('anchors_correct'),prec=m.get('anchor_precision'),rec=m.get('candidate_recall_all'),chi=m.get('chi'),gam=m.get('gamma'),sf=m.get('seed_anchors_found'),sc=m.get('seed_anchors_correct'),rid=e['run_id'])
out=open('tables_per_pair.md','w')
def w(s=''): out.write(s+'\n')
# per pair, stage 1 C
for side,rows,stg1 in (('C',['C%d'%i for i in range(14)],1),('B',['B0','B3','B4','B5','B6'],1)):
    w('## Stage 1 side %s per pair: found / correct / precision / cand_recall_all  (run_id)'%side)
    for p in ALL:
        w('### '+p)
        w('| row | found | correct | prec | cand_recall_all | d_correct vs %s0 | run_id |'%side)
        w('|---|---|---|---|---|---|---|')
        base=vals(rec(side,side+'0',p,1))
        for r in rows:
            v=vals(rec(side,r,p,1))
            w('| %s | %s | %s | %s | %s | %s | %s |'%(r,v['found'],v['corr'],F(v['prec']),F(v['rec']),v['corr']-base['corr'],v['rid']))
# stage 1 B extra: seeds
w('## Stage 1 side B seed counts (seed found/correct) per row per pair')
for p in ALL:
    w(p+': '+'; '.join('%s %s/%s'%(r,vals(rec('B',r,p,1))['sf'],vals(rec('B',r,p,1))['sc']) for r in ['B0','B3','B4','B5','B6']))
# B1/B2 anchors (stage 2 records) and refine_scored of B0
w('## B1, B2 anchors from stage-2 records vs refine_scored round 0/1 of B0 stage-1 record (found/correct)')
for p in ALL:
    b0=rec('B','B0',p,1); rs=b0['refine_scored']
    s='%s: R0 %s/%s R1 %s/%s final %s/%s'%(p,rs[0]['anchors'],rs[0]['correct'],rs[1]['anchors'],rs[1]['correct'],rs[-1]['anchors'],rs[-1]['correct'])
    for r in ('B1','B2'):
        e=rec('B',r,p,2)
        s+=' | %s %s/%s'%(r,g(e,'anchors_found') if e else 'missing',g(e,'anchors_correct') if e else 'missing') if e else ' | %s missing'%r
    w(s)
# stage 2
for side,rows in (('C',['C%d'%i for i in range(1,14)]),('B',['B%d'%i for i in range(1,9)])):
    w('## Stage 2 side %s per pair: chi / gamma / found / correct / cand_recall_all (d_chi vs %s0 existing record)'%(side,side))
    for p in HP:
        base=chiC0[p] if side=='C' else chiB0[p]; gb=gC0[p] if side=='C' else gB0[p]
        w('### %s  baseline %s0 chi %s gamma %s (%s)'%(p,side,F(base,4),F(gb,4),oldC[p][0]['run_id'] if side=='C' else ridB0[p]))
        w('| row | chi | d_chi | gamma | d_gamma | found | correct | prec | cand_recall_all | run_id |'); w('|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            v=vals(rec(side,r,p,2))
            w('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |'%(r,F(v['chi'],4),F(v['chi']-base,4),F(v['gam'],4),F(v['gam']-gb,4),v['found'],v['corr'],F(v['prec']),F(v['rec']),v['rid']))
out.close()
# summaries by group
out=open('tables_summary.md','w')
groups=[('hepth',b) for b in (10,20,30,40,50)]+[('gplus',b) for b in (10,50)]
def pairs(ds,b):
    return [p for p in ALL if (p.startswith('cit') if ds=='hepth' else p.startswith('gplus')) and '_b%d_'%b in p]
w('## Stage-1 summary: mean over 3 pairs of found / correct / precision / cand_recall_all; and mean correct as share of row0 (side C: C0, B: B0)')
for side,rows in (('C',['C%d'%i for i in range(14)]),('B',['B0','B3','B4','B5','B6'])):
    w('### side %s'%side)
    w('| row | '+' | '.join('%s b%d'%x for x in groups)+' |'); w('|---|'+'---|'*len(groups))
    for r in rows:
        cells=[]
        for ds,b in groups:
            vs=[vals(rec(side,r,p,1)) for p in pairs(ds,b)]; b0=[vals(rec(side,side+'0',p,1)) for p in pairs(ds,b)]
            c=mean([v['corr'] for v in vs]); f=mean([v['found'] for v in vs]); pr=mean([v['prec'] for v in vs]); rc=mean([v['rec'] for v in vs]); c0=mean([v['corr'] for v in b0])
            cells.append('%.1f/%.1f p%.3f r%.3f (%.1f%%)'%(c,f,pr,rc,100*c/c0))
        w('| %s | '%r+' | '.join(cells)+' |')
w('## Stage-2 summary: mean chi (min..max) over 3 pairs; number ignited (chi>=0.10); baseline = existing record')
for side,rows in (('C',['C%d'%i for i in range(0,14)]),('B',['B%d'%i for i in range(0,9)])):
    w('### side %s'%side)
    w('| row | '+' | '.join('hepth b%d'%b for b in (10,20,30,40,50))+' |'); w('|---|'+'---|'*5)
    for r in rows:
        cells=[]
        for b in (10,20,30,40,50):
            ps=pairs('hepth',b)
            if r in('C0','B0'): cv=[(chiC0 if side=='C' else chiB0)[p] for p in ps]
            else: cv=[vals(rec(side,r,p,2))['chi'] for p in ps]
            cells.append('%.3f (%.3f..%.3f) ign %d/3 [%s]'%(mean(cv),min(cv),max(cv),sum(1 for x in cv if x>=0.10),' '.join('%.3f'%x for x in cv)))
        w('| %s | '%r+' | '.join(cells)+' |')
out.close()
