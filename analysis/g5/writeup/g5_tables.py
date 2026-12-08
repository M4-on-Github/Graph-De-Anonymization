from g5_load import *
import sys
OUT={}
def short(p):
    d,rest=p.split('_b',1) if p.startswith('cit') else p.split('_b',1)
    return ('H' if p.startswith('cit') else 'G')+' b'+rest.replace('_s',' s')
def groups(): return [('hepth',10),('hepth',30),('hepth',50),('gplus',10),('gplus',50)]
def pairs_of(ds,b): return [p for p in ALL if p.startswith('cit' if ds=='hepth' else 'gplus') and '_b%d_'%b in p]
def ids(es): return ', '.join(e['run_id'] for e in es)
CELL='\\texttt'
def baseB(p):
    b0=get('B',1,'B0',p); k0=[(x['anchors'],x['correct']) for x in b0['rs']]
    for d,r in sorted(OLDB[p],key=lambda t:t[0]['run_id']):
        if [(x['anchors'],x['correct']) for x in r['refine_scored']]==k0: return d,r
def baseC(p): return OLDC[p][0]
def rng(vals):
    return '%s to %s'%(f4(min(vals)),f4(max(vals)))
def ign(vals): return sum(1 for v in vals if v>=0.10)
# ---------- G5.1
L1=[]
for i in range(14):
    row='C%d'%i; cells=[]; src=[]
    for ds,b in groups():
        es=[get('C',1,row,p) for p in pairs_of(ds,b)]
        c=mean([e['met']['anchors_correct'] for e in es]); f=mean([e['met']['anchors_found'] for e in es]); pr=mean([e['met']['anchor_precision'] for e in es])
        cells.append('%s / %s (%s)'%(n1(c),n1(f),f3(pr))); src+=es
    L1.append('%s & %s \\\\'%(row,' & '.join(cells)))
    L1.append('%% source: REC %s; metrics.anchors\\_correct, anchors\\_found, anchor\\_precision'%ids(src))
OUT['G5.1']='\n'.join(L1)
# ---------- G5.2
L2=[]
def bcell(es,kind):
    sc=mean([e['met']['seed_anchors_correct'] for e in es]); sf=mean([e['met']['seed_anchors_found'] for e in es])
    if kind=='final': fc=mean([e['met']['anchors_correct'] for e in es]); ff=mean([e['met']['anchors_found'] for e in es])
    else:
        rd=kind; fc=mean([e['rs'][rd]['correct'] for e in es]); ff=mean([e['rs'][rd]['anchors'] for e in es])
    return 'seeds %s / %s; final %s / %s'%(n1(sc),n1(sf),n1(fc),n1(ff))
for row,kind in (('B0','final'),('B1',0),('B2',1),('B3','final'),('B4','final'),('B5','final'),('B6','final')):
    cells=[];src=[]
    for ds,b in groups():
        es=[get('B',1,('B0' if row in('B1','B2') else row),p) for p in pairs_of(ds,b)]
        cells.append(bcell(es,kind)); src+=es
    L2.append('%s & %s \\\\'%(row,' & '.join(cells)))
    what='metrics.seed\\_anchors\\_*, anchors\\_*' if kind=='final' else 'refine\\_scored round %d (B0 records), metrics.seed\\_anchors\\_*'%kind
    L2.append('%% source: REC %s; %s'%(ids(src),what))
OUT['G5.2']='\n'.join(L2)
# ---------- G5.3 stage 2
L3=[]
def chi2(side,row,p):
    if row=='C0': return baseC(p)[1]['metrics']['chi']
    if row=='B0': return baseB(p)[1]['metrics']['chi']
    return get(side,2,row,p)['met']['chi']
def src2(side,row,ps):
    if row=='C0': return ['REC '+baseC(p)[0]['run_id'] for p in ps]
    if row=='B0': return ['REC '+baseB(p)[0]['run_id'] for p in ps]
    return ['REC '+get(side,2,row,p)['run_id'] for p in ps]
for side,rows in (('C',['C%d'%i for i in range(14)]),('B',['B%d'%i for i in range(9)])):
    for row in rows:
        cells=[];src=[]
        for b in (10,20,30,40,50):
            ps=pairs_of('hepth',b); v=[chi2(side,row,p) for p in ps]
            cells.append('%s (%d)'%(rng(v),ign(v))); src+=src2(side,row,ps)
        L3.append('%s & %s \\\\'%(row,' & '.join(cells)))
        L3.append('%% source: %s; metrics.chi'%'; '.join(src))
OUT['G5.3a']='\n'.join(L3)
# stage 3 block
L3b=[]
S3ROWS=[('C','C7'),('C','C13'),('C','C5'),('B','B1'),('B','B7'),('B','B8')]
G50=pairs_of('gplus',50)
def default(side,p): return baseC(p)[1]['metrics'] if side=='C' else baseB(p)[1]['metrics']
for side,row in S3ROWS:
    es=[get(side,3,row,p) for p in G50]; ch=[e['met']['chi'] for e in es]; gm=[e['met']['gamma'] for e in es]
    dch=[default(side,p)['chi'] for p in G50]; dgm=[default(side,p)['gamma'] for p in G50]
    diff=', '.join('$%s$%.4f'%('+' if a-b>=0 else '-',abs(a-b)) for a,b in zip(ch,dch))
    diff=diff.replace('$+$','$+$')
    L3b.append('%s & %s (%d) & %s & %s & %s & %s \\\\'%(row,rng(ch),ign(ch),rng(dch),diff,rng(gm),rng(dgm)))
    dsrc=[('REC '+(baseC(p)[0] if side=='C' else baseB(p)[0])['run_id']) for p in G50]
    L3b.append('%% source: REC %s (row); %s (default %s); metrics.chi, gamma'%(ids(es),'; '.join(dsrc),'C' if side=='C' else 'B'))
OUT['G5.3b']='\n'.join(L3b)
# ---------- G5.4 per-pair C anchors correct
L4=[]
for p in ALL:
    es=[get('C',1,'C%d'%i,p) for i in range(14)]
    L4.append('%s & %s \\\\'%(short(p),' & '.join(n(e['met']['anchors_correct']) for e in es)))
    L4.append('%% source: REC %s; metrics.anchors\\_correct'%ids(es))
OUT['G5.4']='\n'.join(L4)
# ---------- G5.5 per-pair B final correct
L5=[]
for p in ALL:
    b0=get('B',1,'B0',p); rest=[get('B',1,r,p) for r in ('B3','B4','B5','B6')]
    vals=[b0['met']['anchors_correct'],b0['rs'][0]['correct'],b0['rs'][1]['correct']]+[e['met']['anchors_correct'] for e in rest]
    L5.append('%s & %s & %s \\\\'%(short(p),n(b0['met']['seed_anchors_correct']),' & '.join(n(v) for v in vals)))
    L5.append('%% source: REC %s; metrics.seed\\_anchors\\_correct, anchors\\_correct; refine\\_scored rounds 0 and 1 of the B0 record'%ids([b0]+rest))
OUT['G5.5']='\n'.join(L5)
# ---------- G5.6 candidate recall group means
L6=[]
for side,rows in (('C',['C%d'%i for i in range(14)]),('B',['B0','B3','B4','B5','B6'])):
    for row in rows:
        cells=[];src=[]
        for ds,b in groups():
            es=[get(side,1,row,p) for p in pairs_of(ds,b)]
            cells.append(f3(mean([e['met']['candidate_recall_all'] for e in es]))); src+=es
        L6.append('%s & %s \\\\'%(row,' & '.join(cells)))
        L6.append('%% source: REC %s; metrics.candidate\\_recall\\_all'%ids(src))
OUT['G5.6']='\n'.join(L6)
# ---------- G5.7 B3, B6 on HepTh b40, b50
L7=[]
for p in [x for x in HP if '_b40_' in x or '_b50_' in x]:
    for row in ('B0','B3','B6'):
        e=get('B',1,row,p); m=e['met']
        if row=='B0': chi=baseB(p)[1]['metrics']['chi']; s2='REC '+baseB(p)[0]['run_id']
        else: e2=get('B',2,row,p); chi=e2['met']['chi']; s2='REC '+e2['run_id']
        L7.append('%s & %s & %s / %s & %s / %s & %s \\\\'%(short(p),row,n(m['seed_anchors_correct']),n(m['seed_anchors_found']),n(m['anchors_correct']),n(m['anchors_found']),f4(chi)))
        L7.append('%% source: REC %s (stage 1); %s ($\\chi$); metrics'%(e['run_id'],s2))
OUT['G5.7']='\n'.join(L7)
# ---------- G5.8 stage 3 per cell
L8=[]
for side,row in S3ROWS:
    for p in G50:
        e=get(side,3,row,p); m=e['met']
        if row=='B8': c,f=m['propagated_anchors_correct'],m['propagated_anchors_found']
        else: c,f=m['anchors_correct'],m['anchors_found']
        pr=c/f
        L8.append('%s & %s & %s / %s (%s) & %s & %s & %s & %s & %s \\\\'%(short(p),row,n(c),n(f),f4(pr),f4(m['candidate_recall_all']),n(m['mapped']),f4(m['chi']),f4(m['gamma']),n1(e['sec'])))
        L8.append('%% source: REC %s metrics, seconds; env.host, env.cuda.available'%e['run_id'])
OUT['G5.8']='\n'.join(L8)
# ---------- G5.9 B7/B8 anchor metrics
L9=[]
for row in ('B7','B8'):
    for p in G50:
        e=get('B',3,row,p); m=e['met']
        L9.append('%s & %s & %s & %s / %s & %s / %s & %s / %s \\\\'%(short(p),row,f4(e['idx']['anchor_precision']),n(m['anchors_correct']),n(m['anchors_found']),n(m['propagated_anchors_correct']),n(m['propagated_anchors_found']),n(m['seed_anchors_correct']),n(m['seed_anchors_found'])))
        L9.append('%% source: REC %s metrics; IDX anchor\\_precision of the same run\\_id'%e['run_id'])
OUT['G5.9']='\n'.join(L9)
for k,v in OUT.items(): print('=== '+k); print(v)
