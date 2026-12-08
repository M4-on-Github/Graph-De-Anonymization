from g5_load import *
def sha(e):
    return [o['sha256'] for o in e['rec']['outputs'] if o['path'].split('/')[-1].startswith('anchors_')][0]
def V(side,row,p,st=1): return get(side,st,row,p)['met']
print('== (1) C0 vs earlier C record: anchors found/correct and mapping? ')
ok=True
for p in ALL:
    (d,r),=OLDC[p]; m=r['metrics']; c=V('C',  'C0',p)
    same=(c['anchors_found'],c['anchors_correct'])==(m['anchors_found'],m['anchors_correct']); ok&=same
print('C0 equals earlier C record (found, correct) on all 21:',ok)
print('== (1) B0 vs earlier B records')
cnt_match=0
for p in ALL:
    b0=get('B',1,'B0',p); m=b0['met']; key=lambda mm,rs:(mm['seed_anchors_found'],mm['seed_anchors_correct'],mm['anchors_found'],mm['anchors_correct'],tuple((x['anchors'],x['correct']) for x in rs))
    k0=key(m,b0['rs'])
    # seed file sha
    s0=[o['sha256'] for o in b0['rec']['outputs'] if o['path'].split('/')[-1].startswith('seed_anchors')]
    matches=[]; 
    for d,r in sorted(OLDB[p],key=lambda t:t[0]['run_id']):
        so=[o['sha256'] for o in r['outputs'] if o['path'].split('/')[-1].startswith('seed_anchors')]
        matches.append((d['run_id'],key(r['metrics'],r['refine_scored'])==k0,so==s0 or (so,s0)))
    print(p,len(matches),[ (a[-8:],b,c is True) for a,b,c in matches])
print('== (2) C1 vs C3 anchors sha256 and counts per pair (stage 1)')
diff=[]
for p in ALL:
    a=get('C',1,'C1',p); b=get('C',1,'C3',p)
    same=sha(a)==sha(b)
    if not same: diff.append(p); print('DIFF',p,'C1',a['met']['anchors_found'],a['met']['anchors_correct'],a['run_id'],'C3',b['met']['anchors_found'],b['met']['anchors_correct'],b['run_id'],'C0',V('C','C0',p)['anchors_found'],V('C','C0',p)['anchors_correct'])
print('pairs where C1 and C3 lists differ:',diff,' found/correct equal on others:',all((V('C','C1',p)['anchors_found'],V('C','C1',p)['anchors_correct'])==(V('C','C3',p)['anchors_found'],V('C','C3',p)['anchors_correct']) for p in ALL if p not in diff))
# stage 2 chi for C1 vs C3 on HepTh
print('C1 vs C3 chi HepTh differ:',[ (p,round(V('C','C1',p,2)['chi'],6),round(V('C','C3',p,2)['chi'],6)) for p in HP if V('C','C1',p,2)['chi']!=V('C','C3',p,2)['chi']])
print('== (3) C11 vs C0')
a1=a2=True
for p in ALL:
    c0=V('C','C0',p);c=V('C','C11',p)
    ge=c['anchors_found']>=c0['anchors_found']; lo=c['anchor_precision']<c0['anchor_precision']; a1&=ge;a2&=lo
    if not (ge and lo): print(' viol',p,c0['anchors_found'],c['anchors_found'],c0['anchor_precision'],c['anchor_precision'])
print('found>=C0 all',a1,' precision < C0 all',a2)
print('== (4) C7 correct<C0')
bad=[(p,V('C','C0',p)['anchors_correct'],V('C','C7',p)['anchors_correct']) for p in ALL if not V('C','C7',p)['anchors_correct']<V('C','C0',p)['anchors_correct']]
print('violations',bad,'max C7 ratio',max(V('C','C7',p)['anchors_correct']/V('C','C0',p)['anchors_correct'] for p in ALL))
print('== (5) B1 records vs refine_scored round 0; B2 vs round 1')
eq=True;cnt=0
for p in ALL:
    b0=get('B',1,'B0',p)
    for row,rd in (('B1',0),('B2',1)):
        for st in (2,3):
            if (('B',st,row,p)) in IDX:
                e=get('B',st,row,p); cnt+=1
                s=(e['met']['anchors_found'],e['met']['anchors_correct'])==(b0['rs'][rd]['anchors'],b0['rs'][rd]['correct'])
                if not s: eq=False; print(' NE',row,p,(e['met']['anchors_found'],e['met']['anchors_correct']),(b0['rs'][rd]['anchors'],b0['rs'][rd]['correct']))
print('records checked',cnt,'all equal',eq)
# baseline chi B0 (earliest matching earlier record)
def baseB(p):
    b0=get('B',1,'B0',p); k0=[(x['anchors'],x['correct']) for x in b0['rs']]
    for d,r in sorted(OLDB[p],key=lambda t:t[0]['run_id']):
        if [(x['anchors'],x['correct']) for x in r['refine_scored']]==k0: return d,r
def baseC(p): return OLDC[p][0]
print('B1 gplus b50 chi vs B0 chi')
for p in GP[3:]:
    e=get('B',3,'B1',p); d,r=baseB(p); print(p,f4(e['met']['chi']),f4(r['metrics']['chi']),'%+.4f'%(e['met']['chi']-r['metrics']['chi']),e['run_id'],d['run_id'])
print('== (6) B1 vs B0 chi HepTh b10-30')
mx=0
for p in HP[:9]:
    e=get('B',2,'B1',p); d,r=baseB(p); df=e['met']['chi']-r['metrics']['chi']; mx=max(mx,abs(df)); print(p,'%+.4f'%df)
print('max abs',mx)
print('== (7) B3 final correct vs B0, HepTh b10-30')
mx=0
for p in HP[:9]:
    a=V('B','B0',p)['anchors_correct']; b=V('B','B3',p)['anchors_correct']; print(p,a,b,'%+.2f%%'%(100.*(b-a)/a)); mx=max(mx,abs(100.*(b-a)/a))
print('max abs %',mx)
print('== (8) B4>=B5>=B6 final correct')
v=0
for p in ALL:
    c=[V('B',r,p)['anchors_correct'] for r in ('B4','B5','B6')]
    ok=c[0]>=c[1]>=c[2]
    if not ok: v+=1; print(' viol',p,c,'B0',V('B','B0',p)['anchors_correct'])
print('violations',v,'of 21')
