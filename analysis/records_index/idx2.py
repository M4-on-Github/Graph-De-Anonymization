import json,subprocess,collections,re,sys
R='/home/mmyatmau/Graph-De-Anonymization'
idx=[json.loads(l) for l in open(R+'/results/runs/index.jsonl') if l.strip()]
cor={}
for l in open(R+'/results/runs/corrections.jsonl'):
    if l.strip():
        c=json.loads(l); cor[c['run_id']]=c
out=subprocess.check_output(['git','-C',R,'log','--diff-filter=A','--name-only','--format=C %h','--','results/runs/*/record.json']).decode()
com={};cur=None
for ln in out.splitlines():
    if ln.startswith('C '): cur=ln[2:]
    elif ln.strip():
        com[ln.split('/')[2]]=cur
def sh(c): return c
rows=collections.defaultdict(lambda: collections.defaultdict(int))
stat=collections.defaultdict(lambda: collections.Counter())
nonok=collections.defaultdict(list)
nocom=[]
for r in idx:
    st=r['status']
    if r['run_id'] in cor: st=cor[r['run_id']]['new']
    k=r['kind']; c=com.get(r['run_id'])
    if c is None: nocom.append(r['run_id'])
    rows[k][c]+=1; stat[k][st]+=1
    if r['status_exit']!='ok': nonok[k].append((r['run_id'],r['status_exit'],c))
print('total',len(idx),'corrections',len(cor),'overlaid lines',sum(1 for r in idx if r['run_id'] in cor),'nocommit',nocom[:5],len(nocom))
tc=collections.Counter()
for k in sorted(rows):
    print(k,sum(rows[k].values()),dict(stat[k]),dict(rows[k]),nonok.get(k,''))
    tc.update(stat[k])
print(tc)
json.dump({'rows':{k:dict(v) for k,v in rows.items()},'stat':{k:dict(v) for k,v in stat.items()}},open('idx2_out.json','w'))
