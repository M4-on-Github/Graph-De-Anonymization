import json,re,os,collections
R='/home/mmyatmau/Graph-De-Anonymization/results/runs/'
INDEX=[json.loads(l) for l in open(R+'index.jsonl')]
def rec(rid): return json.load(open(R+rid+'/record.json'))
HP=['cit-HepTh_b%d_s%d'%(b,s) for b in (10,20,30,40,50) for s in (0,1,2)]
GP=['gplus_combined_b%d_s%d'%(b,s) for b in (10,50) for s in (0,1,2)]
ALL=HP+GP
def load_abl():
    out=[]
    for d in INDEX:
        if 'ablation' not in d['kind']: continue
        m=re.search(r'G5 stage (\d) row (\w+):',d['note'])
        e=dict(run_id=d['run_id'],kind=d['kind'],side='C' if d['kind'].startswith('ours') else 'B',stage=int(m.group(1)),row=m.group(2),pair=d['pair'],exit=d['status_exit'],idx=d)
        r=rec(d['run_id']); e['rec']=r; e['met']=r['metrics']; e['cuda']=r['env']['cuda'].get('available'); e['host']=r['env']['host']; e['status']=r['status']; e['abl_row']=r.get('ablation_row'); e['rs']=r.get('refine_scored'); e['sec']=r['seconds']
        out.append(e)
    return out
L=load_abl()
IDX={}
for e in L: IDX.setdefault((e['side'],e['stage'],e['row'],e['pair']),[]).append(e)
def get(side,stage,row,pair):
    v=IDX[(side,stage,row,pair)]
    assert len(v)==1,(side,stage,row,pair,len(v))
    return v[0]
def mean(x): return sum(x)/len(x)
def n(x): return '{:,}'.format(x).replace(',','{,}')
def n1(x): return '{:,.1f}'.format(x).replace(',','{,}')
def f4(x): return '%.4f'%x
def f3(x): return '%.3f'%x
# non-ablation (earlier) records
def old(kind):
    out=collections.defaultdict(list)
    for d in INDEX:
        if d['kind']==kind and d['status_exit']=='ok':
            r=rec(d['run_id'])
            if kind=='adv_gd_w_control' and r.get('arm')!='B': continue
            out[d['pair']].append((d,r))
    return out
OLDC=old('ours_composite_centrality'); OLDB=old('adv_gd_w_control')
