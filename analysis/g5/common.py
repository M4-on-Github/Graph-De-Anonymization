import sys;sys.path.insert(0,'/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/e651d36c-4c14-4933-b477-b7350efffd72/scratchpad/g5_analysis')
from load import *
L=load()
IDX={}
for e in L: IDX[(e['side'],e['stage'],e['row'],e['pair'])]=e
def g(e,k):
    if e is None: return None
    return e['met'].get(k)
def F(x,n=3):
    if x is None: return 'missing'
    if isinstance(x,float): return ('%.'+str(n)+'f')%x
    return str(x)
HP=['cit-HepTh_b%d_s%d'%(b,s) for b in (10,20,30,40,50) for s in (0,1,2)]
GP=['gplus_combined_b%d_s%d'%(b,s) for b in (10,50) for s in (0,1,2)]
ALL=HP+GP
# old records
def oldrecs():
    rows=[json.loads(l) for l in open(R+'index.jsonl')]
    out=collections.defaultdict(list)
    for d in rows:
        if d['kind'] in('ours_composite_centrality','adv_gd_w_control'):
            rec=json.load(open(R+d['run_id']+'/record.json'))
            if d['kind']=='adv_gd_w_control' and rec.get('arm')!='B': continue
            if d['status_exit']!='ok': continue
            out[(d['kind'],d['pair'])].append((d,rec))
    return out
OLD=oldrecs()
