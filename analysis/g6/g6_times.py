import json,re,os
R='/home/mmyatmau/Graph-De-Anonymization/results/runs'
rows=[json.loads(l) for l in open(R+'/index.jsonl') if l.strip()]
def recs(kind,pair):
    return [r for r in rows if r['kind']==kind and r['pair']==pair and r['status_exit']=='ok']
def log(rid): 
    p=R+'/'+rid+'/stderr.log'
    return open(p).read() if os.path.exists(p) else ''
def gae(t): return sum(float(x) for x in re.findall(r'embedded [\d,]+ nodes -> \d+d in (\d+)s',t))
def prop(t):
    s=re.findall(r'sweep\s+\d+\s+stage \d+\s+\S+ -> [\d,]+ mapped\s+(\d+)s',t)
    return float(s[-1]) if s else None
def fp(t): return sum(float(x) for x in re.findall(r'wrote composite_fingerprint_G\d\.npz \(([\d.]+)s\)',t))
tot={}
for b in (50,60,70,80):
  for s in (0,1,2):
    pr='gplus_combined_b%d_s%d'%(b,s)
    out=[pr]
    for kind,tag in (('adv_gd','A'),('adv_gd_w_control','B'),('ours_composite_centrality','C')):
        rs=recs(kind,pr)
        for r in rs:
            t=log(r['run_id'])
            out.append('%s %s chi=%.4f sec=%.0f gae=%.0f prop=%s fp=%.0f'%(tag,r['run_id'][-8:],r['chi'],r['seconds'],gae(t),prop(t),fp(t)))
    print(' | '.join(out))
