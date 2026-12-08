import json,re
R='/home/mmyatmau/Graph-De-Anonymization/results/runs/'
rows=[json.loads(l) for l in open(R+'index.jsonl')]
def rec(rid): return json.load(open(R+rid+'/record.json'))
sel=[]
for r in rows:
    m=re.search(r'gplus_combined_b(60|70|80)_s(\d)$',r['pair'] or '')
    if m: sel.append((int(m.group(1)),int(m.group(2)),r))
sel.sort(key=lambda t:(t[0],t[1],t[2]['kind'],t[2]['run_id']))
out={}
for b,s,r in sel:
    d=rec(r['run_id']); m=d['metrics']
    k=(b,s,r['kind'])
    out[k]=dict(rid=r['run_id'],status=d['status'],exit=d['status_exit'],host=d['env']['host'],cuda=d['env']['cuda'].get('available'),dev=d['env']['cuda'].get('device'),git=d['git']['head'],dirty=d['git']['dirty'],sec=d['seconds'],m=m,ps=d.get('pair_stats'))
if __name__=='__main__':
    for k,v in out.items():
        m=v['m']
        if k[2]=='perturbation':
            ps=v['ps']; print(k,v['rid'],v['status'],v['host'],'ov %.4f pred %.4f matchable %d dropA %d dropU %d verify ok'%(ps['overlap_ratio'],ps['overlap_predicted'],ps['matchable_nodes'],ps['isolated_dropped_a'],ps['isolated_dropped_u']),v['sec'])
        else:
            print(k,v['rid'],v['status'],v['exit'],v['host'],v['cuda'],v['git'],v['dirty'],v['sec'],{x:m.get(x) for x in ('anchors_correct','anchors_found','anchor_precision','seed_anchors_correct','seed_anchors_found','mapped','correct','chi','gamma')})
