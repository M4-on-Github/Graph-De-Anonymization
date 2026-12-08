import json,re,collections,os
R='/home/mmyatmau/Graph-De-Anonymization/results/runs/'
def load():
    rows=[json.loads(l) for l in open(R+'index.jsonl')]
    out=[]
    for d in rows:
        if 'ablation' not in d['kind']: continue
        p=R+d['run_id']+'/record.json'
        rec=json.load(open(p)) if os.path.exists(p) else None
        m=re.search(r'G5 stage (\d) row (\w+):',d['note'])
        e=dict(run_id=d['run_id'],kind=d['kind'],side='C' if d['kind'].startswith('ours') else 'B',
          stage=int(m.group(1)) if m else None,row=m.group(2) if m else None,pair=d['pair'],
          exit=d['status_exit'],git=d['git'],started=d['started_utc'],note=d['note'],idx=d,rec=rec)
        e['ds']='hepth' if d['pair'].startswith('cit') else 'gplus'
        mm=re.search(r'_b(\d+)_s(\d+)$',d['pair']); e['beta']=int(mm.group(1))/100.; e['ps']=int(mm.group(2))
        if rec:
            e['met']=rec['metrics']; e['phases']=rec.get('phases'); e['ablation_row']=rec.get('ablation_row')
            e['cuda']=rec['env']['cuda'] if 'env' in rec else None
            e['refine_scored']=rec.get('refine_scored')
        out.append(e)
    return out
