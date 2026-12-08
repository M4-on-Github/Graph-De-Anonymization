import json,collections,sys
exec(open('/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/g7_lib.py').read())
idx=[json.loads(l) for l in open('results/runs/index.jsonl')]
def load(rid): return json.load(open('results/runs/%s/record.json'%rid))
BETAS=['b10','b20','b30','b40','b50']; SEEDS=['s0','s1','s2']
cells={}  # (side,row,beta,seed)->dict
sec=collections.defaultdict(list)
s1sec=collections.defaultdict(list)
for r in idx:
    k=r['kind']
    if k not in ('ours_composite_centrality_ablation','adv_gd_w_control_ablation') or 'HepTh' not in r['pair']: continue
    rec=load(r['run_id']); m=rec['metrics']; row=rec['ablation_row']
    b=r['pair'].split('_')[1]; s=r['pair'].split('_')[2]
    side='C' if k.startswith('ours') else 'B'
    stage=r['note'].split(' row')[0][-1]
    if stage=='2':
        cells[(side,row,b,s)]=dict(found=m['anchors_found'],corr=m['anchors_correct'],chi=m['chi'],rid=r['run_id'],sec=rec['seconds'],
           sfound=m.get('seed_anchors_found'),scorr=m.get('seed_anchors_correct'))
        sec[(side,b)].append(rec['seconds'])
    else:
        s1sec[(side,b)].append(rec['seconds'])
        if row in ('C0','B0'):
            cells[(side,row,b,s,'s1')]=dict(found=m['anchors_found'],corr=m['anchors_correct'],sfound=m.get('seed_anchors_found'),scorr=m.get('seed_anchors_correct'),rid=r['run_id'],sec=rec['seconds'])
# defaults with chi: existing C records and B records
for r in idx:
    if not r['pair'] or not r['pair'].startswith('cit-HepTh_b') or r['pair'].count('_')!=2: continue
    b=r['pair'].split('_')[1]; s=r['pair'].split('_')[2]
    if b not in BETAS or s not in SEEDS: continue
    if r['kind']=='ours_composite_centrality' and r['status_exit']=='ok':
        rec=load(r['run_id'])
        if 'sweep_nominal/' not in rec.get('pair_dir',''): continue
        key=('C','C0',b,s)
        if key in cells: print('dup C0',key,cells[key]['rid'],r['run_id'])
        else: cells[key]=dict(found=rec['metrics']['anchors_found'],corr=rec['metrics']['anchors_correct'],chi=rec['metrics']['chi'],rid=r['run_id'],sec=rec['seconds'])
    if r['kind']=='adv_gd_w_control' and r['status_exit']=='ok':
        rec=load(r['run_id'])
        if rec.get('arm')!='B' and 'arm B' not in r['note'] : 
            pass
        if 'sweep_nominal/' not in rec.get('pair_dir','') : continue
        arm=rec.get('arm') or rec.get('cfg',{}).get('arm')
        key=('B','B0',b,s)
        info=dict(found=rec['metrics']['anchors_found'],corr=rec['metrics']['anchors_correct'],chi=rec['metrics']['chi'],rid=r['run_id'],sec=rec['seconds'],arm=arm,sfound=rec['metrics'].get('seed_anchors_found'),scorr=rec['metrics'].get('seed_anchors_correct'))
        cells.setdefault(key+('all',),[]).append(info)
import pickle
pickle.dump((cells,dict(sec),dict(s1sec)),open('/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/hep.pkl','wb'))
for k,v in cells.items():
    if len(k)==5 and k[4]=='all': print(k,[(x['rid'],x['arm'],round(x['chi'],4)) for x in v])
