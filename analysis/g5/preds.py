from common import *
import hashlib
exec(open('tables.py').read().split("out=open('tables_per_pair.md'")[0].split('from common import *')[1])
def anch(e):
    for o in e['rec']['outputs']:
        if os.path.basename(o['path']).startswith('anchors_'): return o
print('== (2) C1 vs C3 anchor lists (output file sha256; stage1 and stage2 files)')
for st in (1,2):
  for p in (HP if st==2 else ALL):
    a=IDX[('C',st,'C1',p)];b=IDX[('C',st,'C3',p)]
    oa,ob=anch(a),anch(b)
    ta=open('/home/mmyatmau/Graph-De-Anonymization/'+oa['path']).read().split('\n'); tb=open('/home/mmyatmau/Graph-De-Anonymization/'+ob['path']).read().split('\n')
    sa=set(ta);sb=set(tb)
    print(st,p,'sha_same',oa['sha256']==ob['sha256'],'found',g(a,'anchors_found'),g(b,'anchors_found'),'correct',g(a,'anchors_correct'),g(b,'anchors_correct'),'|only C1|',len(sa-sb),'|only C3|',len(sb-sa),a['run_id'],b['run_id'])
