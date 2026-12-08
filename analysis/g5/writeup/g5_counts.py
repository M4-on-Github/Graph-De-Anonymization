from g5_load import *
import collections
print('total ablation records',len(L))
print(collections.Counter((e['side'],e['stage'],e['exit'],e['status']) for e in L))
# stage 3
s3=[e for e in L if e['stage']==3]
print(len(s3),collections.Counter((e['side'],e['row'],e['pair'][-6:]) for e in s3))
print('B stage3 cuda',collections.Counter((e['cuda'],e['host']) for e in s3 if e['side']=='B'))
print('C stage3 host',collections.Counter((e['cuda'],e['host']) for e in s3 if e['side']=='C'))
print('all B cuda',collections.Counter(e['cuda'] for e in L if e['side']=='B'))
print('dup keys',[k for k,v in IDX.items() if len(v)>1])
print('git',collections.Counter(e['rec']['git']['head'] for e in L))
print('abl_row==row',all(e['abl_row']==e['row'] for e in L))
print('stage1 total',sum(1 for e in L if e['stage']==1),'stage2',sum(1 for e in L if e['stage']==2))
print(collections.Counter((e['side'],e['stage']) for e in L))
print(collections.Counter((e['side']) for e in L if e['stage']<3))
for e in s3: print(e['run_id'],e['row'],e['host'],e['cuda'],e['sec'],e['exit'],e['rec'].get('phases'))
