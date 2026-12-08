import re,collections
from g4_final_stats import *
t=open('/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/exp_G4.tex').read()
lines=t.split('\n')
# brace balance per non-comment line text overall
body='\n'.join(l for l in lines if not l.lstrip().startswith('%'))
body=re.sub(r'\\[{}]','',body)
print('braces',body.count('{')-body.count('}'))
envs=collections.Counter()
for m in re.finditer(r'\\(begin|end)\{(\w+)\}',body): envs[m.group(2)]+=1 if m.group(1)=='begin' else -1
print('env imbalance',{k:v for k,v in envs.items() if v})
# column counts
for m in re.finditer(r'\\begin\{tabular\}\{@\{\}(.*?)@\{\}\}(.*?)\\end\{tabular\}',body,re.S):
    spec=m.group(1); spec2=re.sub(r'p\{[^}]*\}','p',spec); ncol=len(spec2)
    bad=[]
    for row in m.group(2).split('\n'):
        if row.rstrip().endswith('\\\\') and not row.startswith('\\') or row.startswith('\\texttt') and row.rstrip().endswith('\\\\'):
            r=re.sub(r'\\&','',row); c=r.count('&')+1
            if c!=ncol: bad.append((c,row[:50]))
    print('tabular',spec,ncol,'bad rows',bad)
print('TODO count',t.count('TODO'), [l[:80] for l in lines if 'TODO' in l])
print('stale phrases',[p for p in ['no result yet','not submitted','no record yet','does not include them','Partial'] if p in t])
print('double backslash beta',t.count('\\\\beta'))
# guards
orig=open('exp_G4.before_final.tex').read().split('\n')
for a,b in ((165,165),(168,168),(170,179)):
    assert orig[a-1:b]==lines[[i for i,l in enumerate(lines) if l==orig[a-1]][0]:][:b-a+1]
print('guards identical')
# commits
cnt=collections.Counter(v['git'] for k,v in out.items() if k[2]!='perturbation'); print(cnt)
print(collections.Counter(v['git'] for k,v in out.items() if k[2]=='perturbation'))
print(collections.Counter(v['host'] for k,v in out.items() if k[2] in('adv_gd','adv_gd_w_control')))
print(all(v['status']=='exploratory' and v['exit']=='ok' for k,v in out.items() if k[2]!='perturbation'), all(v['cuda'] for k,v in out.items() if k[2] in('adv_gd','adv_gd_w_control')), all(v['cuda'] is False for k,v in out.items() if k[2]=='ours_composite_centrality'))
print(len([k for k in out if k[2]!='perturbation']))
