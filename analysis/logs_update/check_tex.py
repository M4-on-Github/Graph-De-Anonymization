import re,sys,json
for f in sys.argv[1:]:
    s=open(f).read()
    body='\n'.join(l.split('%')[0] if '\\%' not in l else re.sub(r'(?<!\\)%.*','',l) for l in s.split('\n'))
    t=re.sub(r'\\[{}]','',body)
    print(f,'braces',t.count('{')-t.count('}'))
    st=[]
    for m in re.finditer(r'\\(begin|end)\{(\w+\*?)\}',body):
        if m.group(1)=='begin': st.append(m.group(2))
        else:
            assert st and st.pop()==m.group(2),(f,m.group(2))
    print(' env stack left',st)
    # column counts in longtable/tabular
    for m in re.finditer(r'\\begin\{(longtable|tabular)\}(?:\[.*?\])?\{(.*?)\}\n(.*?)\\end\{\1\}',body,re.S):
        spec=m.group(2); ncol=len(re.findall(r'p\{[^}]*\}|[lrc]',re.sub(r'@\{[^}]*\}','',spec)))
        bad=0
        for row in m.group(3).split('\\\\')[:-1]:
            r=row.strip()
            r=re.sub(r'\\(toprule|midrule|bottomrule|endhead|endfoot)','',r).strip()
            if not r: continue
            n=len(re.findall(r'(?<!\\)&',r))+1
            if n!=ncol: bad+=1; print('  bad row',n,ncol,r[:70])
        print(' table cols',ncol,'bad',bad)
