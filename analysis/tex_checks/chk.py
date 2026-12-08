import re
p='/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/slide_main.tex'
s=open(p).read()
def strip(s):
    L=[]
    for ln in s.split('\n'):
        out='';i=0
        while i<len(ln):
            if ln[i]=='\\' and i+1<len(ln): out+=ln[i:i+2]; i+=2; continue
            if ln[i]=='%': break
            out+=ln[i]; i+=1
        L.append(out)
    return '\n'.join(L)
t=strip(s)
t2=re.sub(r'\\[\\{}%&$#_]','',t)
print('braces',t2.count('{'),t2.count('}'),'brackets',t2.count('['),t2.count(']'),'parens-less')
stack=[]
for m in re.finditer(r'\\(begin|end)\{(\w+\*?)\}',t):
    k,n=m.groups()
    if k=='begin': stack.append(n)
    else:
        assert stack and stack[-1]==n,(n,stack[-3:]); stack.pop()
print('env stack empty',not stack)
frames=re.findall(r'\\begin\{frame\}.*?\\end\{frame\}',t,flags=re.S)
print('frames',len(frames))
for fr in frames:
    f2=re.sub(r'\\[\\{}%&$#_]','',fr)
    if f2.count('{')!=f2.count('}'): print('brace imbalance',fr[:70])
    if re.sub(r'\\\$','',fr).count('$')%2: print('odd dollar',fr[:70])
    if fr.count('(')!=fr.count(')'):
        pass
# tikz paths: parens balance inside tikzpicture
for m in re.finditer(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}',t,flags=re.S):
    x=m.group(0)
    if x.count('(')!=x.count(')'): print('paren imbalance in tikz',x[:80].replace('\n',' '))
# every tabular's &-count per row
for m in re.finditer(r'\\begin\{tabular\}\{(.*?)\}\n(.*?)\\end\{tabular\}',t,flags=re.S):
    pass
# number of frames in order of text
print('rulerow def', '\\newcommand{\\rulerow}' in s, 'chiaxesg def','\\newcommand{\\chiaxesg}' in s, 'tag style','tag/.style' in s)
