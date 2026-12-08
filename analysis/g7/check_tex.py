import json, re, csv, collections, sys
S="/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/g7/"
tex=open("overleaf_writeups/exp_G7.tex").read().split("\n")
# independent aggregation from the index (chi) and record.json (seeds)
agg=collections.defaultdict(list); seeds=collections.defaultdict(list)
for l in open("results/runs/index.jsonl"):
    r=json.loads(l); m=re.match(r"G7 stage 2 row (F[01]{6}):", r.get("note","") or "")
    if not m: continue
    side={"adv_gd_w_control_ablation":"B","ours_composite_centrality_ablation":"C"}[r["kind"]]
    agg[(side,m.group(1),r["beta"])].append(r["chi"])
    if side=="B":
        rec=json.load(open("results/runs/%s/record.json"%r["run_id"]))
        mt=rec["metrics"]; seeds[(m.group(1),r["beta"])].append((mt["seed_anchors_correct"],mt["seed_anchors_found"]))
def block(n):
    i=[k for k,l in enumerate(tex) if l.startswith("\\tcap{G7.%d}"%n)][0]
    j=[k for k,l in enumerate(tex) if k>i and (l.startswith("\\tcap{G7.") or l.startswith("\\paragraph{Notes}"))][0]
    return tex[i:j]
bad=0; nrows=0
for l in block(2):
    m=re.match(r"\\texttt\{(F[01]{6})\} & (.*?) & (.*)\\\\",l)
    if not m: continue
    nrows+=1; cells=[c.strip() for c in m.group(3).split("&")]
    for b,c in zip((0.1,0.2,0.3,0.4,0.5),cells):
        v=agg[("C",m.group(1),b)]; exp="%.4f (%d)"%(sum(v)/3,sum(x>=0.10 for x in v))
        if c!=exp: bad+=1; print("G7.2",m.group(1),b,repr(c),"expected",exp)
print("G7.2 rows",nrows,"bad cells",bad)
bad=0; nrows=0
for l in block(3):
    m=re.match(r"\\texttt\{(F[01]{6})\} & (.*)\\\\",l)
    if not m: continue
    nrows+=1; cells=[c.strip() for c in m.group(2).split("&")]
    for b,c in zip((0.1,0.2,0.3,0.4,0.5),cells):
        v=agg[("B",m.group(1),b)]; s=seeds[(m.group(1),b)]
        exp="%.4f (%d); %.1f / %.1f"%(sum(v)/3,sum(x>=0.10 for x in v),sum(x[0] for x in s)/3,sum(x[1] for x in s)/3)
        if c!=exp: bad+=1; print("G7.3",m.group(1),b,repr(c),"expected",exp)
print("G7.3 rows",nrows,"bad cells",bad)
# tables 1, 4-8 and prose: every number token must occur in the analysis outputs or my facts
md=open(S+"g7_tables.md").read()+open(S+"run.out").read()+open(S+"tex_out/facts.txt").read()
def toks(s):
    s=s.replace("{,}","").replace("$-$","-").replace("−","-").replace("$","")
    return re.findall(r"-?\d+\.\d+|\d{2,}",s)
mdt=set(toks(md.replace(",","")))|set(t.lstrip("-+") for t in toks(md.replace(",","")))
for n in (1,4,5,6,7,8):
    miss=collections.Counter()
    for l in block(n):
        if l.startswith("%"): continue
        for t in toks(l):
            if t not in mdt and t.lstrip("-") not in mdt: miss[t]+=1
    print("G7.%d tokens not found in analysis outputs:"%n, dict(miss))
