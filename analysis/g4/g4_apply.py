# builds the final exp_G4.tex from exp_G4.before_final.tex (hand-edited state) plus the records; JSON parsing only
from g4_final_stats import *
SRC='exp_G4.before_final.tex'
DST='/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/exp_G4.tex'
L=open(SRC).read().split('\n')   # L[i-1] = line i
def f4(x): return '%.4f'%x
def n(x): return '{:,}'.format(x).replace(',','{,}')
def nf(x): return '{:,.1f}'.format(x).replace(',','{,}')
def sg(x): return ('$+$' if x>=0 else '$-$')+'%.4f'%abs(x)
def pr(b,s): return out[(b,s,'perturbation')]['ps']
def mt(b,s): return pr(b,s)['matchable_nodes']
def rid(p,b,s): return out[(b,s,K[p])]['rid']
def rng(xs,f=f4): return f(min(xs))+' to '+f(max(xs))
def keep(a,b): return L[a-1:b]
def chk(a,b,sub):
    assert sub in '\n'.join(L[a-1:b]), (a,b,sub)
# ---- guarded byte-identical blocks
guard=keep(165,165)+keep(168,168)+keep(170,179)
# ---- header
H=[]
H.append(r"% Entry G4 of the logbook: gplus at higher noise, beta 0.6, 0.7 and 0.8, pipelines A, B and C (stage P, C, 1, 2 and 3 have results; all 9 pairs have a record for each of A, B and C). Design approved by the owner 2026-11-26, predictions and submission approved 2026-11-26. Complete.")
# ---- G4.2
T2=[]
T2.append(r"\tcap{G4.2}{gplus, $\chi$ of pipelines A, B and C by pair at $\beta$ 0.6 to 0.8. Each row is one pair, one cell per pipeline.}")
T2+=keep(214,218)
for b in (60,70,80):
    for s in range(3):
        c=M('C',b,s); a=M('A',b,s); bb=M('B',b,s)
        T2.append(r"\texttt{b%d\_s%d} & %s & %s & %s & %s & %s / %s & %s / %s \\"%(b,s,f4(a['chi']),f4(bb['chi']),f4(c['chi']),sg(bb['chi']-c['chi']),n(c['anchors_correct']),n(c['anchors_found']),n(bb['anchors_correct']),n(bb['anchors_found'])))
        T2.append(r"%% source: REC %s (C); REC %s (A); REC %s (B); metrics.chi, anchors\_correct, anchors\_found"%(rid('C',b,s),rid('A',b,s),rid('B',b,s)))
T2+=keep(240,242)
T2.append(r"\textbf{Fields:} Pair is the suffix of \texttt{gplus\_combined\_}. B $-$ C is the difference of $\chi$ on the same pair, from the unrounded $\chi$. All 27 cells have a record: the stop rule left no cell out. B anchors are the anchors after the Procrustes fit and the refinement (\texttt{metrics.anchors\_found}). A cell ignites if $\chi \ge 0.10$.")
T2.append(r"")
ign=lambda p,b:sum(M(p,b,s)['chi']>=0.10 for s in range(3))
assert [ign('A',60),ign('A',70),ign('A',80),ign('B',60),ign('B',70),ign('B',80),ign('C',60),ign('C',70),ign('C',80)]==[1,2,0,3,3,0,3,0,0]
T2.append(r"\textbf{Reading:} At $\beta$ 0.6 C ignites on 3 of 3 pairs ($\chi$ 0.3180 to 0.3258), B on 3 of 3 (0.4250 to 0.4333) and A on 1 of 3 (\texttt{b60\_s0} 0.4198; 0.0001 on \texttt{b60\_s1}, 0.0051 on \texttt{b60\_s2}). At $\beta$ 0.7 C ignites on 0 of 3 pairs (0.0089 to 0.0093), B on 3 of 3 (0.2171 to 0.2618) and A on 2 of 3 (\texttt{b70\_s1} 0.2490, \texttt{b70\_s2} 0.2189; 0.0108 on \texttt{b70\_s0}). At $\beta$ 0.8 no pipeline ignites: A gives 0.0017 to 0.0228, B 0.0266 to 0.0333 and C 0.0048 to 0.0054. B $-$ C is $+$0.0992 to $+$0.1153 at $\beta$ 0.6, $+$0.2078 to $+$0.2528 at 0.7 and $+$0.0214 to $+$0.0283 at 0.8.")
assert rng([chi('B',70,s) for s in range(3)])=='0.2171 to 0.2618' and rng([chi('B',80,s) for s in range(3)])=='0.0266 to 0.0333'
assert rng([chi('A',80,s) for s in range(3)])=='0.0017 to 0.0228'
assert rng([chi('B',70,s)-chi('C',70,s) for s in range(3)])=='0.2078 to 0.2528' and rng([chi('B',80,s)-chi('C',80,s) for s in range(3)])=='0.0214 to 0.0283'
# ---- G4.3
T3=[]
T3+=keep(247,252)
for b in (60,70,80):
    for s in range(3):
        for p in 'ABC':
            v=out[(b,s,K[p])]; m=v['m']
            T3.append(r"\texttt{b%d\_s%d} & %s & %s / %s (%s) & %s & %s & %s & %s \\"%(b,s,p,n(m['anchors_correct']),n(m['anchors_found']),f4(m['anchor_precision']),n(m['mapped']),f4(m['gamma']),nf(v['sec']),v['host']))
            T3.append(r"%% source: REC %s metrics, seconds; env.host"%v['rid'])
T3+=keep(283,285)
T3.append(r"\textbf{Fields:} For A and C the anchors are the ones the pipeline passes to propagation. For B the anchors are the ones after the fit and the refinement; the composite seed anchors of B are the C anchors of the same pair (equal to the C cells on all 9 pairs, for example 1{,}138 / 2{,}927, 1{,}146 / 2{,}921 and 1{,}156 / 2{,}908 at $\beta$ 0.6). The host of every A and B cell has CUDA (\texttt{env.cuda.available} true); no record is invalid.")
T3.append("")
T3.append(r"\textbf{Reading:} C finds 1{,}138 to 1{,}156 correct anchors at $\beta$ 0.6 (precision 0.3888 to 0.3975), 756 to 766 at 0.7 (0.2695 to 0.2740) and 420 to 467 at 0.8 (0.1530 to 0.1705). C maps 43{,}570 to 44{,}640 nodes at $\beta$ 0.6 and 3{,}346 to 3{,}611 at 0.7 and 0.8. B finds 2{,}410 to 3{,}130 correct anchors at $\beta$ 0.6 (precision 0.8383 to 0.9103), 1{,}615 to 2{,}752 at 0.7 (0.6445 to 0.8549) and 2{,}083 to 2{,}335 at 0.8 (0.7555 to 0.8041). B maps 52{,}874 to 54{,}848 nodes at $\beta$ 0.6, 31{,}039 to 33{,}995 at 0.7 and 3{,}944 to 5{,}375 at 0.8. A finds 2{,}821 / 3{,}237 on \texttt{b60\_s0} and 6 / 1{,}256 and 374 / 1{,}320 on the two pairs where it does not ignite; at $\beta$ 0.7 it finds 851 / 1{,}883 on \texttt{b70\_s0} (no ignition) and 2{,}202 / 2{,}871 and 1{,}582 / 2{,}451 on the two pairs where it ignites; at 0.8 it finds 317 / 1{,}650, 141 / 1{,}361 and 1{,}834 / 2{,}612 and maps 1{,}849 to 3{,}671 nodes. The anchor precision of A is 0.5308 or more on the 4 A cells at $\beta$ 0.5 to 0.7 that ignite and 0.4519 or less on the 5 that do not (the $\beta$ 0.5 cells are in Table G4.4 and G3).")
# check numbers in the Reading
assert rng([M('B',70,s)['anchors_correct'] for s in range(3)],n)=='1{,}615 to 2{,}752' and rng([M('B',80,s)['anchors_correct'] for s in range(3)],n)=='2{,}083 to 2{,}335'
assert rng([M('B',70,s)['mapped'] for s in range(3)],n)=='31{,}039 to 33{,}995' and rng([M('B',80,s)['mapped'] for s in range(3)],n)=='3{,}944 to 5{,}375'
assert rng([M('A',80,s)['mapped'] for s in range(3)],n)=='1{,}849 to 3{,}671'
ap=[]
for b in (50,60,70):
    for s in range(3):
        m=rec(G3['A'][s])['metrics'] if b==50 else M('A',b,s)
        ap.append((m['anchor_precision'],m['chi']>=0.10))
assert min(p for p,i in ap if i)>=0.5308 and max(p for p,i in ap if not i)<0.4520 and sum(i for p,i in ap)==4 and sum(not i for p,i in ap)==5
# ---- G4.4
T4=[]
T4.append(r"\tcap{G4.4}{gplus, $\chi$ of A, B and C at $\beta$ 0.5 (G3 records) and at $\beta$ 0.6 to 0.8 (G4 records), by pair seed.}")
T4.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}")
T4.append(r"\begin{tabular}{@{}llrrrr@{}}")
T4.append(r"\toprule")
T4.append(r"Pair seed & Pipeline & $\beta$ 0.5 & $\beta$ 0.6 & $\beta$ 0.7 & $\beta$ 0.8 \\")
T4.append(r"\midrule")
for p in 'ABC':
    for s in range(3):
        vals=[chi(p,b,s) for b in (50,60,70,80)]
        T4.append(r"\texttt{s%d} & %s & %s \\"%(s,p,' & '.join(f4(x) for x in vals)))
        ids=[G3[p][s]]+[rid(p,b,s) for b in (60,70,80)]
        T4.append(r"%% source: REC %s ($\beta$ 0.5, G3); REC %s, %s, %s ($\beta$ 0.6, 0.7, 0.8); metrics.chi"%tuple(ids))
    T4.append(r"mean & %s & %s \\"%(p,' & '.join(f4(st.mean([chi(p,b,s) for s in range(3)])) for b in (50,60,70,80))))
    T4.append(r"% source: arithmetic, mean of the three rows above")
T4.append(r"\bottomrule")
T4.append(r"\end{tabular}")
T4.append(r"\end{center}")
T4.append(r"\textbf{Fields:} The $\beta$ 0.5 cells are the cells of Table G3.3 (pairs \texttt{gplus\_combined\_b50\_s}$k$). The mean is over the three pair seeds. A cell ignites if $\chi \ge 0.10$.")
T4.append("")
mc=[st.mean([chi('C',b,s) for s in range(3)]) for b in (50,60,70,80)]
mb=[st.mean([chi('B',b,s) for s in range(3)]) for b in (50,60,70,80)]
ma=[st.mean([chi('A',b,s) for s in range(3)]) for b in (50,60,70,80)]
st_=lambda m:', '.join(f4(m[i]-m[i+1]) for i in range(3))
T4.append(r"\textbf{Reading:} The mean $\chi$ of C is 0.5109 at $\beta$ 0.5, 0.3229 at 0.6, 0.0091 at 0.7 and 0.0051 at 0.8 (steps %s). The mean $\chi$ of B is 0.5569, 0.4294, 0.2458 and 0.0289 (steps %s). The mean $\chi$ of A is 0.1791, 0.1417, 0.1596 and 0.0094 (steps 0.0374, $-$0.0179 and 0.1502). A ignites on 1 of 3 pairs at $\beta$ 0.5 (\texttt{s1}), 1 of 3 at 0.6 (\texttt{s0}), 2 of 3 at 0.7 (\texttt{s1}, \texttt{s2}) and 0 of 3 at 0.8; the pairs where it does not ignite are \texttt{s0} and \texttt{s2} at 0.5, \texttt{s1} and \texttt{s2} at 0.6 and \texttt{s0} at 0.7, so no pair seed fails at all three of $\beta$ 0.5 to 0.7. On each pair seed the $\chi$ of C and of B falls at each higher $\beta$ from 0.6; the $\chi$ of A rises from 0.6 to 0.7 on \texttt{s1} and \texttt{s2}."%(st_(mc),st_(mb)))
assert st_(mc)=='0.1880, 0.3139, 0.0040' and st_(mb)=='0.1276, 0.1836, 0.2169' and st_(ma)=='0.0374, -0.0179, 0.1502'
# ---- G4.5
T5=[]
T5.append(r"\tcap{G4.5}{gplus, mapped nodes as a share of the matchable nodes of the pair, by pair and pipeline. $\chi = $ share $\times$ $\gamma$ (Table G4.3).}")
T5.append(r"\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}")
T5.append(r"\begin{tabular}{@{}lrlll@{}}")
T5.append(r"\toprule")
T5.append(r"Pair & Matchable nodes & A mapped (share) & B mapped (share) & C mapped (share) \\")
T5.append(r"\midrule")
for b in (60,70,80):
    for s in range(3):
        T5.append(r"\texttt{b%d\_s%d} & %s & %s \\"%(b,s,n(mt(b,s)),' & '.join('%s (%s)'%(n(M(p,b,s)['mapped']),f4(M(p,b,s)['mapped']/mt(b,s))) for p in 'ABC')))
        T5.append(r"%% source: REC %s (A); REC %s (B); REC %s (C) metrics.mapped; REC %s pair_stats.matchable_nodes; arithmetic mapped / matchable"%(rid('A',b,s),rid('B',b,s),rid('C',b,s),out[(b,s,'perturbation')]['rid']))
T5.append(r"\bottomrule")
T5.append(r"\end{tabular}")
T5.append(r"\end{center}")
T5.append(r"\textbf{Fields:} Matchable nodes are from Table G4.1. Share is mapped nodes divided by matchable nodes, to 4 decimals.")
T5.append("")
T5.append(r"\textbf{Reading:} At $\beta$ 0.8 B maps 0.0441 to 0.0601 of the matchable nodes (3{,}944 to 5{,}375 nodes) with 2{,}083 to 2{,}335 correct anchors, and C maps 0.0374 to 0.0380. At $\beta$ 0.7 B maps 0.3277 to 0.3589 with 1{,}615 to 2{,}752 correct anchors and C maps 0.0375 to 0.0381. At $\beta$ 0.6 B maps 0.5394 to 0.5599 and C 0.4444 to 0.4554. A maps 0.0193 to 0.0194 on its two $\beta$ 0.6 failures, 0.0280 on its $\beta$ 0.7 failure and 0.0206 to 0.0410 at $\beta$ 0.8.")
sh=lambda p,b:[M(p,b,s)['mapped']/mt(b,s) for s in range(3)]
assert rng(sh('B',80))=='0.0441 to 0.0601' and rng(sh('C',80))=='0.0374 to 0.0380' and rng(sh('B',70))=='0.3277 to 0.3589' and rng(sh('C',70))=='0.0375 to 0.0381'
assert rng(sh('B',60))=='0.5394 to 0.5599' and rng(sh('C',60))=='0.4444 to 0.4554' and rng(sh('A',80))=='0.0206 to 0.0410'
assert f4(sh('A',70)[0])=='0.0280' and rng(sh('A',60)[1:])=='0.0193 to 0.0194'
# ---- Notes
N=[]
N+=keep(310,311)
N+=keep(312,315)
N+=keep(316,317)
N+=keep(318,321)
N.append(r"\item Hosts. A and B at $\beta$ 0.6 ran on \texttt{pleiades-0-23} with CUDA (RTX 6000 Ada): \texttt{env.cuda.available} is true in all 6 records. A and B at $\beta$ 0.7 ran on \texttt{pleiades-0-23} (6 records, CUDA true). A and B at $\beta$ 0.8 ran on \texttt{pleiades-0-17} (\texttt{b80\_s0}, \texttt{b80\_s2}) and \texttt{pleiades-0-23} (\texttt{b80\_s1}), all RTX 6000 Ada with CUDA true (6 records). So the 18 A and B records are valid and none was run again. C ran on CPU: \texttt{pleiades-1-3} (\texttt{b60\_s0}, \texttt{b60\_s1}), \texttt{pleiades-0-23} (\texttt{b60\_s2} and the three $\beta$ 0.7 cells) and \texttt{pleiades-1-10} (the three $\beta$ 0.8 cells). \texttt{env.cuda.available} is false in all 9 C records. The CUDA fault of \texttt{pleiades-1-10} (G3 Notes) does not apply to C: C is a CPU job and uses no GPU, so the $\beta$ 0.8 cells of C on that node are valid.")
N.append(r"% source: REC env.host, env.cuda.available, status\_exit of the 27 cell records (script g4\_final\_stats.py); G3 Notes (incident on pleiades-1-10)")
N+=keep(324,325)
N.append(r"\item Stage 2 was submitted on 2026-11-28 at 05:26 UTC at commit \texttt{c7c9688}: A at $\beta$ 0.7 as job 68358 (3 tasks, \texttt{--constraint=RTX6000ADA}) and B at $\beta$ 0.7 as job 68359 (3 tasks, \texttt{afterany:68358}, \texttt{--constraint=RTX6000ADA}, \texttt{--device cuda}).")
N+=keep(331,331)
N.append(r"\item Stage 2 result (exploratory): jobs 68358 and 68359 completed, 6 records with exit status ok and \texttt{env.cuda.available} true on \texttt{pleiades-0-23}. At $\beta$ 0.7 A ignites on 2 of 3 pairs ($\chi$ 0.0108, 0.2490, 0.2189) and B on 3 of 3 (0.2585, 0.2618, 0.2171). C does not ignite on these pairs (0.0089 to 0.0093). Table G4.2 has the cells.")
N+=keep(327,327)
N.append(r"\item Stop rule at $\beta$ 0.7: A ignites on 2 of 3 pairs and B on 3 of 3, so A and B both continue to $\beta$ 0.8. C is not under the stop rule. Stage 3 was submitted on 2026-11-28 at 21:42 UTC at commit \texttt{5a25c80} (code of \texttt{c7c9688} plus run records; \texttt{git diff --stat c7c9688 5a25c80 -- src scripts} is empty): A at $\beta$ 0.8 as job 68799 (3 tasks) and B at $\beta$ 0.8 as job 68800 (3 tasks, \texttt{afterany:68799}), same options as stage 2. The embed-only cells were not needed: A never stopped at a $\beta$ where B continued.")
N.append(r"% source: Table G4.2 (A $\chi$ 0.0108, 0.2490, 0.2189; B $\chi$ 0.2585, 0.2618, 0.2171); LOG submit\_g4\_s3.log (stamp 20261128T214232Z code=5a25c80 A=68799 B=68800); IDX, no embed-only record")
N.append(r"\item Stage 3 result (exploratory): jobs 68799 and 68800 completed, 6 records with exit status ok and \texttt{env.cuda.available} true. At $\beta$ 0.8 no pipeline ignites: A gives 0.0036, 0.0017 and 0.0228, B gives 0.0333, 0.0268 and 0.0266, C gives 0.0050, 0.0054 and 0.0048. The last cell (B on \texttt{b80\_s0}, job 68800\_0) ended on 2026-11-29 at 02:19 UTC (21:19 EST on 2026-11-28 in the job log). There is no $\beta$ above 0.8 in this entry, so the stop rule leaves out no cell.")
N.append(r"% source: REC 20261128T2142Z_gplus_combined_b80_s0_5b790848, 20261128T2154Z_gplus_combined_b80_s1_b6988bf9, 20261128T2158Z_gplus_combined_b80_s2_e3dd8526 (A); REC 20261128T2330Z_gplus_combined_b80_s0_30197491, 20261128T2331Z_gplus_combined_b80_s1_1ebbaa10, 20261128T2332Z_gplus_combined_b80_s2_d2abc5d2 (B); LOG g4\_w\_control\_b80\_20261128T214232Z\_68800\_0.out (Cell 0 done)")
N.append(r"\item The entry is complete: 9 pair records and 27 cell records (9 pairs $\times$ A, B and C), all cell records exploratory with exit status ok. The records carry code commits as follows: the 9 C cells, the 3 A cells at $\beta$ 0.6 and the 3 at 0.7 and the 3 B cells at 0.6 carry \texttt{c7c9688a9606}; the 3 B cells at $\beta$ 0.7 (started 2026-11-28 at 16:31 UTC, after the branch had moved to \texttt{5a25c80} at 05:43 UTC) and the 6 cells of stage 3 carry \texttt{5a25c80733fe}. \texttt{src} and \texttt{scripts} are the same in both commits. All records are marked dirty; \texttt{git status} shows only \texttt{results/runs} changes (untracked run directories and \texttt{index.jsonl}).")
N.append(r"% source: REC git.head, git.dirty, status, status\_exit of the 27 cell records; GIT git log, git diff --stat c7c9688 5a25c80 -- src scripts; git status")
N.append(r"\item Run time. A takes 13{,}101.2 to 28{,}476.8 s at $\beta$ 0.6 and 0.7 and 4{,}300.4 to 5{,}465.4 s at 0.8; B takes 13{,}458.2 to 18{,}597.7 s at 0.6 and 0.7 and 2{,}277.4 to 10{,}134.5 s at 0.8; C takes 25{,}838.6 to 44{,}966.0 s at 0.6, 5{,}434.4 to 6{,}205.9 s at 0.7 and 2{,}447.9 to 2{,}485.2 s at 0.8. No cell reached the 48 h limit. All 18 A and B cells together took 65.7 GPU-h (A 35.9, B 29.8) and the 9 C cells 34.8 CPU-h, against the estimate of at most 155 GPU-h and 117 CPU-h (Table G4.S4).")
N.append(r"% source: REC seconds of the 27 cell records (script g4\_final\_stats2.py); Table G4.S4")
N+=keep(332,341)
N.append(L[342-1].replace(r"(Table G4.S1 shows $+$0.0448 to $+$0.0466, from rounded $\chi$).",r"(Table G4.S1 shows $+$0.0448 to $+$0.0466, from rounded $\chi$). Outside the prediction: B $-$ C is $+$0.2078 to $+$0.2528 at $\beta$ 0.7 and $+$0.0214 to $+$0.0283 at 0.8, so it stays positive on all 9 pairs, but it is not at least $+$0.03 at $\beta$ 0.8 on any pair."))
assert N[-1]!=L[341]
N+=keep(343,345)
N.append(r"\item Prediction (8) holds for B and for C and fails for A. On each pair seed the $\chi$ of C falls at each higher $\beta$ (0.3180, 0.0089, 0.0050 on \texttt{s0}; 0.3258, 0.0090, 0.0054 on \texttt{s1}; 0.3250, 0.0093, 0.0048 on \texttt{s2}) and so does the $\chi$ of B (0.4333, 0.2585, 0.0333; 0.4250, 0.2618, 0.0268; 0.4298, 0.2171, 0.0266). The $\chi$ of A is 0.4198, 0.0108, 0.0036 on \texttt{s0} (falls), 0.0001, 0.2490, 0.0017 on \texttt{s1} and 0.0051, 0.2189, 0.0228 on \texttt{s2}; on \texttt{s1} and \texttt{s2} it rises from $\beta$ 0.6 to 0.7, so the prediction fails for A on 2 of 3 pair seeds.")
N.append(r"% source: Table G4.2; Table G4.4")
N.append(r"\item Decision rules. (a) B ignites at a $\beta$ where C does not: yes, at $\beta$ 0.7 on 3 of 3 pairs (B 0.2585, 0.2618, 0.2171; C 0.0089, 0.0090, 0.0093). The E3 pattern on HepTh (B holds where C fails) holds on gplus at overlap 0.09. At $\beta$ 0.8 neither ignites, so the pattern does not extend to overlap 0.04. (b) C ignites at $\beta$ 0.8: no, C gives 0.0050, 0.0054 and 0.0048 there, so composite anchors alone do not reach the end of the tested range on gplus. (c) A does not ignite at a $\beta$ where B ignites: this holds on 3 of the 6 pairs at $\beta$ 0.6 and 0.7 where B ignites and A does not: \texttt{b60\_s1} (A 0.0001, B 0.4250), \texttt{b60\_s2} (0.0051, 0.4298) and \texttt{b70\_s0} (0.0108, 0.2585). On the other 3 pairs A also ignites: B $-$ A is $+$0.0135 on \texttt{b60\_s0}, $+$0.0128 on \texttt{b70\_s1} and $-$0.0018 on \texttt{b70\_s2}. At $\beta$ 0.8 neither ignites. With one align seed per A cell, ``the adversarial step is not needed'' is supported on those 3 pairs only as far as A is not repeated (Next action 2).")
N.append(r"% source: Table G4.2; Table G4.4")
N.append(r"\item Outcomes without a prediction. C stops igniting between $\beta$ 0.6 and 0.7. B stops igniting between $\beta$ 0.7 and 0.8 (3 of 3 pairs at 0.7, 0 of 3 at 0.8). A ignites on 2 of 3 pairs at $\beta$ 0.7 and on 0 of 3 at 0.8, so it stops between 0.7 and 0.8. Stop-rule decisions: at $\beta$ 0.6 A (1 of 3) and B (3 of 3) continued; at 0.7 A (2 of 3) and B (3 of 3) continued; no cell was left out.")
N.append(r"% source: Table G4.2")
N.append(r"\end{itemize}")
# ---- Interpretation
I=[]
I.append(r"\f{Interpretation}")
I.append(r"\begin{itemize}[leftmargin=*,itemsep=0pt,topsep=1pt]")
I.append(r"\item \textbf{Main point:} On gplus, C stops igniting between $\beta$ 0.6 and 0.7. C ignites on 3 of 3 pairs at 0.6 ($\chi$ 0.3180 to 0.3258) and on 0 of 3 at 0.7 (0.0089 to 0.0093) and 0.8 (0.0048 to 0.0054). The mean $\chi$ falls by 0.3139 from 0.6 to 0.7 (97\%). Evidence: Table G4.4. Confidence: medium-low (three pairs per $\beta$, one record per cell, no $\beta$ between 0.6 and 0.7).")
I.append(r"\item \textbf{Main point:} B ignites at $\beta$ 0.7 where C does not, and B stops igniting between 0.7 and 0.8. B gives 0.2171 to 0.2618 on 3 of 3 pairs at 0.7, against 0.0089 to 0.0093 for C (B $-$ C $+$0.2078 to $+$0.2528). At 0.8 B gives 0.0266 to 0.0333 on 0 of 3 pairs; it is above C by $+$0.0214 to $+$0.0283, and both are below 0.10. Evidence: Tables G4.2 and G4.4. Confidence: medium-low (three pairs per $\beta$; one GAE seed).")
I.append(r"\item \textbf{Main point:} A ignites on 1 of 3 pairs at $\beta$ 0.5, 1 of 3 at 0.6, 2 of 3 at 0.7 and 0 of 3 at 0.8. The pair seed that fails changes with $\beta$ (\texttt{s0}, \texttt{s2} at 0.5; \texttt{s1}, \texttt{s2} at 0.6; \texttt{s0} at 0.7), so no pair seed fails at all three of 0.5 to 0.7. B ignites on 9 of 9 pairs at the same three $\beta$. Evidence: Table G4.4. Confidence: low (one align seed per A cell; whether A fails again on the same pair is not measured).")
I.append(r"\item \textbf{Main point:} On the 9 A cells at $\beta$ 0.5 to 0.7, A ignites when its anchor precision is 0.5308 or more (4 cells) and does not ignite when it is 0.4519 or less (5 cells). On the failed cells A finds 234 / 1{,}474, 262 / 1{,}353, 6 / 1{,}256, 374 / 1{,}320 and 851 / 1{,}883 correct anchors. This is the same pattern as the A failures of G3 at $\beta$ 0.5. Evidence: Table G4.3; G3. Confidence: low (nine cells; the precision and the ignition are two numbers per cell).")
I.append(r"\item \textbf{Main point:} On the 3 pairs where both A and B ignite, B $-$ A is $+$0.0135 (\texttt{b60\_s0}), $+$0.0128 (\texttt{b70\_s1}) and $-$0.0018 (\texttt{b70\_s2}). So when A finds its anchors, B is within 0.0135 of A. Evidence: Table G4.2. Confidence: low (three cells; one align seed per A cell).")
I.append(r"\item \textbf{Main point:} At $\beta$ 0.8 the limit is not the number of correct anchors. B has 2{,}083 to 2{,}335 correct anchors (precision 0.7555 to 0.8041), which is not less than at $\beta$ 0.7 (1{,}615 to 2{,}752) and 0.6 (2{,}410 to 3{,}130). But B maps only 3{,}944 to 5{,}375 of 89{,}409 to 89{,}593 matchable nodes (0.0441 to 0.0601), against 0.3277 to 0.3589 at 0.7 and 0.5394 to 0.5599 at 0.6. The $\gamma$ of B at 0.8 is 0.5542 to 0.6040, so $\chi$ is low because few nodes are mapped. A shows the same on \texttt{b80\_s2}: 1{,}834 correct anchors and 3{,}671 mapped nodes ($\chi$ 0.0228). Evidence: Tables G4.3 and G4.5. Confidence: medium-low (nine B cells and three A cells at 0.8; propagation settings are fixed by the code, so this shows the result and not the cause).")
I.append(r"\item \textbf{Main point:} The number of correct anchors does not set ignition across $\beta$. C ignites at $\beta$ 0.6 with 1{,}138 correct anchors, and B does not ignite at 0.8 with 2{,}083 or more. Within one $\beta$ the anchor count is not tested separately from the precision. Evidence: Table G4.3. Confidence: low.")
I.append(r"\item \textbf{Hypothesis:} At overlap 0.04 propagation does not spread from the anchors because the two graphs share too few edges. Support: the mapped share of B falls from 0.3277 to 0.3589 at overlap 0.09 to 0.0441 to 0.0601 at overlap 0.04 while its correct anchors do not fall. Test: run propagation on \texttt{b80\_s0} from about 2{,}000 anchors taken from the ground truth; if the mapped share stays near 0.06, the anchors are not the cause (not planned).")
I.append(r"\item \textbf{Hypothesis:} The stop of C is inside $\beta$ 0.6 to 0.7 and the stop of B and A is inside 0.7 to 0.8, and the stop is abrupt in each case. Support: C falls from 0.3229 to 0.0091 in one step; B falls from 0.2458 to 0.0289 in one step. Test: C at $\beta$ 0.65 and B at $\beta$ 0.75 (not planned).")
I.append(r"\item \textbf{Limits:} Three pairs per $\beta$, one align seed per A cell, one GAE seed, all records exploratory, and the ignition limit is the fixed value 0.10. The stop points are intervals between the tested $\beta$ values; no $\beta$ was tested inside them. Predictions were made for $\beta$ 0.6 only (except (1), (2) and (8)); the results at 0.7 and 0.8 have no prediction.")
I.append(r"\end{itemize}")
I.append(r"\f{Next actions}")
I.append(r"\begin{enumerate}[leftmargin=*,itemsep=0pt,topsep=1pt]")
I.append(r"\item Decide with the owner whether to locate the stop points: C at $\beta$ 0.65 (3 pairs), and B and A at $\beta$ 0.75. Each cell costs about as much as the cells in Table G4.3.")
I.append(r"\item Decide with the owner whether to add align seeds of A at $\beta$ 0.5, 0.6 and 0.7 (D-G4.4; G3 Next action 2). A did not ignite on 5 of 9 pairs at these $\beta$; the test shows whether the same pairs fail again.")
I.append(r"\item Decide with the owner whether to run the propagation test of the hypothesis on \texttt{b80\_s0} (anchors from the ground truth). It needs a script; no existing script does this.")
I.append(r"\item Decide with the owner whether to correct the status of the 9 pair records (confirmatory, set by the pair job script; the cells are exploratory).")
I.append(r"\item The 12 run directories of stages 2 and 3 and the \texttt{results/runs/index.jsonl} changes are not committed; the owner decides when to commit them.")
I.append(r"\end{enumerate}")
# ---- Rerun
R=keep(370,371)
R.append(r"\item Code: pairs at \texttt{948898f} (code of \texttt{42589b0}); cells of stage C, stage 1 and A of stage 2 at \texttt{c7c9688}; B of stage 2 and stage 3 ran in the tree of \texttt{5a25c80} (same \texttt{src} and \texttt{scripts}). The submit lines are direct \texttt{sbatch} calls as in G3, with \texttt{--time=48:00:00 --mem=64G} for every cell; the exact lines are in the logs named in the next line. Stage 3 is the same as stage 2 with \texttt{--betas 0.8}.")
R.append(r"% source: LOG submit_g4_20261126T225715Z.log; LOG submit_g4_s2.log (stage 2: A job 68358, B job 68359, \texttt{--betas 0.7}, same options as stage 1); LOG submit_g4_s3.log (stage 3: A job 68799, B job 68800, stamp 20261128T214232Z)")
R+=keep(374,379)
# ---- assemble
new=[]
new+=H+keep(2,5)
new.append(r"\entry{G4}{gplus at higher noise: pipelines A, B and C at $\beta$ 0.6, 0.7 and 0.8}{2026-11-26, approved 2026-11-26}{2026-11-28}{exploratory}")
new+=keep(7,7)
new.append(r"\item \hd{Date}{plan 2026-11-26; design approved by the owner 2026-11-26; predictions and submission approved 2026-11-26; stage P, stage C and stage 1 submitted 2026-11-26 at 22:57 UTC; results of stage P, C and stage 1 written 2026-11-28; stage 2 submitted 2026-11-28 at 05:26 UTC (A ended 09:33 to 13:26 UTC, B 20:30 to 21:41 UTC); stage 3 submitted 2026-11-28 at 21:42 UTC (A ended 22:58 to 23:29 UTC, B 00:10 to 02:19 UTC on 2026-11-29); all results written; last cell (B on \texttt{b80\_s0}, job 68800\_0) ended 2026-11-29 at 02:19 UTC}")
new+=keep(9,9)
new.append(r"\item \hd{Commit}{plan written at \texttt{948898f}; code of the cells \texttt{42589b0} (unchanged up to \texttt{5a25c80}); G4 needs no code change. The 9 pair records carry \texttt{948898f}. Of the 27 cell records, 18 carry \texttt{c7c9688} (the G5 code changes; default path checked by K15, see G5) and 9 carry \texttt{5a25c80} (B at $\beta$ 0.7 and the cells of stage 3; \texttt{src} and \texttt{scripts} equal those of \texttt{c7c9688}); the tree was dirty only by untracked \texttt{results/runs} directories}")
new+=keep(11,13)
new.append(r"\item \hd{Compute}{estimate (Table G4.S4): at most 27 pipeline cells, at most 155 GPU-h and 117 CPU-h. Measured (Table G4.3): pair job 6.3 to 8.6 s per pair on \texttt{pleiades-1-3}; the 18 cells of A and B took 65.7 GPU-h in all, on \texttt{pleiades-0-23} (14 cells) and \texttt{pleiades-0-17} (4 cells), RTX 6000 Ada with CUDA; A 4{,}300.4 to 28{,}476.8 s and B 2{,}277.4 to 18{,}597.7 s per cell; C 25{,}838.6 to 44{,}966.0 s at $\beta$ 0.6, 5{,}434.4 to 6{,}205.9 s at 0.7 and 2{,}447.9 to 2{,}485.2 s at 0.8, on CPU (34.8 CPU-h in all)}")
new.append(r"% source: REC of the cells in Table G4.3; REC of the 9 pair records, seconds; script g4\_final\_stats2.py")
new.append(r"\item \hd{Tracker}{\texttt{results/runs/index.jsonl}; logs \texttt{g4\_*\_20261126T225715Z*}, \texttt{submit\_g4\_s2.log} and \texttt{submit\_g4\_s3.log} (with \texttt{g4\_*\_20261128T052648Z*} and \texttt{g4\_*\_20261128T214232Z*}) in \texttt{/data/mmyatmau/Graph-De-Anonymization/logs}; run ids in the \texttt{\% source} comment under each table row}")
new+=keep(17,19)
# Question: unchanged
new+=keep(20,164)   # up to S5 reading (line 163) and blank 164
new+=keep(165,180)
new+=keep(181,212)  # Observations, G4.1
new+=T2+T3+T4+T5+N+I+R
new.append(r"\end{document}")
new.append("")
txt='\n'.join(new)
# ---- guards: byte-identical blocks
for g in guard: assert g in txt.split('\n')
open(DST,'w').write(txt)
print('written',len(new))
