import json,re
S=json.load(open('g4_sections.json'))
src=open('exp_G4.orig.tex').read()
def rep(old,new,cnt=1):
    global src
    assert src.count(old)==cnt,(old[:60],src.count(old))
    src=src.replace(old,new)
# 1 header comment
rep("% Entry G4 of the logbook: gplus at higher noise, beta 0.6, 0.7 and 0.8, pipelines A, B and C. Stage P, stage C and stage 1 submitted 2026-11-26; design approved by the owner 2026-11-26, predictions and submission approved 2026-11-26.",
    "% Entry G4 of the logbook: gplus at higher noise, beta 0.6, 0.7 and 0.8, pipelines A, B and C. Stage P, stage C and stage 1 submitted 2026-11-26 and complete (results written 2026-11-28); stage 2 (beta 0.7, A then B) submitted 2026-11-28, no result yet; stage 3 (beta 0.8) not submitted; design approved by the owner 2026-11-26, predictions and submission approved 2026-11-26. Partial result.")
rep("\\entry{G4}{gplus at higher noise: pipelines A, B and C at $\\beta$ 0.6, 0.7 and 0.8}{2026-11-26}{open}{design}",
    "\\entry{G4}{gplus at higher noise: pipelines A, B and C at $\\beta$ 0.6, 0.7 and 0.8}{2026-11-26, approved 2026-11-26}{2026-11-28 (partial: stage P, C and stage 1; stage 2 submitted)}{exploratory}")
rep("\\item \\hd{Date}{plan 2026-11-26; design approved by the owner 2026-11-26; predictions and submission approved 2026-11-26; stage P, stage C and stage 1 submitted 2026-11-26}",
    "\\item \\hd{Date}{plan 2026-11-26; design approved by the owner 2026-11-26; predictions and submission approved 2026-11-26; stage P, stage C and stage 1 submitted 2026-11-26 at 22:57 UTC; results of stage P, C and stage 1 written 2026-11-28; stage 2 submitted 2026-11-28 at 05:26 UTC, no result yet; stage 3 not submitted}")
rep("\\item \\hd{Commit}{plan written at \\texttt{948898f}; code of the cells \\texttt{42589b0} (unchanged up to \\texttt{948898f}); G4 needs no code change}",
    "\\item \\hd{Commit}{plan written at \\texttt{948898f}; code of the cells \\texttt{42589b0} (unchanged up to \\texttt{948898f}); G4 needs no code change. The 9 pair records carry \\texttt{948898f}. The 15 cell records of stage C and stage 1 and the stage 2 submission carry \\texttt{c7c9688} (the G5 code changes; default path checked by K15, see G5); the tree was dirty only by untracked \\texttt{results/runs} directories}")
rep("\\item \\hd{Compute}{estimate only (Table G4.S4): at most 27 pipeline cells, at most 155 GPU-h and 117 CPU-h; the cost of a cell at $\\beta$ above 0.5 is not measured}",
    "\\item \\hd{Compute}{estimate (Table G4.S4): at most 27 pipeline cells, at most 155 GPU-h and 117 CPU-h. Measured so far (Table G4.3): pair job 6.3 to 8.6 s per pair on \\texttt{pleiades-1-3}; A at $\\beta$ 0.6 13{,}101.2 to 19{,}360.3 s and B at $\\beta$ 0.6 13{,}458.2 to 17{,}097.7 s, on \\texttt{pleiades-0-23} (RTX 6000 Ada); C 25{,}838.6 to 44{,}966.0 s at $\\beta$ 0.6, 5{,}434.4 to 6{,}205.9 s at 0.7 and 2{,}447.9 to 2{,}485.2 s at 0.8, on CPU}\n% source: REC of the cells in Table G4.3; REC of the 9 pair records, seconds")
rep("\\item \\hd{Tracker}{\\texttt{results/runs/index.jsonl}; run ids TODO: missing (no job submitted)}",
    "\\item \\hd{Tracker}{\\texttt{results/runs/index.jsonl}; logs \\texttt{g4\\_*\\_20261126T225715Z*} and \\texttt{submit\\_g4\\_s2.log} in \\texttt{/data/mmyatmau/Graph-De-Anonymization/logs}; run ids in the \\texttt{\\% source} comment under each table row}")
# 2 observations..next actions
i=src.index("\\f{Observations}"); j=src.index("\\f{Rerun}")
obs=r'''\f{Observations}
\tcap{G4.1}{Statistics of the 9 new gplus pairs.}
\begin{center}\footnotesize
\begin{tabular}{@{}lrrrr@{}}
\toprule
Pair & Overlap & Matchable nodes & Dropped nodes $G^a$ & Dropped nodes $G^u$ \\
\midrule
@@G41@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Overlap is \texttt{overlap\_ratio} of \texttt{pair\_stats}, to 4 decimals. Dropped nodes are \texttt{isolated\_dropped\_a} and \texttt{isolated\_dropped\_u} of \texttt{stats.json}. The target overlap is $(1-\beta)^2$: 0.16, 0.09 and 0.04.

\textbf{Reading:} The overlap is 0.1600 to 0.1601 at $\beta$ 0.6, 0.0900 to 0.0901 at 0.7 and 0.0400 at 0.8. Matchable nodes are 97{,}952 to 98{,}045 at $\beta$ 0.6, 94{,}686 to 94{,}731 at 0.7 and 89{,}409 to 89{,}593 at 0.8. Dropped nodes are 6{,}091 to 6{,}198 at $\beta$ 0.6, 8{,}546 to 8{,}630 at 0.7 and 12{,}467 to 12{,}608 at 0.8.

\tcap{G4.2}{gplus, $\chi$ of pipelines A, B and C by pair at $\beta$ 0.6 to 0.8. Each row is one pair, one cell per pipeline.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Pair & A $\chi$ ($\uparrow$) & B $\chi$ ($\uparrow$) & C $\chi$ ($\uparrow$) & B $-$ C & C anchors correct / found & B anchors correct / found \\
\midrule
@@G42@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Pair is the suffix of \texttt{gplus\_combined\_}. B $-$ C is the difference of $\chi$ on the same pair. A cell that the stop rule leaves out reads ``not run''; no cell is left out yet. TODO: missing marks a cell with no record: A and B at $\beta$ 0.7 are submitted (jobs 68358 and 68359, 2026-11-28) and have no result; A and B at $\beta$ 0.8 are not submitted. B anchors are the anchors after the Procrustes fit and the refinement (\texttt{metrics.anchors\_found}). A cell ignites if $\chi \ge 0.10$.

\textbf{Reading:} At $\beta$ 0.6 C ignites on 3 of 3 pairs ($\chi$ 0.3180 to 0.3258) and B ignites on 3 of 3 pairs (0.4250 to 0.4333). A ignites on 1 of 3 pairs (\texttt{b60\_s0} 0.4198); it gives 0.0001 on \texttt{b60\_s1} and 0.0051 on \texttt{b60\_s2}. B $-$ C is $+$0.0992 to $+$0.1153. C gives 0.0089 to 0.0093 at $\beta$ 0.7 and 0.0048 to 0.0054 at $\beta$ 0.8, so C ignites on 0 of 3 pairs at both $\beta$.

\tcap{G4.3}{gplus, anchors, mapped, $\gamma$, seconds and host of each cell.}
\begin{center}\footnotesize
\begin{tabular}{@{}llrrrrl@{}}
\toprule
Pair & Pipeline & anchors correct / found (precision) & mapped & $\gamma$ ($\uparrow$) & seconds ($\downarrow$) & host \\
\midrule
@@G43@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} For A and C the anchors are the ones the pipeline passes to propagation. For B the anchors are the ones after the fit and the refinement; the composite seed anchors of B are the C anchors of the same pair (1{,}138 / 2{,}927, 1{,}146 / 2{,}921 and 1{,}156 / 2{,}908 at $\beta$ 0.6, equal to the C cells). The A and B cells at $\beta$ 0.7 and 0.8 have no record yet.

\textbf{Reading:} C finds 1{,}138 to 1{,}156 correct anchors at $\beta$ 0.6 (precision 0.3888 to 0.3975), 756 to 766 at 0.7 (0.2695 to 0.2740) and 420 to 467 at 0.8 (0.1530 to 0.1705). C maps 43{,}570 to 44{,}640 nodes at $\beta$ 0.6 and 3{,}346 to 3{,}611 at 0.7 and 0.8. B finds 2{,}410 to 3{,}130 correct anchors at $\beta$ 0.6 (precision 0.8383 to 0.9103). A finds 2{,}821 / 3{,}237 on \texttt{b60\_s0}, and 6 / 1{,}256 and 374 / 1{,}320 on the two pairs where it does not ignite.

\tcap{G4.4}{gplus, $\chi$ of C, B and A at $\beta$ 0.5 (G3 records) and at $\beta$ 0.6 to 0.8 (G4 records), by pair seed. A column reads pipeline and $\beta$.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Pair seed & C 0.5 & C 0.6 & C 0.7 & C 0.8 & B 0.5 & B 0.6 & A 0.5 & A 0.6 \\
\midrule
@@G44@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} The $\beta$ 0.5 cells are the cells of Table G3.3 (pairs \texttt{gplus\_combined\_b50\_s}$k$). The mean is over the three pair seeds. A and B at $\beta$ 0.7 and 0.8 have no record yet (TODO: missing).

\textbf{Reading:} The mean $\chi$ of C is 0.5109 at $\beta$ 0.5, 0.3229 at 0.6, 0.0091 at 0.7 and 0.0051 at 0.8. The steps are 0.1880, 0.3139 and 0.0040. On each pair seed the C $\chi$ falls at each higher $\beta$. The mean $\chi$ of B is 0.5569 at $\beta$ 0.5 and 0.4294 at 0.6 (step 0.1276). The mean $\chi$ of A is 0.1791 at $\beta$ 0.5 and 0.1417 at 0.6; A ignites on 1 of 3 pairs at both $\beta$, but not on the same pair seed (\texttt{s1} at 0.5, \texttt{s0} at 0.6).
\paragraph{Notes}
\begin{itemize}[leftmargin=*,itemsep=0pt,topsep=1pt]
\item Stage P, stage C and stage 1 were submitted on 2026-11-26 at 22:57 UTC at commit \texttt{948898f} (clean tree).
% source: LOG submit_g4_20261126T225715Z.log
\item The job ids are: pair job 68075 (9 pairs); C 68076 (9 tasks, \texttt{afterok:68075}); A at $\beta$ 0.6 68077 (3 tasks, \texttt{afterok:68075}, \texttt{--constraint=RTX6000ADA}); B at $\beta$ 0.6 68078 (3 tasks, \texttt{afterany:68077}, \texttt{--constraint=RTX6000ADA}, \texttt{--device cuda}).
% source: LOG submit_g4_20261126T225715Z.log
\item Stage P, stage C and stage 1 are complete: 9 pair records, 9 C records, 3 A records and 3 B records, all with exit status ok. All 15 cell records are status exploratory.
% source: IDX and REC of the run ids in Tables G4.1 and G4.3; status\_exit, status
\item The 9 pair records (kind \texttt{perturbation}) have status confirmatory. The pair job script sets this status; it was not set by this entry. The 15 cell records are exploratory, as the entry plans. The pair records hold no outcome of A, B or C.
% source: REC of the 9 pair records, status; LOG g4\_gen\_20261126T225715Z.out (job 68075)
\item The branch \texttt{moe-dev} moved to \texttt{c7c9688} at about 23:26 UTC on 2026-11-26, before the cells started (23:27 UTC). The 15 cell records carry \texttt{c7c9688a9606}. The default path of that code is the same code as \texttt{948898f} for these cells (K15, G5 Notes).
% source: REC git.head of the 15 cell records; G5 Notes (K15 check, branch move)
\item Hosts. A and B at $\beta$ 0.6 ran on \texttt{pleiades-0-23} with CUDA (RTX 6000 Ada): \texttt{env.cuda.available} is true in all 6 records, so no record is invalid. C ran on CPU: \texttt{pleiades-1-3} (\texttt{b60\_s0}, \texttt{b60\_s1}), \texttt{pleiades-0-23} (\texttt{b60\_s2} and the three $\beta$ 0.7 cells) and \texttt{pleiades-1-10} (the three $\beta$ 0.8 cells). \texttt{env.cuda.available} is false in all 9 C records. The CUDA fault of \texttt{pleiades-1-10} (G3 Notes) does not apply to C: C is a CPU job and uses no GPU, so the $\beta$ 0.8 cells of C on that node are valid.
% source: REC env.host, env.cuda of the 15 cell records; G3 Notes (incident on pleiades-1-10)
\item Stop rule at $\beta$ 0.6. A ignites on 1 of 3 pairs and B on 3 of 3 pairs. Each pipeline ignites on 1 pair or more, so A and B both continue to $\beta$ 0.7. C is not under the stop rule (decision D-G4.1, default).
% source: Table G4.2 (A $\chi$ 0.4198, 0.0001, 0.0051; B $\chi$ 0.4333, 0.4250, 0.4298)
\item Stage 2 was submitted on 2026-11-28 at 05:26 UTC at commit \texttt{c7c9688}: A at $\beta$ 0.7 as job 68358 (3 tasks, \texttt{--constraint=RTX6000ADA}) and B at $\beta$ 0.7 as job 68359 (3 tasks, \texttt{afterany:68358}, \texttt{--constraint=RTX6000ADA}, \texttt{--device cuda}). Their results are TODO: missing. Stage 3 ($\beta$ 0.8) is not submitted; it waits for the stop rule on the $\beta$ 0.7 results.
% source: LOG submit_g4_s2.log (stamp 20261128T052648Z)
\item Prediction (1) holds. The overlap is within 0.0001 of $(1-\beta)^2$ on all 9 pairs (largest difference 0.00008, on \texttt{b70\_s1}), and 0.001 was the limit.
% source: REC pair\_stats.overlap\_ratio, overlap\_predicted of the 9 pair records (Table G4.1)
\item Prediction (2) holds. Matchable nodes at $\beta$ 0.6 are 98{,}045, 98{,}021 and 97{,}952, below 100{,}395. For each pair seed the count falls at each higher $\beta$: 98{,}045, 94{,}686, 89{,}409 (\texttt{s0}); 98{,}021, 94{,}731, 89{,}593 (\texttt{s1}); 97{,}952, 94{,}707, 89{,}525 (\texttt{s2}).
% source: Table G4.1
\item Prediction (3) holds. C finds 1{,}138, 1{,}146 and 1{,}156 correct anchors at $\beta$ 0.6, below 1{,}561. The precision is 0.3888, 0.3923 and 0.3975, below 0.5183.
% source: Table G4.3 rows b60 (C)
\item Prediction (4) holds. C ignites on all three $\beta$ 0.6 pairs with $\chi$ 0.3180, 0.3258 and 0.3250, inside 0.30 to 0.45.
% source: Table G4.2 rows b60
\item Prediction (5) holds. B ignites on all three $\beta$ 0.6 pairs with $\chi$ 0.4333, 0.4250 and 0.4298, inside 0.38 to 0.50. The final anchor precision is 0.9038, 0.9103 and 0.8383, at least 0.70.
% source: Tables G4.2 and G4.3 rows b60
\item Prediction (6) holds. B $-$ C is $+$0.1153, $+$0.0992 and $+$0.1048 on the three $\beta$ 0.6 pairs, at least $+$0.03. The value at $\beta$ 0.5 is $+$0.0447 to $+$0.0466 from the G3 records (Table G4.S1 shows $+$0.0448 to $+$0.0466, from rounded $\chi$).
% source: Table G4.2 rows b60; REC of the G3 B and C cells on b50\_s0 to b50\_s2 (Table G4.4); Table G4.S1 row 0.5
\item Prediction (7) holds. A ignites on 1 of the 3 pairs at $\beta$ 0.6 (\texttt{b60\_s0} 0.4198; \texttt{b60\_s1} 0.0001; \texttt{b60\_s2} 0.0051).
% source: Table G4.2 rows b60
\item Prediction (8) holds for C and is not decided for A and B. On each pair seed the C $\chi$ falls at each higher $\beta$: 0.3180, 0.0089, 0.0050 (\texttt{s0}); 0.3258, 0.0090, 0.0054 (\texttt{s1}); 0.3250, 0.0093, 0.0048 (\texttt{s2}). A and B have a cell at one $\beta$ only (0.6), so the comparison across $\beta$ is not possible until stage 2 has a result.
% source: Table G4.2 (C); Table G4.4
\item Decision rules. (a) B ignites at a $\beta$ where C does not: not decided; B has no cell at $\beta$ 0.7 yet, and at $\beta$ 0.6 B and C both ignite. (b) C ignites at $\beta$ 0.8: no, C gives 0.0050, 0.0054 and 0.0048 there, so composite anchors alone do not reach the end of the tested range on gplus. (c) A does not ignite where B ignites: at $\beta$ 0.6 this holds on \texttt{b60\_s1} and \texttt{b60\_s2} (A 0.0001 and 0.0051, B 0.4250 and 0.4298), so on those two pairs the adversarial step is not needed; on \texttt{b60\_s0} A ignites (0.4198) and B is $+$0.0135 above it.
% source: Table G4.2; Table G4.4
\item Outcomes without a prediction. C does not ignite at $\beta$ 0.7 ($\chi$ 0.0089, 0.0090, 0.0093) or at $\beta$ 0.8. C stops igniting between $\beta$ 0.6 and 0.7. A and B at $\beta$ 0.7 and 0.8: no result yet.
% source: Table G4.2
\end{itemize}
\f{Interpretation}
\begin{itemize}[leftmargin=*,itemsep=0pt,topsep=1pt]
\item \textbf{Main point:} On gplus, C ignites at $\beta$ 0.6 on all three pairs ($\chi$ 0.3180 to 0.3258) and does not ignite at $\beta$ 0.7 or 0.8 ($\chi$ 0.0089 to 0.0093 and 0.0048 to 0.0054). The fall is not gradual: the mean $\chi$ falls by 0.3139 from $\beta$ 0.6 to 0.7 (97\%), after steps of 0.1880 (0.5 to 0.6) and 0.0040 (0.7 to 0.8). Evidence: Table G4.4. Confidence: medium-low (exploratory records, three pairs per $\beta$, one record per cell).
\item \textbf{Main point:} Between $\beta$ 0.6 and 0.7 the correct anchors of C fall by about one third (mean 1{,}147 to 762) and the mapped nodes fall from 43{,}570 to 44{,}640 at $\\beta$ 0.6 to 3{,}550 to 3{,}611 at $\\beta$ 0.7. At $\beta$ 0.7 C has 756 to 766 correct anchors of 2{,}788 to 2{,}805 (precision 0.2695 to 0.2740) and does not ignite. Evidence: Table G4.3. Confidence: low (the anchor count and the ignition are two numbers per cell; no run varies one without the other).
\item \textbf{Main point:} B is above C by more at $\beta$ 0.6 ($+$0.0992 to $+$0.1153) than at $\beta$ 0.5 ($+$0.0447 to $+$0.0466). B raises 1{,}138 to 1{,}156 correct seed anchors to 2{,}410 to 3{,}130 correct anchors after the fit and the refinement, and the precision from 0.3888 to 0.3975 to 0.8383 to 0.9103. Evidence: Tables G4.2 and G4.3; G4.S1. Confidence: medium-low (three pairs; one GAE seed).
\item \textbf{Main point:} A ignites on 1 of 3 pairs at $\beta$ 0.6, as at $\beta$ 0.5, and it fails on two pairs where B and C ignite. On the two failed pairs A finds 6 / 1{,}256 and 374 / 1{,}320 correct anchors, against 2{,}821 / 3{,}237 on the pair where it ignites. Evidence: Tables G4.2 and G4.3. Confidence: low (one align seed per A cell, so some of the difference may be run-to-run variation of A; not measured).
\item \textbf{Hypothesis:} B also stops igniting at a higher $\beta$ than C, and the stop is between $\beta$ 0.6 and 0.8. This entry has no B cell above 0.6. Test: the B cells at $\beta$ 0.7 (job 68359) and, if B ignites, at 0.8.
\item \textbf{Hypothesis:} C stops igniting when its correct anchors fall below a count between 766 and 1{,}138 on gplus. Support: C ignites with 1{,}138 to 1{,}156 correct anchors at $\\beta$ 0.6 and 1{,}561 to 1{,}619 at 0.5, and it does not ignite with 756 to 766 at 0.7. The anchor count falls together with the precision (0.3888 to 0.3975 at 0.6, 0.2695 to 0.2740 at 0.7), so the two are not separated. Test: C at a $\\beta$ between 0.6 and 0.7 (not planned).
\end{itemize}
\f{Next actions}
\begin{enumerate}[leftmargin=*,itemsep=0pt,topsep=1pt]
\item When jobs 68358 and 68359 end: read \texttt{status\_exit} and \texttt{env.cuda.available} of each record, mark a record invalid if CUDA is false and run it again, and write the $\beta$ 0.7 cells of A and B in Tables G4.2 to G4.4.
\item Apply the stop rule to the $\beta$ 0.7 results. Submit stage 3 ($\beta$ 0.8) for each pipeline that ignites on 1 pair or more; run the embed-only cells first if A stops and B continues (Procedure steps 13 and 14).
\item Write the results of the checks of predictions (1) to (8) for A and B at $\beta$ 0.7 and 0.8 (prediction (8) is not decided for A and B).
\item Decide with the owner whether to add align seeds of A at $\beta$ 0.6 (D-G4.4 default: no). A ignites on 1 of 3 pairs with one align seed per cell.
\item Decide with the owner whether to correct the status of the 9 pair records (confirmatory, set by the pair job script; the cells are exploratory).
\end{enumerate}
'''
for k in ('G41','G42','G43','G44'): obs=obs.replace('@@%s@@'%k,S[k])
src=src[:i]+obs+src[j:]
# 3 Rerun
rep("\\item Planned, not run. Code: \\texttt{git checkout 948898f} (code of \\texttt{42589b0}). Use direct \\texttt{sbatch} calls as in G3, with \\texttt{--time=48:00:00 --mem=64G} for every cell.",
    "\\item Code: pairs at \\texttt{948898f} (code of \\texttt{42589b0}); cells of stage C, stage 1 and stage 2 at \\texttt{c7c9688}. The submit lines are direct \\texttt{sbatch} calls as in G3, with \\texttt{--time=48:00:00 --mem=64G} for every cell; the exact lines are in the logs named in the next line. Stage 3 is not run.")
rep("% source: LOG submit_g3_20261123T033205Z.sh\n","% source: LOG submit_g4_20261126T225715Z.log; LOG submit_g4_s2.log (stage 2: A job 68358, B job 68359, \\texttt{--betas 0.7}, same options as stage 1)\n")
open('/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/exp_G4.tex','w').write(src)
print(len(src))
