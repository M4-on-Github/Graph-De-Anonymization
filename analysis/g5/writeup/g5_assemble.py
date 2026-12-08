import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from g5_tables import OUT
src=open('exp_G5.orig.tex').read()
def rep(old,new,cnt=1):
    global src
    assert src.count(old)==cnt,(old[:70],src.count(old))
    src=src.replace(old,new)
rep("% Entry G5 of the logbook: component ablations of pipeline C (composite anchors and propagation) and pipeline B (composite anchors, Procrustes fit, Adv-GD refinement and propagation), on HepTh and gplus. Code changes K1 to K15 made and checked, stages 1 and 2 submitted 2026-11-26; design approved by the owner 2026-11-26, predictions and submission approved 2026-11-26.",
    "% Entry G5 of the logbook: component ablations of pipeline C (composite anchors and propagation) and pipeline B (composite anchors, Procrustes fit, Adv-GD refinement and propagation), on HepTh and gplus. Code changes K1 to K15 made and checked, stages 1 and 2 submitted 2026-11-26, stage 3 submitted 2026-11-27; all three stages complete (732 records, results written 2026-11-28); design approved by the owner 2026-11-26, predictions and submission approved 2026-11-26.")
rep("\\entry{G5}{Component ablations of pipelines C and B on HepTh and gplus}{2026-11-26}{open}{design}",
    "\\entry{G5}{Component ablations of pipelines C and B on HepTh and gplus}{2026-11-26, approved 2026-11-26}{2026-11-28}{exploratory}")
rep("\\item \\hd{Date}{plan 2026-11-26; code and check 2026-11-26; stages 1 and 2 submitted 2026-11-26; design approved by the owner 2026-11-26; predictions and submission approved 2026-11-26}",
    "\\item \\hd{Date}{plan 2026-11-26; code and check 2026-11-26; stages 1 and 2 submitted 2026-11-26 at 23:27 UTC; stage 3 list written and submitted 2026-11-27 at 04:04 UTC; results of all stages written 2026-11-28; design approved by the owner 2026-11-26; predictions and submission approved 2026-11-26}")
rep("\\item \\hd{Compute}{estimate only (Table G5.S6): stage 1 at most about 25 CPU-h and 21 GPU-h; stage 2 12 to 33 CPU-h and 10 to 20 GPU-h; stage 3 37 to 90 GPU-h and 0 to 117 CPU-h}",
    "\\item \\hd{Compute}{estimate (Table G5.S6): stage 1 at most about 25 CPU-h and 21 GPU-h; stage 2 12 to 33 CPU-h and 10 to 20 GPU-h; stage 3 37 to 90 GPU-h and 0 to 117 CPU-h. Sum of the \\texttt{seconds} fields of the records: stage 1 C 5.1 h and B 0.2 h; stage 2 C 5.9 h and B 2.0 h; stage 3 C 41.9 h (CPU) and B 45.8 h (GPU). A record of stage 1 or 2 does not include the time to load the pair, so these sums are lower bounds of the task time. Stage 3 cells took 2{,}826.7 to 27{,}351.3 s (C) and 15{,}965.6 to 20{,}379.6 s (B)}\n% source: REC seconds of the 732 records (g5\\_counts.py, g5\\_tables.py); arithmetic")
rep("\\item \\hd{Tracker}{\\texttt{results/runs/index.jsonl}; new kinds \\texttt{ours\\_composite\\_centrality\\_ablation} and \\texttt{adv\\_gd\\_w\\_control\\_ablation}; run ids TODO: missing}",
    "\\item \\hd{Tracker}{\\texttt{results/runs/index.jsonl}; new kinds \\texttt{ours\\_composite\\_centrality\\_ablation} and \\texttt{adv\\_gd\\_w\\_control\\_ablation}; logs \\texttt{submit\\_g5\\_20261126T232739Z.log} and \\texttt{submit\\_g5\\_s3.log} in \\texttt{/data/mmyatmau/Graph-De-Anonymization/logs}; run ids in the \\texttt{\\% source} comment under each table row}")
i=src.index("\\f{Observations}"); j=src.index("\\paragraph{Notes}")
obs=r'''\f{Observations}
All 732 records are status exploratory. Group means are means over the three pair seeds of a group. A cell ignites if $\chi \ge 0.10$.
\tcap{G5.1}{Stage 1, rows of C: mean correct anchors / found and mean precision over the pairs of each group.}
\begin{center}\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lp{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}@{}}
\toprule
Row & HepTh $\beta$ 0.1 & HepTh $\beta$ 0.3 & HepTh $\beta$ 0.5 & gplus $\beta$ 0.1 & gplus $\beta$ 0.5 \\
\midrule
@@G51@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Each group has 3 pairs (pair seeds 0, 1, 2). Each cell is mean correct / mean found, then the mean of the three pair precisions to 3 decimals. The mean of the precisions is not the ratio of the two means. The full table per pair, with $\beta$ 0.2 and 0.4 on HepTh, is Table G5.4 (correct anchors).

\textbf{Reading:} Rows C2, C4, C5, C6, C10 and C12 have fewer correct anchors than C0 in every group; C5 has the fewest correct anchors of C1 to C6 in 4 of the 5 groups (754.0 against 1{,}596.3 for C0 on gplus $\beta$ 0.5); in HepTh $\beta$ 0.1 C6 is lower (270.0 against 295.3 for C5 and 487.3 for C0). C7 keeps 30.0 correct anchors on HepTh $\beta$ 0.1 and 13.3 on gplus $\beta$ 0.5. C1 and C3 keep at least 96.6\% of the correct anchors of C0 in every group. C9, C11 and C13 have more correct anchors than C0 in every group. The precision of C11 and C13 is lower than that of C0 in every group (C13 on gplus $\beta$ 0.5: 0.438 against 0.525), and that of C9 in 4 of 5 groups (HepTh $\beta$ 0.5: 0.148 against 0.147). C12 has a higher precision than C0 in every group (gplus $\beta$ 0.5: 0.596).

\tcap{G5.2}{Stage 1, rows of B: mean correct / found of the seeds and of the final anchors over the pairs of each group.}
\begin{center}\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lp{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}@{}}
\toprule
Row & HepTh $\beta$ 0.1 & HepTh $\beta$ 0.3 & HepTh $\beta$ 0.5 & gplus $\beta$ 0.1 & gplus $\beta$ 0.5 \\
\midrule
@@G52@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} B1 and B2 come from \texttt{refine\_scored} (round 0 and round 1) of the B0 records; their seeds are the seeds of B0. For rows B3 to B6 the seeds are the kept seeds of the row and the final anchors are the anchors after the refinement. B1 and B2 agree with the stage 2 and stage 3 records of the same rows (Notes). The per pair table is Table G5.5.

\textbf{Reading:} The B0 final anchors are 2{,}608.0 / 2{,}989.0 on gplus $\beta$ 0.5, against 2{,}680.7 / 3{,}094.0 for B1 (round 0). On HepTh $\beta$ 0.5 the B1 final anchors are 360.0 / 484.7, against 638.0 / 702.0 for B0. B2 is 615.0 / 690.0 there. B4 and B5 are within 2.0\% of the B0 final correct anchors in every group. B6 is within 1.3\% in every group except HepTh $\beta$ 0.5 (589.0 against 638.0). HepTh $\beta$ 0.4 is in Tables G5.5 and G5.7. B3 keeps the seeds at 10\% (for example 9.0 correct of 54.7 on HepTh $\beta$ 0.5); its final anchors on HepTh $\beta$ 0.5 are 263.3 / 438.7, 41.3\% of B0.

\tcap{G5.3}{Stage 2 on HepTh and stage 3 on gplus: $\chi$ of each row, range over pair seeds 0, 1 and 2, and the number of pairs that ignite (in brackets).}
\begin{center}\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lp{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}p{2.7cm}@{}}
\toprule
Row & HepTh $\beta$ 0.1 & HepTh $\beta$ 0.2 & HepTh $\beta$ 0.3 & HepTh $\beta$ 0.4 & HepTh $\beta$ 0.5 \\
\midrule
@@G53A@@
\midrule
Row & gplus $\beta$ 0.5, $\chi$ & default $\chi$ (existing record) & row $-$ default, pairs \texttt{s0}, \texttt{s1}, \texttt{s2} & $\gamma$ & default $\gamma$ \\
\midrule
@@G53B@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Rows C1 to C13 and B1 to B8 are the stage 2 records on the 15 HepTh pairs. Rows C0 and B0 are not stage 2 cells: they are the existing records of kind \texttt{ours\_composite\_centrality} and \texttt{adv\_gd\_w\_control} on the same pairs (the B0 record is the earlier record that equals the B0 anchors; on \texttt{cit-HepTh\_b10\_s0} and \texttt{cit-HepTh\_b30\_s0} it is the earliest of three, see Notes). The lower block is stage 3 on \texttt{gplus\_combined\_b50\_s\{0,1,2\}}. The default of a C row is the existing C record of the pair; the default of a B row is the existing B record of the pair (the records of Table G3.3). $\gamma$ ranges are over the same three pairs. The numbers in brackets count pairs with $\chi \ge 0.10$ out of 3.

\textbf{Reading:} HepTh. C has the same ignition as C0 (3 of 3 at $\beta$ 0.1 to 0.3, 0 of 3 at 0.4 and 0.5) for all rows except three. C5 does not ignite on one $\beta$ 0.3 pair ($\chi$ 0.0060 on \texttt{b30\_s2}; C0 0.5967). C7 ignites at $\beta$ 0.1 (0.8107 to 0.8403) and on none of the $\beta$ 0.2 and 0.3 pairs (0.0011 to 0.0035 and 0.0007 to 0.0019; C0 0.7864 to 0.8046 and 0.5895 to 0.5980). C10 ignites on one $\beta$ 0.4 pair (\texttt{b40\_s0} 0.3361; C0 0.0128). B1, B2, B4, B5, B6 and B7 ignite on 3 of 3 pairs at every $\beta$. B3 ignites on 1 of 3 pairs at $\beta$ 0.5 (0.0065 and 0.0041 on \texttt{b50\_s0} and \texttt{b50\_s2}). B8 ignites on 3 of 3 pairs at $\beta$ 0.1 to 0.3 and on none at 0.4 and 0.5 (0.0075 to 0.0128 and 0.0036 to 0.0044, the C0 ranges). Stage 3 on gplus $\beta$ 0.5: C7 does not ignite (0.0001 to 0.0002). C13 and C5 ignite on 3 of 3 pairs, below the default C by 0.0597 to 0.0628 and by 0.0328 to 0.0380. B1 and B7 are within 0.0023 of the default B on all three pairs. B8 is 0.0432 to 0.0492 below the default B, and 0.0026 below to 0.0035 above the default C.

\tcap{G5.4}{Stage 1, rows of C: correct anchors by pair.}
\begin{center}\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lrrrrrrrrrrrrrr@{}}
\toprule
Pair & C0 & C1 & C2 & C3 & C4 & C5 & C6 & C7 & C8 & C9 & C10 & C11 & C12 & C13 \\
\midrule
@@G54@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Pair: H is \texttt{cit-HepTh\_}, G is \texttt{gplus\_combined\_}, then 100$\beta$ and the pair seed. Each cell is \texttt{metrics.anchors\_correct} of the stage 1 record of that row and pair.

\textbf{Reading:} C1 and C3 give the same number on 20 of the 21 pairs; they differ on \texttt{G b10 s2} (4{,}149 and 4{,}150). C7 has at most 18.4\% of the correct anchors of C0 on every pair. C13 has 1.301 to 1.882 times those of C0, C9 1.015 to 1.232 times and C11 1.038 to 1.171 times. C2, C4, C5, C6, C10 and C12 are below C0 on every pair.

\tcap{G5.5}{Stage 1, rows of B: correct anchors of the final round by pair.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Pair & seeds (C0) & B0 & B1 & B2 & B3 & B4 & B5 & B6 \\
\midrule
@@G55@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Seeds are the correct anchors of C0, the seeds of B0, B1 and B2. B0, B3 to B6 are \texttt{metrics.anchors\_correct} of the stage 1 records. B1 is the correct anchors of round 0 and B2 of round 1 of \texttt{refine\_scored} of the B0 record. The seeds of B3 to B6 are in Table G5.2 (means) and in the records.

\textbf{Reading:} B1 is below B0 on all 12 HepTh pairs at $\beta$ 0.2 to 0.5 (for example 271 against 628 on \texttt{H b50 s0}). On the three $\beta$ 0.1 pairs B1 has 838 (B0 838), 862 (B0 867) and 859 (B0 852). On gplus $\beta$ 0.5 B1 has more correct anchors than B0 on \texttt{G b50 s0} and \texttt{G b50 s1} (2{,}766 against 2{,}613; 2{,}831 against 2{,}763) and about the same on \texttt{G b50 s2} (2{,}445 against 2{,}448). B3 has 82, 425 and 79 correct anchors on \texttt{H b50 s0}, \texttt{H b40 s1} and \texttt{H b50 s2}, against 628, 683 and 645 for B0. B6 has 157 on \texttt{H b40 s0}, against 727 for B0.

\tcap{G5.6}{Stage 1: candidate recall (\texttt{candidate\_recall\_all}), mean over the pairs of each group.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llllll@{}}
\toprule
Row & HepTh $\beta$ 0.1 & HepTh $\beta$ 0.3 & HepTh $\beta$ 0.5 & gplus $\beta$ 0.1 & gplus $\beta$ 0.5 \\
\midrule
@@G56@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Candidate recall is the share of the top $M$ nodes of $G^a$ whose true partner is in their top 10 candidates (the truth is used only to score). The field \texttt{candidate\_recall} is not used (Notes).

\textbf{Reading:} C11, C12 and C13 have the same recall as C0 in every group (they change the anchors, not the candidates). C7 has 0.124 on HepTh $\beta$ 0.1 and 0.032 on gplus $\beta$ 0.5, against 0.541 and 0.322 for C0. B0 has 0.873 on HepTh $\beta$ 0.1 and 0.419 on gplus $\beta$ 0.5. B3 has 0.316 on HepTh $\beta$ 0.5, against 0.713 for B0.

\tcap{G5.7}{Stage 1 and stage 2 on HepTh $\beta$ 0.4 and 0.5: rows B0, B3 and B6 by pair.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrr@{}}
\toprule
Pair & Row & seeds correct / found & final anchors correct / found & $\chi$ ($\uparrow$) \\
\midrule
@@G57@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Pair: H is \texttt{cit-HepTh\_}, then 100$\beta$ and the pair seed. The seeds and the final anchors are from the stage 1 record. The $\chi$ of B3 and B6 is from the stage 2 record. The $\chi$ of B0 is from the existing B record that equals the B0 anchors.

\textbf{Reading:} B3 gives $\chi$ 0.0065 and 0.0041 on \texttt{b50\_s0} and \texttt{b50\_s2} (final anchors 82 / 317 and 79 / 305), and 0.2833 on \texttt{b50\_s1} (629 / 694). On \texttt{b40\_s1} B3 gives 0.4717 (425 / 519) and on \texttt{b40\_s0} 0.4968 (631 / 685). B3 had 9 correct seeds of 54 or 55 on all three $\beta$ 0.5 pairs, so the seed count does not separate the pair that holds from the two that collapse. B6 gives 0.3798 on \texttt{b40\_s0} (157 / 346) and 0.2715 on \texttt{b50\_s2} (529 / 611).

\tcap{G5.8}{Stage 3 on gplus $\beta$ 0.5, each cell: anchors passed to propagation, candidate recall, mapped, $\chi$, $\gamma$ and seconds.}
\begin{center}\scriptsize\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Pair & Row & anchors correct / found (precision) & candidate recall & mapped & $\chi$ ($\uparrow$) & $\gamma$ ($\uparrow$) & seconds ($\downarrow$) \\
\midrule
@@G58@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} Pair: G is \texttt{gplus\_combined\_}, then 100$\beta$ and the pair seed. Anchors are the anchors that propagation starts from. For B8 they are \texttt{propagated\_anchors\_*} (the seeds), not \texttt{anchors\_*} (see Table G5.9). For B1 and B7 they are \texttt{anchors\_*}. The default C row C0 has recall 0.3225, 0.3228 and 0.3218 and the default B row B0 has 0.4078, 0.4373 and 0.4107 on \texttt{s0}, \texttt{s1}, \texttt{s2} (stage 1 records). All 18 records have exit status ok; the 9 B records have \texttt{env.cuda.available} true.

\textbf{Reading:} C13 passes 2{,}535 to 2{,}628 correct anchors (precision 0.4315 to 0.4436) and gives $\chi$ 0.4497 to 0.4509. C5 passes 736 to 784 correct anchors (precision 0.2664 to 0.2822) and gives 0.4717 to 0.4778. C7 passes 12 to 15 correct anchors and gives 0.0001 to 0.0002. B7 has the recall of C0 (0.3225, 0.3228, 0.3218) and the anchors of B0, and gives 0.5566 to 0.5596. B8 has the recall of B0 (0.4078, 0.4373, 0.4107) and the anchors of C0, and gives 0.5071 to 0.5141.

\tcap{G5.9}{Rows B7 and B8 on gplus $\beta$ 0.5: what the anchor fields of the record and of the tracker measure.}
\begin{center}\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrr@{}}
\toprule
Pair & Row & tracker \texttt{anchor\_precision} & \texttt{anchors\_*} (refined) correct / found & \texttt{propagated\_anchors\_*} correct / found & \texttt{seed\_anchors\_*} correct / found \\
\midrule
@@G59@@
\bottomrule
\end{tabular}
\end{center}
\textbf{Fields:} The tracker field \texttt{anchor\_precision} of \texttt{index.jsonl} is \texttt{metrics.anchor\_precision} of the record. In \texttt{w\_control.py} (function \texttt{\_execute}) \texttt{metrics.anchors\_found}, \texttt{anchors\_correct} and \texttt{anchor\_precision} are scored on the refined anchors \texttt{res["anchors"]}, before row B8 replaces them by the seeds. The anchors that propagation uses are scored separately in \texttt{propagated\_anchors\_found} and \texttt{propagated\_anchors\_correct}.
% source: src/adv\_gd/w\_control.py lines 609 (score of res["anchors"]), 611--614 (anchors\_used; B8 replaces them by the seeds), 650--651 (anchors\_* and anchor\_precision from score), 668 and 674--677 (propagated\_anchors\_* from anchors\_used); REC metrics of the six B7 and B8 records

\textbf{Reading:} The tracker \texttt{anchor\_precision} of B8 equals that of B7 on each pair (0.8667, 0.8819, 0.8684) and equals the B0 final precision. This is a reporting quirk: for B8 the field describes the refined anchors, which B8 does not use. The anchors that B8 passes to propagation are the seeds: 1{,}619 / 3{,}049 (0.5310), 1{,}609 / 3{,}056 (0.5265) and 1{,}561 / 3{,}012 (0.5183), the C0 anchors. For B7 the field is correct: B7 uses the refined anchors of B0.
'''
for k,key in (('G51','G5.1'),('G52','G5.2'),('G53A','G5.3a'),('G53B','G5.3b'),('G54','G5.4'),('G55','G5.5'),('G56','G5.6'),('G57','G5.7'),('G58','G5.8'),('G59','G5.9')):
    obs=obs.replace('@@%s@@'%k,OUT[key])
src=src[:i]+obs+src[j:]
old_tail_start=src.index("\\end{itemize}\n\\f{Interpretation} TODO: missing (written after the results).")
old_tail_end=src.index("\\f{Rerun}")
notes_add=open('g5_part2.tex.txt').read()
src=src[:old_tail_start]+notes_add+src[old_tail_end:]
def rep2(a,b):
    global src
    assert src.count(a)==1,a[:60]
    src=src.replace(a,b)
rep2("\\item Planned, not run. The code is TODO: missing (the commit of K1 to K15).","\\item Code: \\texttt{git checkout c7c9688} (K1 to K15). All three stages ran at this commit.")
rep2("\\item Stage 1 and stage 2: \\texttt{scripts/g5\\_ablation\\_driver.py} (K14) through the job scripts \\texttt{31\\_baselines\\_job.sh} (C rows, CPU) and \\texttt{33\\_adv\\_gd\\_w\\_control\\_job.sh} (B rows, GPU), one array task per pair. The exact command is TODO: missing until K14 exists.",
 "\\item Stage 1 and stage 2: \\texttt{scripts/g5\\_ablation\\_driver.py} (K14) through \\texttt{scripts/moes-cluster-scripts/35\\_g5\\_ablation\\_job.sh}, one array task per pair: \\texttt{35\\_g5\\_ablation\\_job.sh --side C --stage 1 --dataset hepth --betas 0.1 0.2 0.3 0.4 0.5 --pair-seeds 0 1 2 --pair-root runs/sweep\\_nominal --status exploratory} (CPU; gplus: \\texttt{--dataset gplus --betas 0.1 0.5 --pair-root runs/pilot\\_gplus}); B with \\texttt{--side B ... --device cuda} and \\texttt{--constraint=RTX6000ADA}, and \\texttt{--allow-incomplete-records} on gplus; stage 2 is the same with \\texttt{--stage 2} (HepTh only).\n% source: LOG submit_g5_20261126T232739Z.log (six sbatch lines)")
rep2("\\item Stage 3: \\texttt{31\\_baselines\\_job.sh --method composite\\_centrality --betas 0.5 --pair-seeds 0 1 2 --beta-mode nominal --out runs/pilot\\_gplus --dataset gplus --status exploratory} with the flags of each chosen C row; \\texttt{33\\_adv\\_gd\\_w\\_control\\_job.sh --arms B --betas 0.5 --pair-seeds 0 1 2 --pair-root runs/pilot\\_gplus --dataset gplus --status exploratory --allow-incomplete-records --device cuda} with the flags of each chosen B row; \\texttt{--time=48:00:00 --mem=64G}, \\texttt{--constraint=RTX6000ADA} for B.",
 "\\item Stage 3: \\texttt{35\\_g5\\_ablation\\_job.sh --side C --stage 3 --rows C7 C13 C5 --dataset gplus --betas 0.5 --pair-seeds 0 1 2 --pair-root runs/pilot\\_gplus --status exploratory} (array 0 to 2, 2 CPUs, \\texttt{--mem=64G --time=48:00:00}) and \\texttt{35\\_g5\\_ablation\\_job.sh --side B --stage 3 --rows B1 B7 B8 --dataset gplus --betas 0.5 --pair-seeds 0 1 2 --pair-root runs/pilot\\_gplus --status exploratory --device cuda --allow-incomplete-records} (array 0 to 2, \\texttt{--gres=gpu:1 --constraint=RTX6000ADA --mem=64G --time=48:00:00}).\n% source: LOG submit_g5_s3.log")
open('/home/mmyatmau/Graph-De-Anonymization/overleaf_writeups/exp_G5.tex','w').write(src)
print('ok',len(src))
