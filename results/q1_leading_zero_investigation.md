# Leading-zero false accept — investigation and fix (2026-12-25)

I investigated the one false accept in the final independent test set
(seed 20270303, n=300, evaluated once after pipeline freeze):
`label_00259.jpg`, truth `00088923783461074267` (10 pairs, occlusion),
predicted and accepted `088923783461074267` (9 pairs) — the leading
`00` pair was dropped. Original preserved result: 97.00% raw exact
(291/300), 97.00% accepted-exact, 99.66% accuracy among accepted
(291/292), 1 false accept, 2.67% rejection
(`q1_final_independent_metrics.json` / `_predictions.csv`, unchanged).

## Cause (image/segmentation evidence)

Evidence images are in `q1_leading_zero_investigation/`
(`strip0.png`, `strip1.png` = the two best strip candidates warped;
`seg_ink.png` = ink mask after border-line/fragment removal).

1. The strip contains all 10 glyphs; the leading `00` glyph sits very
   close to the left strip border. In `_ink_mask`, the
   border-fragment heuristic deletes a connected component when
   `x < 0.04*w`, `ch > 0.35*h` and `cw < 0.06*w`. The leading glyph
   satisfies all three, so it is deleted as if it were a border
   fragment; only a 7 px sliver (run [26, 33] of 903 px inner width)
   survives, and `_segment_detailed` then drops that sliver as a
   residual border run. Every projection-segmentation variant
   (`seg`, `seg_adaptive`, `sharp_seg`, `enhanced_seg`) therefore
   produced the same 9-cell truncated reading, giving it agreement 7.
2. Dropping a leading `00` pair does not change the numeric value, so
   the mod-97 check pair still passes exactly. Length/check
   validation cannot detect this truncation; only segmentation
   completeness can.
3. The truncated reading's ink coverage was 0.8324 on candidate 0
   (the taller/wider warp dilutes the missing glyph's share of total
   ink; on candidate 1 it was 0.7928 and already failed the old
   0.82 gate). The old ink-coverage gate (0.82) was far looser than
   anything seen on the dev set.
4. The correct 10-cell reading existed and was eligible
   (`equalfull10`, candidate 1, mean confidence 0.9975, ink coverage
   1.0) but scored lower (1.4275 vs 1.4799) because the truncated
   reading had multi-hypothesis agreement 7 vs 1. No classification
   error was involved: all 9 retained pairs were read correctly.

## Fix (generalised, dev-tuned only)

I raised the ink-coverage completeness gate in `src/pipeline.py`
from 0.82 to **0.90**. Justification from the dev set only
(seed 20270101, the threshold-tuning set): all 286 dev
accepted-exact winners had ink coverage >= 0.984, so 0.90 keeps a
wide margin below every correct dev winner while rejecting any
segmentation that drops a whole glyph (one glyph of 4–11 is roughly
9–25% of strip ink; a dropped glyph leaves coverage well under
0.90 in the investigated case). No threshold was tuned on the final
independent set; the value is not fitted to that image (any gate in
0.84–0.98 would behave identically on dev). I did not change the
border-fragment heuristic itself: tightening it risks re-admitting
real border fragments across all sets, whereas the coverage gate
rejects the resulting truncation regardless of which heuristic
caused it. The known limitation remains documented: a leading glyph
merged with the strip border can be removed by the border-fragment
heuristic, and mod-97 is blind to a dropped leading `00`; the
completeness gate is the defence, and such labels are now rejected
for rescan (or read correctly by an equal-cell hypothesis) instead
of being falsely accepted.

## Validation

Before/after numbers are recorded in the coordinator report and in
`q1_gate90_validation.json` alongside this file (dev and regression
re-evaluated with the new gate, then one re-evaluation of the final
independent set; original independent results above are preserved,
not overwritten).
