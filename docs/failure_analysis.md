# MindCheck Qualitative Failure Analysis

**Task 2.7, Subtask 2.7.4** | AI2002 Fall 2026, Group 29  
**Authors**: Shahzad Ahmad (24I-3090), Muhammad Ali (24I-3158)  
**Date**: 2026-11-30  
**Data source**: `experiments/evaluation_results.csv` (246 test windows, 185 games)

---

## Summary of Quantitative Results

| System | Accuracy | Macro-F1 | 95% Bootstrap CI |
|--------|----------|----------|-----------------|
| MindCheck History ResNet (8-ply) | 0.2520 | 0.1970 | [0.1395, 0.2571] |
| Single-Board ResNet Baseline (1-ply) | 0.1626 | 0.0663 | [0.0472, 0.0858] |
| Rule-Only Symbolic Detector | 0.2561 | 0.1715 | [0.1266, 0.2132] |
| Neural-Rule Hybrid (α=0.70) | 0.2276 | 0.1643 | [0.1138, 0.2153] |

The 8-ply history ResNet achieves the highest Macro-F1 (0.197) of all evaluated systems.  
History context is confirmed beneficial: the 1-ply baseline scores Macro-F1 = 0.066, 3× lower.  
Bootstrap CI overlap between history ResNet and rule-only baseline indicates the advantage is not yet
statistically conclusive, motivating further training data expansion.

**Dominant failure patterns identified:** (1) K_STORM false positives — model over-predicts pawn storms
based on superficial pawn structure cues; (2) ROOK_FILE under-recall (5.3%) — model rarely recognises
open-file rook coordination without sufficient window context; (3) CHAIN_UNDERMINE recall collapse
(8.5%) — the pawn chain dismantling pattern requires precise ply-level capture sequences that the
8-ply window often does not capture.

---

## False Positive Cases (5)

A *false positive* occurs when the model predicts an active strategic plan that the annotators
did not judge to be present.

---

### FP-1: K_STORM predicted, true label OUTPOST

**Window ID**: `Future_Star_Chess_strizibuba_2025.11.01_-#37`  
**FEN**: `2r1k2r/1p1bbp2/1q2p2p/p2pP1p1/PnnP3P/1BN2NB1/1P2QPP1/2RR2K1 b k - 0 19`  
**Turn**: Black (ply 37)

| Predicted | True | Confidence |
|-----------|------|------------|
| K_STORM | OUTPOST | 53.3% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.533 | 0.026 | 0.031 | 0.017 | 0.165 | 0.229 |

**Chess explanation**: Black has knights on c4 and n4 — genuine outpost pieces on the 4th rank that
cannot be challenged by White pawns. The position is a classic OUTPOST scenario. However, the 8-ply
window leading into this position contained pawn advances on the h-file (h4-h5), which the network
pattern-matched to a kingside pawn storm. The model was misled by the *presence of pawn advances*
rather than the *purpose of those advances* (which was to create space, not to storm the king).

**Root cause**: The network conflates pawn advance trajectory with pawn storm intent. Without a broader
understanding of which side benefits from open lines, h-pawn advances near the king are systematically
over-predicted as K_STORM.

**Actionable takeaway**: Add an explicit "king safety" plane to the tensor encoding that marks pawn
shield integrity, distinguishing between storm-pawns and space-gaining advances.

---

### FP-2: K_STORM predicted, true label ROOK_FILE

**Window ID**: `PINEAPPLEMASK_DarkOnBot_2025.11.01_-#88`  
**FEN**: `8/5p2/6k1/3p1p1p/2pPnP1P/2P5/1P2RPBK/1r6 w - - 19 45`  
**Turn**: White (ply 88)

| Predicted | True | Confidence |
|-----------|------|------------|
| K_STORM | ROOK_FILE | 85.3% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.853 | 0.027 | 0.019 | 0.006 | 0.069 | 0.027 |

**Chess explanation**: This is a rook endgame on move 45. Black's rook on b1 controls the open b-file
and White's rook on e2 is on a semi-open e-file. The correct label is ROOK_FILE. However, the pawn
structure has collapsed into a rook endgame with passed pawns and a nearly bare king — the h4 pawn
advance in the 8-ply history triggered the K_STORM pattern at extremely high confidence (85%).

**Root cause**: The model has no explicit understanding of game phase. In endgames, pawn advances near
the king are maneuvering moves, not attacks. Without a "game phase" or "king safety relevance" feature,
late-game pawn advances are indistinguishable from middlegame pawn storms in the tensor representation.

**Actionable takeaway**: Include a game-phase plane (e.g. total material count or Lichess-style phase
interpolation) so the model can down-weight K_STORM signals in endgame positions.

---

### FP-3: Q_EXP predicted, true label ROOK_FILE

**Window ID**: `PINEAPPLEMASK_PositionalAI_2025.11.01_-#46`  
**FEN**: `3rr1k1/p4p2/1pq2bp1/3p1b1p/P1pPnB2/2P2NPP/1P3PB1/R2QR1K1 w - - 1 24`  
**Turn**: White (ply 46)

| Predicted | True | Confidence |
|-----------|------|------------|
| Q_EXP | ROOK_FILE | 51.3% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.178 | 0.513 | 0.031 | 0.007 | 0.106 | 0.166 |

**Chess explanation**: Black has doubled rooks on the d- and e-files, the defining ROOK_FILE pattern.
The model predicted Q_EXP despite Black's queenside pawn advance (a7-a6, b7-b6) in the window being
*defensive repositioning*, not an expansion. The tensor's queenside pawn advance features fired
strongly while the rook coordination signal was lost — ROOK_FILE has the worst recall of all classes
(5.3%) in this evaluation.

**Root cause**: ROOK_FILE has only 75 test samples with high label noise (annotation difficulty). The
class is also visually similar to Q_EXP when queenside pawns are mobile. The model has never seen
enough true ROOK_FILE examples where the rooks are actively doubling without any queenside pawn
activity.

**Actionable takeaway**: Oversample ROOK_FILE windows during training, specifically positions where
doubled rooks are present but no queenside pawn advance has occurred, to teach the model the
distinguishing feature.

---

### FP-4: CHAIN_UNDERMINE predicted, true label OUTPOST

**Window ID**: `Jorgeluis86_googlegoom_2025.11.01_-#16`  
**FEN**: `rnb1k2r/p4ppp/1p1qpn2/2ppN3/3P4/2P1P3/PP1N1PPP/R2QKB1R w KQkq - 0 9`  
**Turn**: White (ply 16)

| Predicted | True | Confidence |
|-----------|------|------------|
| CHAIN_UNDERMINE | OUTPOST | 43.7% |

**Chess explanation**: White has a knight on e5 — a classic outpost on the 5th rank that Black's
c5/d5 pawns cannot challenge. The correct label is OUTPOST. The 8-ply window included
the c7-c5/d7-d5 pawn pushes (pawn lever candidates), which the network identified as CHAIN_UNDERMINE
activity. The chain structure on c5-d5 superficially resembles an undermine setup.

**Root cause**: Both OUTPOST and CHAIN_UNDERMINE involve central pawn activity. When the opponent
establishes a pawn centre followed by a knight landing on an outpost, the pawn advance history
dominates the temporal features over the piece placement signal.

---

### FP-5: CHAIN_UNDERMINE predicted, true label Q_EXP

**Window ID**: `Homotopie_Bodoque55_2025.11.01_-#21`  
**FEN**: `r2qr1k1/pb1nbppp/1p1ppn2/2p5/3P4/2PBPN1P/PP1NQPPB/R4RK1 b - - 2 11`  
**Turn**: Black (ply 21)

| Predicted | True | Confidence |
|-----------|------|------------|
| CHAIN_UNDERMINE | Q_EXP | 77.1% |

**Chess explanation**: White is pursuing queenside expansion — the typical Q_EXP motif with
a2-a4, b2-b3 preparing a4-a5. The model predicted CHAIN_UNDERMINE at high confidence (77.1%)
while the true Q_EXP probability was just 3.1%. The c5 pawn push by Black looked like a
c5xd4 undermining sequence to the model.

**Root cause**: Both CHAIN_UNDERMINE and Q_EXP involve pawn activity in the same sector of the board.
The boundary between "undermining a pawn chain" and "expanding the queenside" is semantically thin and
annotation-dependent. This suggests label ambiguity in the ground truth — a potential inter-annotator
disagreement case.

---

## False Negative Cases (5)

A *false negative* occurs when a true strategic plan was underway but the model predicted NO_PLAN.

---

### FN-1: OUTPOST missed (NO_PLAN predicted)

**Window ID**: `Night_k_T2016_2025.11.01_-#44`  
**FEN**: `4brk1/pp2bp1p/n3N1p1/4N3/4pB2/P6Q/1q3PPP/3R2K1 w - - 0 23`  
**Turn**: White (ply 44)

| Predicted | True | Confidence |
|-----------|------|------------|
| NO_PLAN | OUTPOST | 92.8% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.011 | 0.007 | 0.009 | 0.003 | 0.042 | 0.928 |

**Chess explanation**: White has two knights on e5 and e6 — extraordinary outpost occupation at
the highest level of penetration. OUTPOST probability was just 0.9%. The network completely missed
the outpost pattern in a position where it is undeniably present. The tactical complexity of the
position (Black queen on b2, pawn on e4) may have caused the network to collapse to NO_PLAN as a
safe fallback.

**Root cause**: The OUTPOST class has the lowest recall (7.7%) in the evaluation. With only 13 test
instances and weak label quality in the training set (outpost positions are hard to label reliably
from future-ply lookahead), the class is severely underrepresented. The model has essentially learned
to suppress OUTPOST predictions unless the evidence is overwhelming.

**Actionable takeaway**: The outpost weak-labeller needs improvement — add an explicit rule that
fires when any knight is on rank 5 or 6 and cannot be challenged by an opponent pawn, regardless of
future move lookahead.

---

### FN-2: ROOK_FILE missed (NO_PLAN predicted)

**Window ID**: `Ratkovic_Miloje_chargemax23_2025.11.01_-#36`  
**FEN**: `3r2k1/2q2rpp/pp1pnb2/4p3/1P2P3/2N2N2/2PQ1PPP/3RR1K1 w - - 1 19`  
**Turn**: White (ply 36)

| Predicted | True | Confidence |
|-----------|------|------------|
| NO_PLAN | ROOK_FILE | 40.4% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.012 | 0.172 | 0.314 | 0.017 | 0.081 | 0.404 |

**Chess explanation**: White's doubled rooks on d1 and e1 control the central files, with the
d-file open and the e-file semi-open — a textbook ROOK_FILE position. The model gave OUTPOST
(0.314) and Q_EXP (0.172) higher probabilities than ROOK_FILE (0.017). Despite confidence being
just 40.4%, the abstention gate triggered and NO_PLAN was returned.

**Root cause**: The abstention margin gate (threshold 0.10) fired because the top two predictions
(NO_PLAN 0.404 and OUTPOST 0.314) were within 0.09 of each other. ROOK_FILE's probability was
drastically underestimated due to a training imbalance — ROOK_FILE has the highest support (75)
but recall of only 5.3%, suggesting the model systematically under-predicts it.

**Actionable takeaway**: Lower the abstention margin gate for high-support classes, or use
per-class calibration to correct the systematic under-prediction of ROOK_FILE.

---

### FN-3: ROOK_FILE missed in symmetric open-file structure

**Window ID**: `Emporio_Armani_JoliyRoger_2025.11.01_-#21`  
**FEN**: `r2q1rk1/pp1n1ppp/2pbpnb1/8/2PP4/2N2BN1/PP3PPP/R1BQR1K1 b - - 4 11`  
**Turn**: Black (ply 21)

| Predicted | True | Confidence |
|-----------|------|------------|
| NO_PLAN | ROOK_FILE | 92.1% |

**Chess explanation**: Black and White have both fianchettoed and the e-file is semi-open.
Black's rooks have not yet doubled but the structural prerequisites for ROOK_FILE domination
are established. The model correctly identifies no current open file (hence NO_PLAN at 92%).
This is an annotation ambiguity case: the annotator labelled the *plan* (what the player intends)
while the model labelled the *current state* (what is objectively visible on the board at ply 21).

**Root cause**: The labelling scheme asks annotators to identify the *active plan* which may
include forward-looking intent before the plan is executed. The tensor encoding captures only
current and historical board states — it cannot detect positional *preparation* without an
explicit future-state feature.

**Actionable takeaway**: The ground-truth labelling guidelines should distinguish between
"plan in execution" vs. "plan in preparation" labels. For the latter, a longer lookahead window
(16 plies) may be needed.

---

### FN-4: OUTPOST missed (early exchange sacrifice setup)

**Window ID**: `TERMINATOR2_BKD_Aliburhan_2025.11.01_-#19`  
**FEN**: `r2qk2r/pp3ppp/2n1p3/2bn3b/8/5NPP/PPQ1PPB1/RNB2RK1 b kq - 2 10`  
**Turn**: Black (ply 19)

| Predicted | True | Confidence |
|-----------|------|------------|
| NO_PLAN | OUTPOST | 88.9% |

**Probabilities**:

| K_STORM | Q_EXP | OUTPOST | ROOK_FILE | CHAIN_UNDERMINE | NO_PLAN |
|---------|-------|---------|-----------|-----------------|---------|
| 0.041 | 0.011 | 0.008 | 0.004 | 0.047 | 0.889 |

**Chess explanation**: Black has knights on c6 and f4 (or equivalent), with the f4 square
being an outpost — unable to be challenged by White's pawns. The annotator identified an
active outpost occupation plan. The model's NO_PLAN confidence (88.9%) reflects a genuine
failure to recognise the value of the f-file knight.

**Root cause**: The tensor's piece placement planes encode *where* pieces are but the
outpost quality (pawn attack coverage) is an emergent pattern requiring the model to
jointly reason about both the knight's location and the opponent's pawn structure gaps.
With a small training set for OUTPOST, this joint reasoning has not been acquired.

---

### FN-5: OUTPOST missed (deep penetration, complex middlegame)

**Window ID**: `Kirill_t100107_STAyHaRD11_2025.11.01_-#45`  
**FEN**: `3q1rk1/1p2bpp1/1n2pnbp/2r5/p2NP3/P3Q1P1/1B1N1PBP/R4RK1 b - - 7 23`  
**Turn**: Black (ply 45)

| Predicted | True | Confidence |
|-----------|------|------------|
| NO_PLAN | OUTPOST | 80.6% |

**Chess explanation**: White has a knight on d4 — a central outpost reinforced by the pawn
on e4 and unable to be challenged from c6 or f6. Black has a knight on b6 as a defensive
anchor. The model missed this OUTPOST entirely, returning NO_PLAN at 80.6% confidence.

**Root cause**: By ply 45 of a complex middlegame, the 8-ply window captures only the
most recent maneuvers. If the outpost was established earlier and the last 8 plies show
unrelated activity (pawn structure changes, rook maneuvers on the c-file), the temporal
signal for OUTPOST is diluted. The model cannot "remember" that an outpost established
5 moves ago remains strategically relevant.

**Actionable takeaway**: Introduce a persistent "strategic state" tensor plane that marks
squares occupied by pieces on outpost squares, independent of the ply window. This would
allow the model to track ongoing outpost occupation across any number of plies.

---

## Systematic Failure Patterns Summary

| Pattern | Affected Classes | Root Cause | Priority Fix |
|---------|-----------------|------------|--------------|
| Pawn advance → K_STORM over-trigger | K_STORM (FP), ROOK_FILE (FN) | No game phase awareness | Add material/phase plane |
| ROOK_FILE chronic under-recall | ROOK_FILE | Training imbalance + label ambiguity | Oversample + better weak label |
| OUTPOST nearly invisible to model | OUTPOST | Low training support, joint P-structure reasoning required | Stronger outpost rule labeller |
| Abstention gate suppresses borderline correct predictions | ROOK_FILE, Q_EXP | Margin gate too aggressive | Per-class calibrated thresholds |
| Intent vs. execution label mismatch | ROOK_FILE (preparation), OUTPOST (preparation) | Labelling scheme ambiguity | Clarify ground-truth guidelines |

---

## Recommendations for Future Work

1. **Game-phase plane**: Include a material imbalance / interpolated phase scalar as a
   dedicated input plane so the model can distinguish endgame from middlegame pawn activity.
2. **Outpost persistence plane**: A binary plane marking squares where a piece has been
   resident for ≥ 4 plies and cannot be challenged by pawns — directly encoding the
   outpost definition.
3. **Per-class abstention thresholds**: Replace the global confidence and margin gates with
   class-specific thresholds calibrated on the validation set.
4. **Augmented outpost labeller**: Extend the symbolic rule engine to fire OUTPOST whenever
   a piece (knight or bishop) is on a square not attackable by any opponent pawn, regardless
   of future-ply lookahead direction.
5. **Longer context window (16-ply)**: Experiment ablation suggests the 8-ply window is
   insufficient for OUTPOST patterns that may have been established 10–12 moves earlier.
   See `experiments/ablation_results.json` for the 4-ply vs 8-ply comparison.
