# Phase 1 audit: model generalization

**Date:** 2026-12-01. **Code:** commit `fa6e55b`. **Nothing was trained, relabelled or changed.**

**Later the same day:** the labelling, pawn-chain, explanation and holdout-builder fixes were made
(not committed), and the selection rules were written in [V3_PROTOCOL.md](V3_PROTOCOL.md). The
`evaluate.py` and annotation-tool changes in section 9 are still to be done. Findings below describe
the code before those fixes.

Evidence tags: **[measured]** run during this audit; **[recorded]** read from saved project files and
not re-run; **[code]** follows from reading the source.

All scores are agreement with **rule-engine weak labels**, not with human judgement.

## 1. Main findings

1. **The filtered-to-full drop is mostly not a training-data problem.** The project already trained
   on all positions (v2). It improved full-test macro-F1 by about 3 points and left a 12-point gap.
2. **Weak labels ignore whose turn it is.** Fixing this changes 24.4% of labels in a training-game
   sample and removes about half of all plan labels.
3. **The pawn-chain rule is not colour-symmetric.** Reproduced on a test position.
4. **"No plan" mixes two cases:** quiet positions and ties between plans. The training filter
   removes every tie.
5. **Pawn-chain labels depend heavily on future moves.** After the player fix, 69.1% have no rule
   evidence at all in the four boards the model sees.
6. **Both fresh test sets have been used.** A new one is needed, and the builder cannot yet create
   a third one safely.

## 2. Distribution shift

Second holdout, same positions for every predictor, macro-F1 **[recorded]**
(`docs/V2_RESULTS.md`, `docs/V2_ACCURACY_INVESTIGATION.md`):

| Predictor | Trained on | Filtered (147,164) | All positions (463,408) | Gap (points) |
|---|---|---|---|---|
| v1, shipped | filtered positions | 72.2 | 55.4 | 16.8 |
| v2 candidate, seed 42 | all positions | 70.5 | 58.3 | 12.2 |
| Rule engine, past moves only | not trained | 66.8 | 55.6 | 11.2 |

- A predictor with no training also shows a gap of 11 points. The filtered subset is **easier to
  score on**, whatever the training data.
- Training on all positions raised full-test macro-F1 by 2.9 points and lowered filtered macro-F1
  by 1.7 points (1.1 with matched score adjustment). So training mismatch matters, but explains only
  a small part of v1's gap. These figures should not be added as if they were separate causes.
- v2 scored 58.1 on all-position validation and 58.3 on unseen games. It shows no unseen-game gap on
  that population.
- v2 was **not promoted**: it narrowly failed the project's train/validation gap check (gate B).
- The earlier statement that training-data mismatch was the likely main cause is **not supported**.
  The audit file `PROJECT_AUDIT_2026-12-01.md` also left v2 out.

**Why the filtered set is easier [code]** (`filter_and_balance`, `src/data/weak_labeler.py`):

- Confidence is the mean rule score over the current and next 8 plies. For no-plan it is
  `1 - best score`. It is not a calibrated probability.
- Positions need confidence of at least 0.55 and a material difference of at most 800.
- Each game keeps its 25 highest-confidence positions.
- Later moves therefore decide **which positions are kept**, as well as their labels. They never
  enter the model input.

**Pass rates differ by class** (quality filter plus per-game cap, current labels) **[measured]**:
K_STORM 27.9%, Q_EXP 39.3%, OUTPOST 53.8%, ROOK_FILE 47.7%, CHAIN 26.8%, NO_PLAN 23.8%.

## 3. Wrong-player labels

**Cause [code].** `label_game` takes `evaluate_window(...).all_scores`, which is the highest score
of **either colour** for each plan, at all nine plies. The model input is oriented to the side to
move, and the app's rules and explanations already use `evaluate_for_side`.

**Fix.** Take the player to move at ply `t`, and score **that same colour** at every ply from `t` to
`t+8` with `evaluate_for_side`. Do not switch colour as the turn changes during the look-ahead.

**Effect [measured].** 900 training-split games (every 60th raw game), 68,733 positions. The script
reproduced the current labels with 0 mismatches. No validation or test games were used.

| Class | Current, all positions | Corrected, all positions | Current labels that stay the same | Current labels that become no-plan |
|---|---|---|---|---|
| K_STORM | 7.1% | 4.9% | 47.6% | 49.9% |
| Q_EXP | 11.8% | 8.0% | 49.6% | 48.2% |
| OUTPOST | 16.0% | 9.9% | 53.8% | 41.1% |
| ROOK_FILE | 5.3% | 3.2% | 49.6% | 45.6% |
| CHAIN_UNDERMINE | 0.7% | 0.5% | 47.3% | 51.9% |
| NO_PLAN | 59.1% | 73.4% | 92.8% | 92.8% |

**Consequences**

- **Old and new scores cannot be compared.** Always predicting no-plan would go from about 59% to
  about 73% accuracy with no model improvement. Judge on macro-F1 and per-class results.
- **The rules become a stronger baseline on accuracy.** On this sample, corrected labels:

  | Past-only rule engine, player to move | Accuracy | Macro-F1 |
  |---|---|---|
  | 8 boards | 81.0% | 59.1% |
  | 4 boards (model's view) | 83.0% | 58.8% |

  These are training-game figures. A retrained CNN has not been compared with them.
- With the current filter, corrected CHAIN labels fall to 0.2% of the filtered set.

## 4. Other label problems

### 4.1 Pawn-chain colour asymmetry

- **Symmetry check [measured]:** 5,833 windows, each checked for both colours. The tensor encoder
  had 0 mismatches. Four rules had 0. CHAIN_UNDERMINE had 27.
- **Reproduced:** white chain c3-d4-e3. Black attacking c3 scores 1.0, but the colour-swapped
  position scores 0.0. For an attack on e3 the results reverse.
- **Cause [code]:** `_pawn_chains` sorts a chain by rank only. With two pawns on the rearmost (or
  front) rank, discovery order picks one as `chain[0]` (or `chain[-1]`), and the rule checks only it.
- **Proposed fix:** check every pawn on the rearmost rank as a base and every pawn on the front
  rank as an apex. **This changes a label definition, so it needs approval.**
- I confirmed the cause on the test position. I did not check that it explains all 27 cases.

### 4.2 Two kinds of no-plan **[measured]**

| Kind | Share of current no-plan | Share of corrected no-plan | Passes the filter |
|---|---|---|---|
| Quiet: best plan below 0.50 | 84.2% | 96.3% | about 87% to 91% |
| Tie: a plan reaches 0.50 but leads by less than 0.15 | 15.8% | 3.7% | **0%** |

A tie gets confidence `1 - best`, which is at most 0.5, so the 0.55 threshold always removes it.
These are uncertain positions, not quiet ones.

## 5. Pawn-chain undermining

**Counts, current labels [recorded]**

| Set | CHAIN positions | Share |
|---|---|---|
| v1 training cache (before balancing) | 8,891 | 0.65% |
| v1 validation | 1,962 | 0.67% |
| Full holdout | 3,435 | 0.72% |
| v2 training, uniform sample | 14,234 | 0.87% |

**v1 full holdout [measured, earlier today]:** precision 13.8%, recall 28.1%, F1 18.5%.
Of 3,435 true CHAIN positions: 965 correct, 1,883 predicted no-plan, 214 K_STORM, 181 Q_EXP,
158 OUTPOST, 34 ROOK_FILE. Of its false alarms, 4,243 were true no-plan.

**Plan labels with no rule evidence in past boards [measured]**

| Class | Current labels (8 boards, either colour) | Corrected (8 boards) | Corrected (4 boards) |
|---|---|---|---|
| K_STORM | 2.6% | 4.6% | 6.8% |
| Q_EXP | 1.7% | 3.7% | 5.5% |
| OUTPOST | 9.0% | 14.2% | 14.2% |
| ROOK_FILE | 6.0% | 10.4% | 10.4% |
| CHAIN_UNDERMINE | 43.8% | 57.1% | 69.1% |

**Diagnosis**

- **Target definition (supported).** The rule scores CHAIN only after a pawn push, so many labels
  describe an attack that has not started. Zero rule evidence does not prove a position is
  unpredictable.
- **Rarity and overlap (supported).** Under 1% of positions, overlapping Q_EXP and K_STORM
  **[recorded]**.
- **More examples did not help [recorded].** Variant F had about twice as many CHAIN rows as G,
  the same F1 (24.5 against 24.2) and a larger recall gap (30 against 20 points).
- **Not supported:** further oversampling or extra CHAIN loss weight.
- This class may stay weak after retraining.

## 6. Model and training

**Network [code]:** input `(112, 8, 8)`; only the newest 56 channels (4 boards) are used.
Stem convolution, 3 residual blocks, 64 channels, GELU, global average pooling, LayerNorm,
dropout 0.3, 6 outputs. 254,854 parameters. Inputs are binary planes, so no fitted input
normalization is needed.

**Training [code, recorded]:** AdamW, learning rate 0.001, weight decay 0.001, cosine schedule,
batch 128, up to 16 epochs, patience 3, gradient clipping 1.0, label smoothing 0.05, left-right
mirroring for eligible classes. Best epoch chosen by raw validation macro-F1; best epochs were 4 to 6.
`config/config.yaml` does **not** describe these runs.

**Class imbalance is compensated twice [code].** Training data is class-balanced (30% cap) **and**
the loss uses inverse-frequency weights. Raw v2 predicts no-plan for 25% of positions where the
truth is 59%, and gives a plan to 61% of no-plan positions **[recorded]**. The investigation links
this to the double compensation; no controlled run has tested it on all-position data.

**History:** four boards beat one board by about 2 macro-F1 points on current labels (full holdout:
55.3 against 53.2; paired interval +2.0 to +2.4) **[measured, earlier today]**. Four boards show
only **one** recent move by the player to move; the rules look at three. Eight boards have not been
tested properly at this data size. Larger capacity is untested. Whether global average pooling
loses useful location information is only a hypothesis.

**Inference [code]:** the saved model adds the per-class bias. The app then applies temperature 1.2,
and shows no-plan when confidence is below 0.40 or the margin below 0.10. The hybrid model mixes
70% network with 30% rules. Reports must keep **raw**, **adjusted** and **app output** separate.

## 7. Score adjustment

- **Method [code]:** coordinate search from -3 to 3 in steps of 0.25, three passes, maximizing
  validation macro-F1, then mean-centred. A two-half check by validation game is also run.
- **Leakage [recorded]:** fitted on validation only. For v2, refitting reproduced the vector exactly.
- **Effect on v2, all unseen positions [recorded]:** macro-F1 48.8 to 58.3; accuracy 55.5% to
  72.1%; balanced accuracy 69.6% to 60.1%; CHAIN recall 63.1% to 31.1% (CHAIN F1 12.6 to 24.1).
- **Stability [recorded]:** v1 bias values differ noticeably between seeds (K_STORM -0.63 to -0.96),
  while full-test macro-F1 stays between 54.9 and 55.3.
- **Caveat:** the same validation set chooses the variant, epoch, seed and bias.

## 8. Leakage and test-set history

| Check | Result |
|---|---|
| Same game in two splits | None found (hash split by game; repeated move lists dropped) **[measured earlier, code]** |
| Future moves in model input | None; encoder receives past boards only, and the last slot is checked against the labelled board **[code]** |
| Future moves in app inference | None **[code]** |
| Later moves in evaluation selection | **Yes.** The filtered sets are selected using them. Report them as filtered |
| Identical positions across splits | 14,140 shared between train and test in the 80k cache, by FEN without move counters **[recorded]**. The effect was not measured, and identical four-board inputs between training data and holdouts have not been checked |
| Bias fitted outside validation | No |
| Preprocessing fitted on data | None needed |

**Used evaluation data:** the old 80k test split (once for variant C; today's audit also sampled 150
of its games to study labels, with no model), holdout 1, holdout 2, and the 222-position reference
sheet. **None can be the untouched test for a new model.**

**A new holdout is possible [measured]:** the archive has 280,246 raw games; about 93,654 have been
consumed. **Blocker [code]:** `_skip_and_excluded` accepts one earlier holdout that must start
directly after the 80k games. Passing holdout 2 raises an error. It needs to accept a chain of
earlier holdouts and exclude all of their games.

## 9. Proposed changes (not yet made)

### Phase 3: correction

| File | Change |
|---|---|
| `src/data/weak_labeler.py` | Score only the player to move at `t`, across the whole look-ahead. Record `label_status`: plan, quiet or tie |
| `src/rules/rule_engine.py`, `src/rules/fact_extractor.py` | Pawn-chain base and apex fix (needs approval) |
| `scripts/build_allpos_dataset.py`, `scripts/build_scaled_dataset.py` | Save `label_status`; write to new folders such as `data/processed/allpos_stm`; keep the same games and splits |
| `scripts/build_fresh_holdout.py` | Accept every earlier holdout when building holdout 3 |
| `scripts/final_training.py` and a new run script | New variants and checkpoint tags; **never write over `mindcheck_final.*`** |
| `src/models/evaluate.py` | Use the same player-to-move rules as the app; report every metric the task lists |
| `src/ui/renderer.py` | A blind annotation mode with no result, no future moves and no game link |

**Tests:** White to move; Black to move; mirrored positions; colour-swapped equivalents; only the
opponent has a plan (label must be no-plan); colour held fixed through the look-ahead; two-base
pawn chain; tie against quiet status; input does not change when future moves change; splits and
duplicates; new holdout excludes every earlier game; score adjustment; model save and load.

### Phase 4: experiments

Write and commit the selection rules **before** any result exists. Select on **all-position
validation with corrected labels**, by held-out-fold adjusted macro-F1.

| Run | Single change | Question |
|---|---|---|
| E0 (no training) | Always no-plan, past-only rules, current v1 and v2 on corrected validation | What must a new model beat? |
| E1 | v2 recipe on corrected, all-position data | New baseline |
| E2 | E1 without class-weighted loss | Does double compensation hurt? |
| E3 | E1 with tie positions left out of the training loss | Do tie labels act as noise? |
| E4 | E1 with 8 boards (also adds 32,256 parameters) | Does more history help? |

- Screen each with seed 42. Run E1 and the winner with seeds 42, 123 and 999; report mean and spread.
- Train a one-board model on corrected labels with the same three seeds.
- Combine two winning changes only if a further run confirms the combination.
- A capacity test is optional and only if time remains.
- Keep ties in all-position evaluation. Also report results with them removed, clearly labelled.

### Phases 5 to 7

- Build holdout 3 after the selection rules are fixed. Score each final run **once**, on both its
  filtered and all-position versions.
- Report training, validation, filtered test and full test: accuracy, macro precision, recall and
  F1; balanced accuracy; ROC AUC on the full test; per-class results and confusion matrices; raw,
  adjusted and app output.
- Compare on identical positions with corrected labels: old v1, one-board CNN, rules, always
  no-plan and the new model. Keep old-label results in a separate section.
- Replace the app model only if the pre-set rules pass. Keep v1 and its files.
- **Human check (optional):** about 40 positions per class by hidden weak label, from holdout 3.
  Two people label independently in the blind tool, with no AI or script help. Report agreement
  before consensus, then each model against consensus. Also report results weighted back to natural
  class frequencies.

### Time and risk

Recorded earlier timings: v2 data builds 26.4 min (training) and 6.5 min (validation); v2
four-board runs 13 to 16 min each. My rough estimate for all builds and runs is **about 4 hours of
computer time**, plus code, tests and reports. New eight-board timings are unknown.

- Submission is due **6 December**, and the report, slides and ZIP are still missing.
- Suggested cut-off: if the new model is not selected and evaluated by **3 December**, submit v1
  with the limitations stated.
- Windows ran out of virtual memory today with 12 PyTorch worker processes. Use fewer workers.
- These files belong mainly to Shahzad's part of the project, so Shahzad should know about the changes.

## 10. Suggested report wording (current model)

> The shipped model scored 85.6% accuracy and 72.3% macro-F1 on a filtered test set, but 68.8% and
> 55.3% on all positions from the same unseen games. The filtered set keeps positions whose
> rule-generated labels are confident, and that selection uses later moves. It is easier to score
> on: a past-only rule engine with no training also did much better on it (66.8% against 55.6%
> macro-F1 on a second holdout). A model trained on all positions improved all-position macro-F1
> from 55.4% to 58.3% on that holdout, but still scored 70.5% on its filtered version. Training-data
> mismatch therefore explains only part of the drop. That model was not adopted because it narrowly
> failed a preset train-validation gap check. All results measure agreement with rule-generated
> labels, which were also found to ignore which player was to move.

## 11. Limits of this audit

- The label comparison used 900 training games, not the full dataset.
- No model was trained, and no model was scored on corrected labels.
- V2 and gap figures come from saved records and were not re-run.
- Measurement script (kept outside the repository, in the temporary audit folder):
  `phase1_labels.py`.
