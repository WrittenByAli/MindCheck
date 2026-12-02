# Model v3: selection rules, fixed before results

Written on 2026-12-01, **before any model was trained or scored on corrected labels**. Thresholds
must not change after results are seen. Any amendment must be dated, explained and made before the
result it affects exists.

**Already seen when writing these rules:** the corrected class mix and the past-only rule scores on
900 **training** games ([PHASE1_GENERALIZATION_AUDIT.md](PHASE1_GENERALIZATION_AUDIT.md)), and all
v1 and v2 results on the old labels.

All scores are agreement with rule-engine **weak labels**, not with human judgement. Scores on
corrected labels (`side_to_move_v2`) cannot be compared with earlier scores.

## Data

| Item | Rule |
|---|---|
| Labels | `side_to_move_v2`, with the corrected pawn-chain rule |
| Games and split | The same games and game-level split as the 80,000-game build |
| Training pool | 30 random positions per training game from ply 12; no confidence or material filter. Only `uniform` rows are used |
| Validation | 25 random positions per validation game from ply 12; no filter. **All selection uses this** |
| Filtered validation | The validation positions that have confidence of at least 0.55 and material difference of at most 800. This is a random-sample version, without the per-game top-25 cap. Reported only |
| Annotation windows | Training games and identical inputs removed, as in v2 |
| Location | `data/processed/allpos_stm`. Earlier caches are not touched |
| Old 80k test split | Never read |

## Runs

| Name | What it is |
|---|---|
| `S1_stm_base` | v2's recipe: 4 boards, balanced sampling, class-weighted loss, mirroring, dropout 0.3, weight decay 0.001 |
| `S2_stm_no_class_weights` | S1 without class-weighted loss |
| `S3_stm_no_ties` | S1 with tie positions removed from **training only** |
| `S4_stm_8ply` | S1 with 8 boards. This also adds 32,256 parameters, so a gain cannot be credited to history alone |
| `S0_stm_1ply` | Current board only, for comparison |

Training settings are otherwise those in `scripts/final_training.py`: up to 16 epochs, patience 3,
batch 128. Checkpoints use the tag `_v3`.

## Primary score

For each run, fit the per-class bias on one half of the validation games and score the other half,
then swap. The **primary score is the mean of the two held-out macro-F1 values** on all-position
validation, with ties included.

## Selection

1. **Screen:** train S1 to S4 with seed 42.
2. A change qualifies only if its primary score is **at least 0.005 above S1**.
3. The qualifying run with the highest score is the winner. If none qualifies, S1 wins.
4. If two or more qualify, one combined run of the two best changes is allowed. It wins only if it
   is at least 0.005 above the best single change. No other combinations.
5. **Confirm:** train S1 and the winner with seeds 42, 123 and 999, and S0 with the same seeds.
6. The final seed is the winner's seed with the highest primary score.
7. Report every run, including failed ones, with mean, sample standard deviation and range.

## Comparisons

Scored on identical positions with corrected labels:

- Always no-plan.
- Past-only rules for the player to move, with 4 boards and with 8 boards.
- **v1-refit:** the current v1 weights with the bias fitted again on corrected validation. Also v1
  as shipped.
- v2 candidate with the bias fitted again on corrected validation.
- S0, S1 and the winner.

## Gates for replacing the app model

Validation gates are decided before the new test set is built.

| Gate | Condition |
|---|---|
| A: improvement | Winner's mean primary score is at least v1-refit's primary score + 0.010 |
| B: overall gap | Every winner seed: same-class-mix gap of at most 3 macro-F1 points and 2 accuracy points, raw output, rows the model trained on against validation |
| C: stability | Sample standard deviation of raw validation macro-F1 across winner seeds is at most 0.005 |
| D: unseen games | Every winner seed: raw macro-F1 on a seeded 25-per-game sample of holdout 3 is within 0.020 of raw validation |
| E: beats v1 on unseen games | On the same sample, with validation biases: the winner's mean macro-F1 is at least v1-refit + 0.010, and the final seed beats v1-refit |

**The model is replaced only if A to E all pass.** Otherwise v1 stays in the app, v3 is saved as a
candidate, and the report states that v1 was trained on either-colour labels. v1 files are kept in
every case.

### Reported, not blocking

- **Against the rules:** the final seed against both past-only rule baselines on every holdout 3
  position, with a 95% game-bootstrap interval of the difference. The report must say plainly if
  the network does not beat them.
- **History:** a benefit from history is claimed only if the winner uses more than one board and
  the paired 95% interval against S0 on holdout 3 is entirely above zero.
- **CHAIN_UNDERMINE:** precision, recall, F1, confusion row and column, and recall gap. No
  improvement is promised.

## Holdout 3

- Build only after the winner, seed, biases and gates A to C are recorded.
- 6,000 unused games, starting after raw game 93,654, listing **both** earlier holdouts in
  `--after-holdout`.
- Score each model **once**, guarded by a marker file. Nothing is fitted or changed afterwards.
- Report both the filtered and the all-position versions. All-position results are the main ones.

## Reporting

- **Sets:** training (trained rows), all-position validation, filtered validation, filtered test
  and all-position test.
- **Metrics:** accuracy, balanced accuracy, macro precision, recall and F1; per-class precision,
  recall, F1 and support; confusion matrices; macro ROC AUC (one-vs-rest) on the all-position test.
- **Outputs, kept separate:** raw network, bias-adjusted network, and app output with its
  uncertainty fallback to no-plan. App thresholds and fusion weights are not tuned in this protocol.
- **Ties:** included in all main results. Results without them may be added and must be labelled.
- Old-label results stay in a separate, clearly marked section.

## Clarifications (2026-12-01, made before any v3 model was trained or scored)

- **Combined run.** If two or more changes qualify, the combined run is always trained (seed 42).
- **S0 for the history comparison** is the S0 seed with the highest primary score.
- **Training metrics** use every row the run trained on, so the class mix is the balanced one. The
  train-validation gap for gate B still uses the same-class-mix measure.
- **Which models see holdout 3:** v1 as shipped, v1-refit, v2-refit, and every confirmation seed
  of S0, S1 and the winner. Screening runs that lose are not scored on it.
- **App output** is reported for the final seed, both alone with the app's uncertainty fallback and
  blended with the rules as the app's hybrid option does.
- **Candidate files.** The final seed is saved as `models/checkpoints/mindcheck_v3_candidate.*`
  whatever the gates say. `mindcheck_final.*` is not written. Replacing the app model is a separate,
  manual step.
- **Data builds** run on a CPU-only PyTorch environment with the same python-chess and NumPy
  versions, to save memory. Training runs on the GPU environment.

## Run log

- **2026-12-01, about 22:56:** `S4_stm_8ply` seed 42 stopped before its first epoch: the machine could
  not allocate 2.1 GB to hold the validation tensors. S1 to S3 had finished. The loader now reads
  from disk when an allocation fails. This changes where data is held, not the batches or any
  training setting; a test checks the batches are identical. The run was restarted from the start;
  finished runs were kept. No rule or threshold changed.

- **2026-12-02, about 01:22:** the past-only rule baseline on holdout 3 hung. Its worker processes
  could not start because virtual memory was nearly exhausted. The stuck stage was stopped and
  restarted with 3 workers instead of 6. Holdout 3 had not been scored (no result or marker file).
  No rule or threshold changed.

## Time limit

If the winner is not selected and evaluated by the end of **3 December 2026**, work stops, v1 is
submitted, and its limitations are stated.
