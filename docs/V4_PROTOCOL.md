# Model v4: more training data + seed ensemble — rules fixed before results

Written 2026-12-02, **before any v4 model was trained or scored**. Based on the user's explicit
choice to try only these two ideas overnight: more training games, and averaging the three
confirmation seeds. Thresholds here are not changed after seeing results.

**This is exploratory.** v4 does not automatically become the app model even if every gate
passes; that remains a decision for the team, same as v3.

## What "more data" means here

All earlier builds (the 80,000-game cache, and holdouts 1–3) only ever scanned the Lichess Elite
archive's first ~99,755 raw games. `scripts/build_extra_train.py` scans **forward from exactly
that point** — a disjoint region of the archive — labels every valid game with the corrected
`side_to_move_v2` labeler, and keeps up to 30 random positions per game plus every extra
`CHAIN_UNDERMINE` position (the same sampling rule `build_allpos_dataset.py` uses for `train`).
Every kept row is written with `split="train"`: these games were never part of the original
70/15/15 split, so they only ever add to training, never to validation or test.

Annotation-benchmark games and duplicate model inputs are excluded exactly as in
`build_allpos_dataset.py`. The output's `meta.json` and `games.csv` are written in the same shape
`build_fresh_holdout.py` expects from an `--after-holdout` entry, so holdout 4 (below) can exclude
these games by listing this directory alongside the three real holdouts.

`scripts/combine_train_v4.py` then concatenates this extra data with `data/processed/allpos_stm`'s
existing train split into `data/processed/allpos_stm_v4` (validation is copied unchanged), so
`final_training.py` and `tune_logit_bias.py` need no code change to train on the combined set.

## Design

- **Variant:** `S3_stm_no_ties` — v3's selected recipe (ties excluded from training), unchanged.
  This isolates the effect of more data from any other change.
- **Data:** `allpos_stm_v4` (combined train), the same `allpos_stm` validation set used throughout
  v3, so v4's validation numbers are directly comparable to v3's.
- **Seeds:** 42, 123, 999, as in v3's confirmation round.
- **Ensemble:** the mean of the three seeds' bias-adjusted logits, argmax taken after averaging.
  No new tuning step is fit on top of it.

## Primary score and selection

Same method as v3: for each seed, fit the per-class bias on one half of validation games and
score the other half, then average the two held-out scores. This is the primary score.

v4 is considered an improvement only if:
- the mean primary score over the three seeds, **or** the ensemble's score, is at least
  **0.005** above v3's selected run (`S3_stm_no_ties`, seed 42, primary score 0.6063), and
- that comparison uses validation only.

## Gates for replacing the app model

Identical in spirit and threshold to [V3_PROTOCOL.md](V3_PROTOCOL.md):

| Gate | Condition |
|---|---|
| A: improvement over the refitted current model | Mean seed score (or ensemble) ≥ v1-refit + 0.010 |
| B: train/validation gap, every seed, raw output | Same-class-mix gap ≤ 3 macro-F1 points and ≤ 2 accuracy points |
| C: stability | Sample standard deviation of raw validation macro-F1 across seeds ≤ 0.005 |
| D: unseen games | Every seed's raw macro-F1 on holdout 4 within 0.020 of raw validation |
| E: beats v1 on unseen games | Mean biased macro-F1 on holdout 4 ≥ v1-refit + 0.010, and the best seed beats v1-refit |

**Also reported, not blocking:** whether v4 beats **v3's own candidate** (`S3_stm_no_ties`,
seed 42) on holdout 4, since that is the real question this experiment asks. v3's candidate is
scored on holdout 4 for this comparison alongside v1 and the rule baselines.

The app model is replaced only if A–E all pass **and** the team decides to use v4. v1 and the v3
candidate are both kept regardless of outcome.

## Holdout 4

- Never built or touched before this protocol was written.
- 6,000 games, built with `build_fresh_holdout.py --after-holdout holdout_full holdout2_full
  holdout3_full <extra_train_v4 dir>`, so it cannot overlap the 80k build, holdouts 1–3, or the
  new extra-training games.
- Scored once, filtered and all-position versions, guarded by the existing marker-file mechanism.

## Limits

- All labels are rule-engine weak labels; this measures agreement with those rules.
- Only one new idea (more data) is actually new; the ensemble is a cheap addition, not a trained
  change.
- No new holdout-builder capacity exists beyond this one; a further model change after v4 needs
  yet another fresh holdout, and the archive has roughly 180,000 raw games left for that.
