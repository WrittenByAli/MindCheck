# MindCheck: History-Aware Chess Strategic Plan Recognition

**AI2002 – Artificial Intelligence, Fall 2026**
National University of Computer and Emerging Sciences, Islamabad Campus
Instructor: Dr. Muhammad Bilal
Group 29, Path A (Software-Based)

| | |
|---|---|
| Shahzad Ahmad | 24I-3090: data pipeline, rule engine, model architecture and training |
| Muhammad Ali | 24I-3158 — temporal tracking, fusion, explanations, Streamlit app, deployment, and (as described in Sections 7-9) the label-perspective fix and the v3/v4 retraining |

---

## Abstract

MindCheck is a Streamlit application that looks at the last few moves of a chess game and names
the strategic plan the side to move appears to be carrying out: a kingside pawn storm, a
queenside expansion, an outpost, a rook-file buildup, undermining a pawn chain, or no plan at
all. The prediction comes from a residual CNN that reads a `(112, 8, 8)` tensor built from four
board snapshots, blended with a small set of hand-written chess rules and tracked across moves
with a short hysteresis window so the label doesn't flicker every ply. Training labels come from
those same rules, looking ahead eight half-moves to confirm a plan was actually carried out, which
is a weak-supervision setup and not human ground truth.

Partway through the project we found that the labeling code scored both colours and kept
whichever scored higher, so a label sometimes described the opponent's plan rather than the side
to move's. Fixing this, retraining, and deciding whether to ship the retrained model is most of
what this report covers, because it's the part of the project that actually involved debugging,
disagreement about thresholds, and a decision we had to justify rather than just implement. The
model currently running in the app is a three-seed ensemble trained on the corrected labels; it
scores 62.1% macro-F1 against 41.7% for the original model on the same 6,000 held-out games, but
it narrowly failed one of our own preset checks and we adopted it anyway, which we explain in
Section 9.

---

## 1. Problem and Motivation

Stockfish and every engine built on top of it will tell you a position is +1.8 or that a move
loses a pawn, but it won't tell you *why* a position is good for White beyond "the engine's
internal evaluation function says so." For someone learning chess, which is most of the people
who'd actually use a tool like this, that's not very educational. You can watch a grandmaster
game, see the engine agree that White is better, and still have no idea that what White has been
doing for the last fifteen moves is a minority attack on the queenside. Chess commentary and
annotated game collections explain this kind of thing constantly ("White begins the thematic
...c5 break here"), but an engine evaluation bar doesn't.

The real users here are chess players somewhere between knowing the rules and being strong enough
to recognize strategic patterns on their own: roughly club-level players working through their
own games or studying master games. The practical need is being able to load a game and have
something point out "this is a kingside storm, it's been building since move 14, here's the
evidence" instead of just a number.

So the task we set ourselves was: given a sequence of recent board positions, classify which of a
small set of named strategic plans (if any) the side to move is pursuing. Input is board history;
output is one of six labels plus a confidence and, ideally, something explaining the label that
isn't just "the neural network said so."

We picked Path A. A rule-based system alone wouldn't have been acceptable, and wouldn't have
been as useful either: rules are brittle; "committed pawn storm" has a lot of edge
cases and partial matches that are hard to hand-tune, and a learned classifier can pick up on
combinations of features that are tedious to enumerate by hand. We use a rule engine too (Section
4.4), but it's there to supply evidence and labels, not to replace the network.

---

## 2. What We Mean by "Strategic Plan"

We settled on five plan classes plus a null class, defined in
`docs/06_CHESS_STRATEGY_TAXONOMY_AND_RUBRIC.md`:

| Class | What it looks like on the board |
|---|---|
| `K_STORM` | f/g/h pawns advancing against a castled king, usually with a rook or queen behind them |
| `Q_EXP` | a/b/c pawns advancing for space or to set up a minority attack |
| `OUTPOST` | a knight or bishop sitting on, or heading toward, a square the opponent's pawns can't ever attack |
| `ROOK_FILE` | two heavy pieces doubled on an open or half-open file |
| `CHAIN_UNDERMINE` | a pawn lever striking the base or head of a locked enemy pawn chain |
| `NO_PLAN` | nothing from the above is clearly happening: opening development, a tactical skirmish, quiet maneuvering |

These aren't arbitrary. They're common terms in chess instructional writing, and we picked ones
that are (mostly) identifiable from a handful of bitboard facts rather than anything requiring
deep calculation. `CHAIN_UNDERMINE` turned out to be the hardest of the five for reasons we get
into in Section 10, partly because it's the one that depends most on moves that haven't happened
yet in the window the model actually sees.

---

## 3. Dataset

### 3.1 Source

Games come from the **Lichess Elite Database** (nikonoel's filtered export of Lichess games by
2200+ rated players), CC0-licensed. We work from a 280,246-game archive
(`lichess_elite_2025-11.zip`, SHA-256 `ce46e1cf...`), plus an initial 3,000-game subset we used
early on for annotation sampling. We never scan the whole archive for any single experiment;
different builds consume disjoint ranges of it, tracked by how many raw games each build already
read, so later builds can pick up exactly where an earlier one stopped without re-reading
anything.

Only games with both players rated 2200+ and at least 20 half-moves are kept; the PGN parser also
rejects non-standard variants and anything with a move the engine can't validate.

### 3.2 From a game to a training example

Each position from ply 12 onward (we skip the opening, since there's rarely a committed plan in the
first dozen moves) becomes a window: the current board plus up to the previous 7, encoded as
14 binary planes per board (6 of our own pieces, 6 of the opponent's, castling rights, en passant
square) stacked into a `(112, 8, 8)` tensor. If the side to move is Black, we mirror the board
vertically and swap piece colors before encoding, so the network only ever has to learn "attacker
advancing toward row 0" rather than two separate cases for White and Black. The deployed model
only reads the newest 56 channels (the last 4 boards); the full 112-channel/8-board format exists
in the encoder for completeness and for an ablation we ran on history length.

Labels are generated by `RetrospectiveWeakLabeler`, which runs the symbolic rule engine (Section
4.4) not just on the current window but on the next 8 plies too, and averages the scores. A plan
that's confirmed by subsequent play keeps a high aggregate score; a one-move flicker that doesn't
lead anywhere averages back down to `NO_PLAN`. This is standard weak supervision: the label is
allowed to look into the future, but the model's input tensor never is, and it's checked: every
cached window's last plane-slot is verified against a fresh re-encoding of its own labeled board,
and the dataset builder refuses to finish if that check fails.

### 3.3 Splits and leakage

Games are assigned to train/val/test by hashing the game ID with a fixed seed
(`GameLevelSplitter`), so splitting never has to look at the data itself, and the same game ID always lands in the same
split across different builds. We split at the game level, not the position level, because
neighbouring positions in one game are highly correlated and splitting them into different sets
would leak information. We checked this directly rather than just trusting the splitter: zero
game-ID overlap and zero move-sequence overlap between every pair of splits and holdouts we built,
confirmed by rebuilding the hash-based assignment independently and diffing it against what each
cache actually wrote.

For the main training cache (`scaled_80k`), we used 80,000 valid games: 55,866 train, 11,920 val,
and 12,210 test (that test split exists for an older protocol, see Section 7), producing 1,958,789
weak-labeled windows after confidence filtering.

### 3.4 Class imbalance

Even after only keeping confident labels, `NO_PLAN` dominates. On the natural (unfiltered)
distribution, it's roughly 58–59% of all positions; `CHAIN_UNDERMINE` is under 1%. For training we
cap any class at 30% of the training set and downsample over-represented classes (a seeded random
downsample, not duplication). Validation and test always keep the natural distribution; balancing
only ever touches the training split, otherwise the reported metrics would be measuring performance
on a distribution nobody actually encounters.

---

## 4. Methodology

### 4.1 Why a CNN

A chess board is a spatial grid, and a lot of what defines these plans (pawns on adjacent files,
a knight sitting on a square the opponent's pawns can't reach, two rooks stacked on a file) is a
local or semi-local spatial pattern. Convolutions are the obvious tool for that. Stacking several
recent positions along the channel dimension, rather than feeding in one board, lets the network
see whether a pawn has been pushed recently rather than just that it's currently advanced, which
matters because "advanced and static for 20 moves" and "advanced two moves ago as part of an
ongoing storm" look identical in a single frame.

### 4.2 Architecture

`HistoryChessResNet` (`src/models/residual_cnn.py`): a stem convolution, three residual blocks (two
3×3 convolutions each, GELU activation, identity skip connection), global average pooling, then a
`LayerNorm → Dropout(0.3) → Linear` head producing 6 logits.

Parameter counts, which we verified directly rather than estimated, scale with how much history the
model reads, because the input channel count changes the stem convolution's size:

| Input | Parameters |
|---|---|
| 1 board (14 channels) | 230,662 |
| 4 boards (56 channels), what's deployed | 254,854 |
| 8 boards (112 channels) | 287,110 |

The deployed model slices the newest 56 channels out of the full 112-channel tensor at inference
time (`DeployableModel`, `src/models/inference.py`) rather than the encoder producing a
different-shaped tensor for different models; this keeps one tensor format for every variant and
means switching how much history a model reads is a one-line config change, not a different
pipeline.

### 4.3 Training

AdamW, learning rate 0.001, cosine annealing down to `1e-5`, gradient clipping at norm 1.0, label
smoothing 0.05. Loss is weighted cross-entropy with inverse-frequency class weights computed from
the training batch's own label distribution. We also apply left-right mirror augmentation during
training (`p=0.5`) for classes we verified are approximately mirror-equivariant under the rule
engine: `K_STORM`/`Q_EXP` are swapped by mirroring with only 64.5% agreement in one direction, so
they're excluded from the augmentation by default; `OUTPOST`, `ROOK_FILE`, `CHAIN_UNDERMINE`, and
`NO_PLAN` are included. Windows with any castling right are never mirrored, since a mirrored
position with castling rights intact would describe a position that can't actually occur.

Early stopping on validation macro-F1 with patience 3, up to 16 epochs for the final confirmation
runs. We keep the single best epoch's weights, not the last epoch's.

### 4.4 The rule engine and why we keep it even though we train a neural net

`SymbolicRuleEngine` (`src/rules/rule_engine.py`) scores all five plans from grounded bitboard
facts computed by `ChessFactExtractor` (`src/rules/fact_extractor.py`): open/semi-open files, pawn
chains and their bases, outpost squares, rook batteries, flank pawn advances. Every one of these is
independently testable against a FEN fixture; none of them are learned.

The rule engine does three jobs in this project, and they're genuinely different jobs: conflating
them was the source of our biggest bug (Section 7):

1. It generates weak training labels, by running on the current ply plus 8 plies of look-ahead.
2. It's a baseline we compare the network against (it turns out to be a *strong* baseline, see
   Section 9).
3. In the deployed app, it supplies evidence that's blended with the network's output.

### 4.5 Fusion, calibration and the temporal tracker

Raw logits go through temperature scaling (`T=1.2`) to soften the softmax before anything else
happens to them. On top of that we apply a fixed per-class additive bias, fitted by coordinate
ascent on validation data to maximize macro-F1 (`scripts/tune_logit_bias.py`). This exists because
training with both class-balanced sampling *and* inverse-frequency loss weighting double-compensates
for imbalance, which pushes the raw network toward over-predicting rare classes; the bias corrects
that at inference time without retraining. We checked that the bias is fit only on validation by
refitting it from scratch and confirming it reproduces the stored vector exactly, and separately
confirmed no validation game appears in any test or holdout set the bias is later evaluated on.

`HybridFusionEngine` (`src/tracking/fusion.py`) blends the calibrated neural probabilities with the
rule engine's normalized scores for the *same side to move*, at a fixed 70/30 weight. If the top
hybrid score is below 0.40, or the top two scores are within 0.10 of each other, the app shows
`NO_PLAN` rather than a low-confidence guess. This abstention is a deliberate design choice, not a
failure mode.

`TemporalPlanTracker` (`src/tracking/state_tracker.py`) then smooths the per-ply hybrid output
across a game: a plan needs 2 consecutive plies of qualifying evidence to activate or switch, and
decays back to `NO_PLAN` after 3 consecutive ambiguous plies. Without this, the displayed plan can
flip every move on noisy positions, which is not useful for a learning tool.

---

## 5. System Architecture

![MindCheck end-to-end pipeline, training and inference](docs/figures/pipeline_diagram.svg)

### 5.1 Walking through it

The top half is training, which happens once, offline, before the app ever runs. A raw game goes
into `StreamingPGNParser`, which throws out anything broken (illegal moves, too short, the wrong
chess variant). From there the parsed game splits into two paths that don't feed each other, which
is worth being explicit about because an earlier draft of this diagram drew it wrong: `extract_windows()`
packages up to 8 recent boards per ply for `ChessTensorEncoder` to turn into the `(112, 8, 8)`
tensor, while `RetrospectiveWeakLabeler` separately replays the same game on its own to decide what
each position's label should be. The labeler does this by asking `SymbolicRuleEngine` for both
colours' plan scores at the current ply and the next eight, averaging them, and keeping whichever
colour was actually to move at that ply. Both paths converge into training: the tensor as input,
the label as target.

The bottom half is what actually runs when someone uses the app. Board history goes through the
same encoder, then into the ensemble of three `DeployableModel` instances (Section 9), whose
averaged output goes through temperature scaling and softmax. Separately, and this is the second
thing we want to call out explicitly, `SymbolicRuleEngine` runs again here, but on live board history
with no look-ahead at all, scoring only the side to move, because there's no future to look ahead
to in a position someone is looking at right now. `HybridFusionEngine` blends the two (70% network,
30% rule) and abstains to `NO_PLAN` if neither is confident. `TemporalPlanTracker` then smooths the
result across moves so it doesn't flicker, `DeterministicExplanationGenerator` writes the sentence
shown under each move from verified facts only, and the Streamlit UI is where all of it is actually
displayed. The dashed arrow in the middle is just the trained weights from the top half loading into
the three models in the bottom half; both halves use the same network architecture.

The point of drawing it this way is the two paths into fusion: the rule engine appears twice, once
feeding the weak labeler during training (with look-ahead) and once feeding live inference (without
look-ahead, same-ply only). Those are genuinely different computations even though they share the
same underlying engine, and the label-perspective bug in Section 7 came from the training side of
this diagram scoring something the live side never scores that way.

---

## 6. Implementation and the Streamlit App

Python 3.11, PyTorch, python-chess, Streamlit, scikit-learn for metrics, optional Stockfish via
`src/utils/stockfish_client.py` (the app works without it; it's only needed for engine evaluation,
move grading, accuracy percentages and playing against the computer; everything else, including
the plan model, runs without it).

The app has four modes. **Review** loads a sample game, an uploaded PGN, or pasted PGN text, steps
through it move by move, and shows the model's plan for the side to move alongside move-quality
grades and Stockfish's best line (when available). **Play** lets you play against Stockfish or a
second player on the same device, with a live evaluation bar and "your plan" readout. **Guess the
move** turns the dataset into a quiz: guess each master move before seeing it. **About** shows the
taxonomy, which model files are present, and the model's measured metrics pulled live from the
saved JSON files rather than hardcoded into the page.

A few implementation details that mattered in practice: `DeployableModel` always receives the full
`(B, 112, 8, 8)` spec tensor and slices internally, so every variant (1-ply, 4-ply, 8-ply) shares
one encoding path; there's no separate "short history" encoder that could drift out of sync with
the long one. The model selector (`ModelSpec` / `MODEL_SPECS` in `src/ui/inference_runner.py`) lists
every model variant we have, including the legacy pre-fix model, and reports a missing checkpoint
as "unavailable" in the UI rather than silently falling back to the rule engine. This is a hard
rule in the project (`CLAUDE.md`), not just a nice-to-have, because a rule-only fallback dressed up
as a neural prediction would misrepresent what actually generated the output.

---

## 7. The Label-Perspective Bug

This is the part of the project that took the most time and is, honestly, the most instructive
part to write about, because it's a bug that didn't show up as a crash or a test failure. It
showed up as a model that trained fine, evaluated fine against its own labels, and was just
answering a slightly different question than the one we thought we were asking.

### 7.1 What was wrong

`SymbolicRuleEngine.evaluate_window()` scores each of the five plans for **both colours** and keeps
whichever score is higher. This is documented in the engine's own docstring as intentional,
because the six plan classes don't encode which side is acting, and the top-level classifier's job
is just "what's the dominant plan on this board, from either side." The weak labeler
(`RetrospectiveWeakLabeler.label_game`) called exactly this method when generating training labels:

```python
per_ply_scores[t] = self.engine.evaluate_window(boards[lo : t + 1]).all_scores
```

The model's input tensor, though, is always encoded from the *side to move's* perspective
(Section 3.2). So roughly half the time (we measured this on a 900-game sample of training
games: 24.4% of all labels changed when we fixed it, and specifically for plan classes, not
`NO_PLAN`, 47-54% of labels stayed the same while most of the rest became `NO_PLAN`), the label
the model was being trained to predict described the *opponent's* plan rather than the position it
was actually looking at. The live app's inference path never had this problem, because
`InferenceEngine.run_ply` calls `evaluate_for_side(board_history, color)` with the actual side to
move, not `evaluate_window`. So the bug was specifically in how training labels were generated, not
in the deployed inference code, which is part of why it didn't surface as an obvious crash; the
app behaved consistently, just against a slightly wrong target.

We found this by auditing the project rather than by a test failing, which bothers us a little.
It's the kind of thing a unit test checking "does a mirrored position with only the opponent having
a plan get labeled `NO_PLAN` for the side to move" would have caught immediately, and we didn't have
that test until after the audit found the problem.

### 7.2 A second, related bug

While fixing the first one we found that the pawn-chain rule's `_pawn_chains` fact extractor picked
a single base and a single apex pawn per chain by sorting on rank, but a chain can have two pawns
sharing the rearmost rank (for example a c3/e3/d4 structure has two base pawns, not one). The
undermining rule only checked the one it happened to pick, so the same chain, mirrored to the other
colour, could score 1.0 one way and 0.0 the other. We confirmed this directly on a test position
before fixing it, and fixed it by checking every pawn on the chain's rearmost and front-most rank,
not just one.

### 7.3 The fix

Labels now score **one fixed colour (the side to move at the labeled ply) across the entire
8-ply look-ahead**, rather than re-evaluating "whichever side looks stronger" at every ply in the
window. We also split `NO_PLAN` into two recorded sub-statuses, `quiet` (no plan reaches the
activation threshold) and `tie` (a plan reaches threshold but doesn't lead by the required margin),
because these had previously been collapsed into one label and they're not the same kind of
uncertainty: a tie is always discarded by the training-data confidence filter (its confidence is
capped at `1 − best`, which can never clear the 0.55 cutoff), so every tie in the dataset was
silently being treated as a confident quiet position.

We wrote 46 tests for this fix (`tests/test_label_perspective.py`) covering: White to move gets
White's plan and not Black's; the mirror case; a position where only the opponent has a plan comes
out `NO_PLAN`; the labeled colour stays fixed through the whole look-ahead even as the actual side
to move alternates ply by ply; the two-base and two-apex pawn-chain cases; and that future moves
affect the *label* but never the *tensor* (two games sharing an identical prefix but diverging
afterward produce byte-identical model inputs for every shared ply). We ran the same 46 tests
against the pre-fix code to confirm they'd have caught the bug; 45 of them failed, and the one that
didn't was a dependency test unrelated to the perspective logic.

---

## 8. Retraining on Corrected Labels (v3)

We pre-registered the retraining plan before training anything (`docs/V3_PROTOCOL.md`), because we'd
already caught ourselves wanting to tune after seeing results once, and writing the rules down first
is the only real defense against that.

Four variants were screened at seed 42 on validation data: the corrected-label baseline design
(`S1_stm_base`), the same thing without the inverse-frequency loss weighting
(`S2_stm_no_class_weights`), the same thing with tied windows excluded from training
(`S3_stm_no_ties`), and an 8-board version of the baseline (`S4_stm_8ply`).

| Variant | Validation score | Train/val F1 gap | Train/val accuracy gap |
|---|---|---|---|
| S1 (base) | 0.5949 | 7.53 pts | 5.13 pts |
| S2 (no class weights) | 0.5962 | 1.17 pts | 1.03 pts |
| **S3 (ties excluded)** | **0.6063** | 3.87 pts | 3.72 pts |
| S4 (8 boards) | 0.5937 | 8.18 pts | 5.60 pts |

(*score* here is the primary metric we used throughout: fit the per-class bias on one half of
validation's games, score the other half, do it both ways, and average, so it's never evaluated
on the exact rows that fit its own calibration.)

S3 was the only variant to beat the baseline by our pre-registered margin (0.005), so it won the
screen, and we confirmed it across three seeds (42, 123, 999) alongside three seeds of the base
design and three seeds of a 1-ply-only baseline for comparison.

| | mean score | std | mean F1 gap | mean accuracy gap |
|---|---|---|---|---|
| S0 (1-ply) | 0.5719 | 0.0139 | 3.43 pts | 2.70 pts |
| S1 (base, 4-ply) | 0.6003 | 0.0048 | 4.17 pts | 2.87 pts |
| **S3 (ties excluded)** | **0.6025** | 0.0051 | 3.23 pts | 3.19 pts |

Across both designs the train/validation gap exceeded our pre-registered limit (3 points macro-F1,
2 points accuracy) on at least one seed, so our own overfitting gate (gate B) failed for both S1 and
S3. Gate C (seed stability, std of raw validation F1 ≤ 0.005) passed for S3 and failed for S1. S3
still won because it was the only design that cleared the "beats the baseline" bar, and the gap
measure doesn't change which design is better, only whether either is allowed to replace the shipped
model automatically.

We built a third holdout (6,000 games, 462,810 positions, starting past every raw game either of
the first two holdouts had scanned) and evaluated once:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always `NO_PLAN` | 73.4% | 14.1% |
| Original model, bias refitted on corrected labels | 65.0% | 41.8% |
| Rule engine, past moves only, 4-board window | 82.9% | 58.7% |
| Rule engine, past moves only, 8-board window | 80.8% | 58.8% |
| **S3, seed 42 (the v3 candidate)** | **82.0%** | **60.6%** |

v3 generalized well: the gap between its validation score and this fresh holdout was under 0.25
points for every seed. But it only beat the past-only rule engine by about 1.9 macro-F1 points, and
it was still behind the rules on raw accuracy. v3 was saved as `mindcheck_v3_candidate.*` and not
shipped automatically, pending the question of whether a margin that size over a hand-written
baseline was worth retraining the deployed model for.

---

## 9. More Data and an Ensemble (v4)

We had two cheap ideas left to try before the deadline: more training games, and averaging multiple
seeds instead of picking one. Both are pre-registered in `docs/V4_PROTOCOL.md` before any v4 model
existed.

### 9.1 Building the extra data without touching the test set

Every existing dataset build (the 80k cache and the three holdouts) only ever scans a specific,
recorded prefix of the archive. We wrote a new builder (`scripts/build_extra_train.py`) that starts
scanning *after* that entire prefix, a provably disjoint region, labels every valid game it finds
with the corrected labeler, and writes everything as training data only. It added 30,015 games and
890,021 windows (53.7% more games than the original 55,866-game training split), which we then
concatenated with the existing training cache (`scripts/combine_train_v4.py`) into 2,548,840
combined training windows before balancing; validation was left completely untouched so v4's
numbers stay directly comparable to v3's.

### 9.2 Three bugs in one night

Worth being honest about, since the brief specifically asked for actual problems rather than a
sanitized version of events:

**A game-ID collision.** `default_game_id()` falls back to `White_Black_Date_Round` when a PGN has
no `Site` header, and that fallback isn't guaranteed unique: two different games can land on the
same ID. The new builder assigned each worker's result a window ID inside the worker process, with
no way to know if another worker had already produced the same ID, so two unrelated games could
produce colliding window IDs and fail the uniqueness check the builder runs on itself. Fixed by
deferring ID assignment to the single process that aggregates every worker's output, appending `~2`,
`~3` on a repeated base ID, the same pattern the original dataset builder already used, which we
should have reused from the start instead of reimplementing a simpler version of it.

**An out-of-memory crash combining the datasets.** `combine_train_v4.py`'s first version loaded both
source tensor arrays fully with `np.load` and concatenated them in memory. The base array alone is
roughly 11.9 GB and the extra one 5.94 GB, well past what the machine had free. We rewrote it to
memory-map both sources and stream the concatenation into the output file in blocks.

**A boundary bug in that fix.** The streaming version's first attempt computed each block's
destination slice as `out[offset+lo : offset+lo+block]`, but slicing only clamps against the full
combined array's length, not the current source's own length, so a block size larger than a short
source would let the write spill past that source's end into the region meant for the other one. We
caught this with a test before it corrupted anything (`stream_concat` against a plain
`np.concatenate` reference across several block sizes, including one smaller than either source) and
fixed it by bounding each slice to the source's own remaining length explicitly.

All three were caught by tests we wrote specifically because each bug happened, not tests we'd
written in advance, which is a fair description of how most debugging on this project actually
went.

### 9.3 Results

We retrained the winning v3 design (ties excluded) on the combined dataset, three seeds, plus an
ensemble that simply averages the three seeds' already-bias-adjusted logits before taking the
argmax — no new tuning step, just the mean.

| Seed | Validation score | F1 gap | Accuracy gap | Best epoch |
|---|---|---|---|---|
| 42 | 0.6117 | 2.56 pts | 2.87 pts | 6 of 9 |
| 123 | 0.6069 | 2.14 pts | 2.82 pts | 3 of 6 |
| 999 | 0.6091 | **5.91 pts** | **5.17 pts** | 14 of 16 |

Mean score 0.6092, barely above v3's 0.6063, not enough to count as an improvement on its own by
our 0.005 margin. The ensemble scored 0.6210 on the same validation split, which does clear it.

We built a fourth holdout (6,000 games, **467,326 positions**, again starting past everything every
earlier build had scanned) and scored everything on it once:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always `NO_PLAN` | 73.4% | 14.1% |
| Original model, refitted | 65.2% | 41.7% |
| Rule engine, 4-board window | 83.1% | 58.7% |
| v3 candidate | 82.0% | 60.6% |
| v4, seed 42 | 82.2% | 61.2% |
| v4, seed 123 | 82.0% | 60.8% |
| v4, seed 999 | 82.1% | 60.9% |
| **v4 ensemble** | **82.9%** | **62.1%** |

95% game-cluster bootstrap intervals, in macro-F1 points, ensemble minus the comparison:

| Comparison | Interval |
|---|---|
| vs. the rule engine | +3.07 to +3.70 |
| vs. v3 candidate | +14.63 to +15.26 |
| vs. the original model, refitted | +20.08 to +20.83 |

Per-class, ensemble, adjusted output, on this holdout:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `K_STORM` | 58.8% | 59.4% | 59.1% | 21,707 |
| `Q_EXP` | 66.9% | 65.0% | 65.9% | 35,339 |
| `OUTPOST` | 68.8% | 84.1% | 75.7% | 49,140 |
| `ROOK_FILE` | 60.8% | 54.0% | 57.2% | 15,283 |
| `CHAIN_UNDERMINE` | 25.3% | 26.4% | 25.8% | 2,694 |
| `NO_PLAN` | 90.1% | 87.8% | 88.9% | 343,163 |

Confusion matrix (rows true, columns predicted, same order as above):

```
K_STORM   [12898,   171,    562,    95,   113,  7868]
Q_EXP     [  135, 22973,   1033,   190,   128, 10880]
OUTPOST   [  342,   625,  41313,   259,    51,  6550]
ROOK_FILE [  163,   258,    480,  8250,    13,  6119]
CHAIN     [   99,    85,     70,     9,   711,  1720]
NO_PLAN   [ 8317, 10250,  16625,  4767,  1794, 301410]
```

Gates: A (beats the refitted original model) passed. B (every seed's train/validation gap within
limits) failed: seed 999 alone missed both thresholds by a wide margin. C (seed std of raw
validation F1 ≤ 0.005) failed, narrowly (std ≈ 0.0055). D (validation-to-new-game gap ≤ 0.02 for
every seed) passed comfortably; the largest gap across all three seeds was 0.0024. E (the ensemble
beats the refitted original model on new games by the required margin) passed.

### 9.4 Adopting it anyway

We want to explain this decision rather than just state it. Gates B and C exist to catch models
that look good on paper but won't hold up, and by that measure v4 should be suspect: seed 999 in
particular shows a real difference between how well it fits its exact training rows versus held-out
rows from the same split. But gate D measures something more directly relevant: how well does the
validation score predict performance on games the model has genuinely never seen, built from a part
of the archive nothing else has touched? And by that measure, even seed 999, the one gate B flags
hardest, generalizes almost perfectly (a gap of 0.012 percentage points). The overfitting gate B is
detecting is real, but it's overfitting to specific training rows, and it isn't costing the model
anything on the only test that actually matters once the model is deployed, which is unseen
positions.

We adopted the three-seed ensemble as the app's default model (`DEFAULT_MODEL_KEY = "hybrid_v4"` in
`src/ui/inference_runner.py`), with the original model kept selectable under a "legacy" label for
comparison, and the override disclosed on the About page rather than silently applied. We verified
the exported checkpoint files reproduce the reported result exactly: 82.93% accuracy, 62.10%
macro-F1 recomputed independently from the saved `.pt` files against the saved labels, against a
reported 82.9%/62.1%, before wiring them into the app, which matters because an export bug that
silently used the wrong weights would be exactly the kind of thing that looks fine in a demo and is
wrong in a way nobody would notice without checking.

---

## 10. Error Analysis

### 10.1 `CHAIN_UNDERMINE` is still weak, and we think we know why

25.8% F1 is the worst of the six classes by a wide margin, even after everything in Section 9. Three
things seem to be going on, and none of them look like something more training data on its own
fixes:

First, it's rare (under 1% of positions even before any filtering), so a small absolute number of
false positives swamps precision. Second, the label genuinely overlaps with `Q_EXP` and `K_STORM`:
a pawn lever against a chain is also a flank pawn push, and the rule engine's own scores for these
three classes aren't cleanly separable on a lot of positions. Third, and this is the one we actually
measured directly: on a sample of corrected validation labels, 57.1% of `CHAIN_UNDERMINE` windows
have zero rule-engine evidence for that class in the 8-board window the *labeler* sees, and that
rises to 69.1% when restricted to the 4-board window the *deployed model* actually sees. That's a
genuine ceiling: if more than two-thirds of the positive examples don't contain the evidence for
their own label within the input the model is given, no amount of additional training data fixes
that; the information the model would need simply isn't there yet when the label says it should
already be recognized.

We tried giving the training process more `CHAIN_UNDERMINE` examples earlier in this project
(variant `F_allpos` in the v2 line, documented in `docs/V2_RESULTS.md`), and it didn't help: F1 was
essentially unchanged while the overfitting gap on that class roughly doubled. Oversampling a rare
class that already suffers from invisible evidence just teaches the model to memorize the specific
training examples more exactly, not to generalize better.

### 10.2 Where the ensemble's mistakes actually go

Looking at the confusion matrix in Section 9.3, the single largest error cell by far is true
`NO_PLAN` predicted as something else (26,916 of 343,163, about 8%), and conversely, true plan
positions predicted `NO_PLAN` are also the dominant error for every plan class (7,868 for `K_STORM`,
10,880 for `Q_EXP`, 6,550 for `OUTPOST`, 6,119 for `ROOK_FILE`, 1,720 for `CHAIN_UNDERMINE`). In
other words, the model's confusion is concentrated on the boundary between "a plan is happening" and
"nothing in particular is happening" rather than between two specific plans, which matches our
intuition that this boundary is inherently fuzzier than, say, telling a kingside storm apart from a
queenside expansion.

---

## 11. Evaluation Methodology, Honestly Stated

Every number in Sections 8 and 9 measures agreement with the rule engine's own labels, evaluated on
games the model never trained on. It does **not** measure agreement with human judgement of
strategic plans, and we want to be direct about why: the project's human-annotation benchmark
(`data/annotations/raw_annotations_member1.csv` and `member2.csv`) is not currently valid as an
independent evaluation. The commit that produced one of the two sheets (`6b8e189`) states it was
"labelled with heuristic chess classifier," and the labeling tool used for both sheets displayed the
game result and allowed browsing the full move list, which the double-blind, history-only protocol
specified in `docs/07_INDEPENDENT_EVALUATION_PROTOCOL.md` explicitly prohibits. We have not
recomputed or reported Cohen's kappa from these sheets for that reason, and we flag this as the main
open item for the final submission rather than paper over it: the benchmark needs to be redone by
both of us independently, blind, without any automated assistance, or the human-evaluation claim
needs to be dropped from the report entirely.

Separately, we checked that the rule engine itself is a meaningful thing to compare against, not a
trivially weak baseline. It sees the same past-only information the model does (when scored
`evaluate_for_side` rather than the either-colour `evaluate_window`), and as the tables in Sections
8 and 9 show, it's a genuinely strong classifier on its own. The honest framing of this project's
result is "a CNN trained on rule-generated labels learns to approximate those rules a bit better
than the rules approximate themselves," which is a real but modest result, not "a neural network
that understands chess strategy."

---

## 12. Testing

We treat the test suite as the thing that actually tells us whether a change works, not a formality
run after the fact. It covers, among other things: PGN parsing against malformed input (empty files,
random text, binary garbage, Chess960 headers, an injected `<script>` tag to check the UI escapes
player names); the rule engine against hand-constructed FEN fixtures for every predicate; dataset
splitting and leakage on synthetic game sets; the label-perspective fix (Section 7.3); the inference
ensemble against manually-averaged reference outputs; a missing-checkpoint case and a corrupted-
checkpoint case, both of which must surface a clear error rather than silently falling back to the
rule engine; special chess rules inside the Play mode (castling, en passant, under-promotion,
checkmate, stalemate); a full 300-ply game to check the pipeline doesn't degrade on an unusually
long input; and a full game played out against Stockfish end to end.

We also measured, rather than assumed, inference latency on CPU with no GPU and no Stockfish: median
4.4 ms per ply, 95th percentile 6.8 ms, over 87 timed positions from a real sample game. ONNX export
parity was checked against the PyTorch model directly: maximum absolute difference 3.1x10^-6 across
512 positions, with 100% argmax agreement.

One install-environment bug is worth mentioning because it's the kind of thing that only shows up
on a machine that isn't the one you developed on: a fresh virtual environment pulled in PyArrow
26.0.1 by default, which requires NumPy 2.0, while the project pins NumPy below 2.0 for an unrelated
reason. The result was that the custom Streamlit chessboard component failed to load on a clean
install even though every test passed on the development machine, because the development machine
already had an older, compatible PyArrow installed from before the newer release existed. We pinned
`pyarrow==25.0.1` explicitly and verified a genuinely fresh virtual environment, with none of the
project's own packages pre-installed, passes the full suite (657 tests at the time, now more).

---

## 13. Limitations

We've tried to state these throughout rather than collect them only here, but to be explicit:

- All quantitative results measure agreement with rule-generated weak labels. The human-annotation
  benchmark that would measure agreement with actual chess judgement is not currently valid
  (Section 11).
- All training and evaluation data comes from Lichess games between 2200+-rated players. We have no
  evidence about how the model behaves on club-level, beginner, or over-the-board games, where the
  kind of strategic play these classes describe may look noisier or less committed.
- `CHAIN_UNDERMINE` recognition is weak and, based on our investigation in Section 10.1, is limited
  by how much evidence for it actually falls inside the model's 4-board input window, not primarily
  by data volume.
- The deployed model failed our own preset per-seed overfitting consistency check. We adopted it
  anyway for the reasons given in Section 9.4, and we think that reasoning holds up, but it's a
  judgement call we made rather than a check that simply passed.
- The rule engine remains a close competitor to the trained network on raw accuracy (though not on
  macro-F1 or balanced accuracy), which limits how strongly we can claim the neural network adds
  value over hand-written rules for this specific task.
- Running three models per prediction instead of one costs roughly three times the single-model
  inference time; at single-digit milliseconds per model on CPU this is not a practical problem for
  the app, but we haven't separately timed the ensemble end to end.

---

## 14. Future Work

If we had more time, the most promising direction is the valid human-annotation benchmark we don't
currently have. Without it, we genuinely don't know whether the 25% boundary in the problem is
"the model is bad at this" or "the rule-generated label itself is questionable on these positions,"
and only independent human judgement separates those two explanations. Beyond that: testing on games
from a broader skill range than 2200+, trying a head that preserves some spatial information instead
of collapsing everything through global average pooling before the final classifier, and treating the
fusion weight and abstention thresholds as something to tune on validation data rather than fixed
constants we chose up front.

---

## 15. Conclusion

MindCheck recognizes five strategic chess plans (plus a null class) from recent move history using
a small residual CNN, blended with a symbolic rule engine and smoothed over time, deployed as a
Streamlit application with four distinct modes. Over the course of the project we found and fixed a
genuine bug in how training labels were generated, one that didn't crash anything but just quietly
trained the model to answer a slightly wrong question, and used that fix as the basis for two
further rounds of retraining, ending with a three-seed ensemble that clearly outperforms both the
original model and a hand-written rule baseline on data none of them trained on. We adopted that
ensemble despite it failing one of our own pre-registered checks, because the evidence for why it
still generalizes well held up under scrutiny, and we think that's a more honest way to make the
decision than either rigidly following a threshold we set before we understood what it was actually
measuring, or quietly ignoring that it failed at all.
