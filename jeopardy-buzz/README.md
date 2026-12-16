# Can a Small Language Model Learn When to Buzz?

COMS 4705 final project code: training a small LM to decide whether to **answer or pass** on
*Jeopardy!* clues, scored with Jeopardy!'s own rule (+v if right, −v if wrong, 0 if you pass).

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # unit tests (grader, data, metrics, loss): no GPU needed
bash scripts/run_pipeline.sh toy          # full pipeline on fake data with a tiny random model (CPU, ~15 min)
```

Real run on a GPU (the Kaggle CSV is already in `data/raw/`):

```bash
bash scripts/run_pipeline.sh       # milestone-sized data by default; DATA_ARGS="" uses everything
```

**For the final report, follow `RUNBOOK.md`**: tests first, then the same script on a Google Cloud L4 VM (inside
`tmux`), or `colab_full_run.ipynb` as a fallback (it keeps every output on Google Drive, so a disconnect loses nothing). Every stage skips itself when its output already
exists, so a crashed run resumes where it stopped. Results land in `results/` (`main_table.md`, `penalty_table.md`,
`bootstrap.md`, `layer_sweep.md`, `breakdown_*.md`, `risk_coverage.png`, `layer_sweep.png`, `confident_wrong_*.csv`).

## What changed after the milestone (merged pipeline)

The milestone numbers came from a separate one-notebook pipeline. This code base merges the two:

* **Kept from this repo:** the revised grader (tight typo rule, contained-answer rule, light stemming) and its
  hand-check script, correct dtype handling on T4 GPUs, per-clue prediction files for every method, R-Tuning,
  the penalty sweep over λ ∈ {0.25, 0.5, 1, 2, 4}, breakdowns, and unit tests.
* **Added from the milestone pipeline:** the layer / token-position sweep (features are saved at layers
  7, 10, 14, 18, 21, 28; `jbuzz.layer_sweep` picks the best by dev AUROC and every buzz head uses it), and the
  sequence-probability baseline `logprob_sum` (the strongest untrained baseline in the milestone).
* **New:** paired bootstrap confidence intervals (`bootstrap.md`), buzz heads that also see the answer's token
  log-probs (`buzz_es_lp`, `abl_bce_lp`), R-Tuning checkpoint selection on a relabeled dev set (it used to select on
  gold answers, which rewards never passing), better category keyword lists (40% "other" instead of 50%), and a
  Drive-persistent Colab notebook.
* **Differences from the milestone write-up** (describe these in the final report): the prompt ends in
  `Response:`; the buzz head uses GELU with dropout on its input, gets the clue value as a one-hot vector, and
  early-stops with patience 5 (BCE heads on dev log-likelihood); labels come from the revised grader, so accuracy
  and Coryat will shift from the milestone.

## Mini run on free Colab

`colab_mini_run.ipynb` runs every step on a small slice of the real data (3k + 4k training clues, ~800 test)
on a free T4 GPU in about 30–45 minutes, and shows the model's answers along the way.
Upload `../jeopardy-buzz.zip` to `My Drive/nlp_final/`, open the notebook in Colab, pick a T4 runtime, then Run all.

## Pipeline

| Stage | Module | Output |
|---|---|---|
| 1. Clean + split (drop media, set aside Final J!, drop Daily Double wagers, normalize values by board row, split by episode 90/5/5, then Train-A / Train-B) | `jbuzz/data.py` | `runs/data/*.jsonl` |
| 2. Answer model: our own LoRA training loop on Train-A | `jbuzz/train_sft.py` | `runs/answer_model/` |
| 3. Greedy answers + grading → correctness labels c on Train-B, dev, test | `jbuzz/generate.py`, `jbuzz/grader.py` | `runs/answer_model/graded/` |
| 4. Hidden states at several layers (before and after answering) + answer log-probs | `jbuzz/features.py` | `runs/answer_model/feats*/` |
| 4b. Layer / position sweep: BCE probe per (layer, position), best by dev AUROC | `jbuzz/layer_sweep.py` | `results/layer_sweep.*`, `feats/best_layer.json` |
| 5. Untrained baselines: always / never / oracle / token-prob threshold / verbalized confidence | `jbuzz/baselines.py`, `jbuzz/verbalized.py` | `results/preds/` |
| 6. Buzz heads: our expected-score loss + ablations | `jbuzz/buzz.py` | `results/preds/` |
| 7. R-Tuning: relabel Train-B wrong answers as PASS, continue LoRA training | `jbuzz/baselines.py`, `jbuzz/train_sft.py` | `results/preds/rtuning.jsonl` |
| 8. Tables, breakdowns, paired bootstrap, plots | `jbuzz/evaluate.py` | `results/` |

Scoring is reported in post-2001 dollars per clue (Coryat). The normalized value is
`v = board_row × (1 for Jeopardy!, 2 for Double Jeopardy!)`, so a $200 clue is v=1 and a $2,000 clue is v=10.

## Methods written to `results/preds/`

| Name | What it is | Decision rule |
|---|---|---|
| `oracle` | buzz only when correct | upper bound |
| `never_buzz` | always pass, scores exactly $0 | **the bar to beat** when accuracy < 50% |
| `always_buzz` | the plain-accuracy model Kalai et al. criticize | — |
| `logprob_sum` | sequence probability of the answer, exp(sum of token log-probs) | threshold tuned on dev |
| `logprob_mean`, `logprob_first` | exp(mean / first-token log-prob) of the answer | threshold tuned on dev |
| `verbalized` | Qwen2.5-1.5B-Instruct asked for a 0–100 confidence | threshold tuned on dev |
| `rtuning` | R-Tuning reimplementation (answer or PASS) | its own output |
| `buzz_es` | **our method**: buzz head, loss −v·b·(c − λ(1−c)) (λ=1 is the proposal's −v·b·(2c−1)) | b > 0.5, one head per λ |
| `abl_bce` | ablation (i): BCE on c | p > λ/(1+λ) |
| `abl_bce_devtuned` | same head, dev-tuned threshold | tuned |
| `abl_wbce` | value-weighted BCE (smooth version of value weighting) | p > λ/(1+λ) |
| `abl_es_noweight` | ablation (ii): no value weighting | b > 0.5 |
| `abl_es_nometa` | ablation (iii): no category/value (clue-only prompt features, no value input) | b > 0.5 |
| `abl_es_prompt_only` | features from *before* the model answers | b > 0.5 |
| `buzz_es_lamcond` | stretch goal: one head conditioned on penalty λ | b > 0.5 |
| `buzz_es_lp`, `abl_bce_lp` | same as `buzz_es` / `abl_bce`, plus the answer's token log-prob statistics as inputs | as above |

All buzz heads read the layer and token position chosen by the layer sweep (`--layer best --features best`),
except `abl_es_prompt_only`, which uses the best layer at the end of the prompt.

Every file has one row per (test clue, λ) for λ ∈ {0.25, 0.5, 1, 2, 4}, so `penalty_table.md`
shows whether each method buzzes less as wrong answers get more expensive.

## Things to know before you trust the numbers

1. **Check the grader first.** `python scripts/hand_check.py sample --graded runs/answer_model/graded/dev.jsonl`
   writes 200 stratified rows; fill `human_correct`, then run `... score --csv hand_check.csv`. Quote the
   agreement and false-negative rate in the paper. Fuzzy matching is deliberately tight (edit distance
   ≤1 for answers up to 10 characters), because a similarity-ratio rule accepted "Austria" for "Australia".
   `--allow_surname` (accept "Hemingway" for "Ernest Hemingway") is off by default; try it and hand-check.
2. **Why the custom loss may tie with BCE (say this in the paper).** With symmetric ±v scoring, the best
   decision is "buzz iff P(correct) > 0.5", whatever v is. A calibrated BCE head plus that threshold is
   already Bayes-optimal, and the expected-score loss is linear in b (not a proper scoring rule), so it pushes b to 0/1
   and b is not a calibrated probability (read its ECE with care). The penalty sweep (λ ≠ 1) is where
   penalty-aware training and analytic thresholds can actually differ.
3. **Never-buzz is the real baseline.** A 1.5B model likely answers 15–30% of clues correctly, so
   always-buzz is far below $0.
4. **R-Tuning retrains the answer model**, so it changes accuracy as well as abstention. Compare precision
   and coverage, not just Coryat. It also can't adapt to λ.
5. **Ablation (iii)** keeps the same answers and labels, and re-extracts features with a clue-only prompt.
   That isolates the buzz head's input, but the answer model was trained with metadata, so there is a small
   distribution shift. Mention it.
6. **Daily Doubles** whose wager equals a legal board value can't be detected from the dataset and stay in.
7. `jbuzz/categories.py` groups categories with keywords (about 40% of clues stay "other": Jeopardy! has tens of
   thousands of category names). Run `python -m jbuzz.categories runs/data/test.jsonl` to audit it.
8. `bootstrap.md` gives paired 95% confidence intervals. Only call a difference real if its interval excludes 0.

## Compute (Qwen2.5-1.5B)

With the default milestone-sized data (20K Train-A, 30K Train-B, about 5K dev and test), a full run takes roughly
3–5 hours on an L4 or A100 and 7–10 hours on a T4 (resumable across sessions). R-Tuning is the single most expensive
stage (`SKIP_RTUNING=1` skips it). Buzz heads train on cached features in minutes, so all seeds and ablations are cheap.
`DATA_ARGS=""` uses all clues (about 3× longer). Set `JBUZZ_DEVICE=cpu` to force CPU.

## Suggested split of work

* **Data + grader + answer model:** `data.py`, `grader.py`, `hand_check.py`, `train_sft.py`, `generate.py`
* **Buzz head + loss + R-Tuning:** `features.py`, `buzz.py`, R-Tuning commands in `baselines.py`
* **Baselines + evaluation + analysis:** `baselines.py simple`, `verbalized.py`, `metrics.py`, `evaluate.py`, `categories.py`
