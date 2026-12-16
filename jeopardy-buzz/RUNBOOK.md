# Runbook: final-report run and remaining tasks

This is everything needed to produce the final-report results. No code changes are needed.
Order: **0. tests → 1. request GPU credits → 2. run on Google Cloud** (Colab is only a fallback, section 2b).

## 0. Run the tests first (any laptop, no GPU, ~15 min)

```bash
unzip jeopardy-buzz.zip && cd jeopardy-buzz
pip install -r requirements.txt
python -m pytest -q tests          # 64 unit tests, about 1 minute; all should pass
bash scripts/run_pipeline.sh toy   # whole pipeline on fake data with a tiny random model, CPU, ~10 min
```

The toy run downloads the Qwen tokenizer from Hugging Face (a few MB), so it needs internet. It should end with
`done: see results_toy/`. Its numbers are meaningless (random model); it only proves every stage runs.

## 1. Request compute (course form)

* **GPU compute: yes.** Request **Google Cloud credits**, enough for about **25 GPU-hours on one NVIDIA L4**
  (or A100 40GB if offered). One full run is about 3–5 L4 hours; the rest covers a rerun and setup.
  An L4 VM (machine type `g2-standard-8`) costs on the order of $1 per hour on demand (check current pricing),
  plus a 100 GB disk.
* **Model API key: no.** Our proposal does not use LLMs as judges (the grader is rule-based and the verbalized-
  confidence baseline uses the open Qwen2.5-1.5B-Instruct model), so we don't qualify and don't need one.
* Suggested justification text:
  > We fine-tune Qwen2.5-1.5B with LoRA to answer Jeopardy! clues, then train small "buzz heads" on its hidden
  > states to decide when to abstain, and compare against an R-Tuning baseline that requires a second LoRA
  > fine-tune. One full pipeline run (fine-tuning on 20K clues, generating and extracting hidden states for about
  > 40K clues, R-Tuning, and evaluation) takes about 3–5 hours on a single L4 GPU. We request about 25 L4
  > GPU-hours to cover one full run plus a rerun.

## 2. Run on Google Cloud (recommended)

**Create the VM** (Google Cloud console, project with the course credits attached):

1. **GPU quota.** New projects often have a GPU quota of 0. Go to IAM & Admin → Quotas, search
   "GPUs (all regions)", and request 1. Approval can take minutes to a day, so do this first.
2. Compute Engine → VM instances → Create instance.
   * Region/zone: one that offers L4 GPUs (for example `us-central1`).
   * Machine: GPUs → **NVIDIA L4**, 1 GPU (machine type `g2-standard-8`).
   * Boot disk → Change → a **Deep Learning VM image with PyTorch + CUDA**, size **100 GB**.
3. Create, then click **SSH** to open a terminal in the browser. If it asks to install the NVIDIA driver, say yes.
   Check the GPU with `nvidia-smi`.

**Run the pipeline** (in the SSH window):

```bash
# upload jeopardy-buzz.zip with the SSH window's "Upload file" button (gear/upload icon), then:
unzip -q jeopardy-buzz.zip && cd jeopardy-buzz
pip install -r requirements.txt
python -m pytest -q tests                    # quick check on the VM too
tmux new -s run                              # keeps the run alive if the SSH window closes
bash scripts/run_pipeline.sh 2>&1 | tee pipeline_log.txt
```

* Detach from tmux with `Ctrl-b` then `d`; reattach later with `tmux attach -t run`. Closing the browser tab does
  not stop the run.
* If the run crashes or the VM restarts, run the same `bash scripts/run_pipeline.sh ...` command again: finished
  stages are skipped.
* `SKIP_RTUNING=1 bash scripts/run_pipeline.sh` finishes everything except R-Tuning first, if you want results sooner.

**Before shutting down** (the hand checks in section 4 need these files):

```bash
python scripts/hand_check.py sample --graded runs/answer_model/graded/dev.jsonl --n 200 --out results/hand_check.csv
zip -r final_outputs.zip results pipeline_log.txt runs/answer_model/graded runs/rtuning/graded runs/data/stats.json
```

Download `final_outputs.zip` with the SSH window's "Download file" button (path: `jeopardy-buzz/final_outputs.zip`)
and put it in our shared folder. Then **stop the VM** (VM instances → Stop) so it doesn't use up the credits;
delete it once the report is done.

## 2b. Fallback: Colab (only if the credits don't arrive in time)

1. Put `jeopardy-buzz.zip` (from the shared folder) in Google Drive at `My Drive/nlp_final/jeopardy-buzz.zip`.
   The zip already contains the data CSV.
2. Upload `colab_full_run.ipynb` (inside the zip) to Colab (File → Upload notebook).
3. Runtime → Change runtime type → **L4** or **A100** if available (Colab Pro), otherwise **T4**.
4. Runtime → Run all. Approve the Google Drive prompt.
5. If Colab disconnects or times out: reconnect and **Run all again**. Every stage skips itself if its output is
   already on Drive, so it continues where it stopped. The log is in `My Drive/nlp_final/results_final/pipeline_log.txt`.

Expected time: about 3–5 hours on an L4/A100, 7–10 hours on a T4 (spread over sessions). On Colab, results are in
`My Drive/nlp_final/results_final/` instead of `results/`.

### Sanity checks while it runs

| Where in the log | What you should see | If not |
|---|---|---|
| `== 3.` `graded ... accuracy=` | around 0.45–0.60 on dev/test | below 0.2 means fine-tuning failed; send the log |
| `== 5.` `best: layer ...` | a middle layer (the milestone found 18) at "end of response" | any answer is valid, just report it |
| `== 9.` `wrote ... R-Tuning examples (..% PASS)` | roughly 40–55% PASS | — |
| `== 9.` `R-Tuning: coverage=` | between 0.2 and 0.9 | 0.0 or 1.0 means it always passes / never passes; report it as a finding |
| `== 10.` tables printed | `main_table`, `bootstrap` | send the error message |

### If something breaks

* **CUDA out of memory** during stage 3/4/9: on the VM run `GEN_ARGS="--batch_size 32" bash scripts/run_pipeline.sh`
  (or 16); on Colab add a cell `os.environ["GEN_ARGS"] = "--batch_size 32"` before Run all.
* **Short on time for R-Tuning**: `SKIP_RTUNING=1` (VM) or `os.environ["SKIP_RTUNING"] = "1"` (Colab) finishes
  everything else first; run again without it later.
* **Need to redo one stage**: delete that stage's output folder in `runs/` (VM) or `My Drive/nlp_final/runs_final/`
  (Colab) and run again.

## 3. Results to collect for the report

All in `results/` on the VM (inside `final_outputs.zip`), or `My Drive/nlp_final/results_final/` on Colab:

| File | Use in the report |
|---|---|
| `main_table.md` | main results table (λ = 1): Coryat, coverage, precision, AUROC, ECE, AURC |
| `penalty_table.md` | Coryat at λ = 0.25 … 4 (answers the TA's λ question) |
| `bootstrap.md` | 95% confidence intervals; a difference only counts if its interval excludes 0 |
| `layer_sweep.md`, `layer_sweep.png` | layer / position sweep (TA feedback) |
| `risk_coverage.png` | accuracy–coverage figure (now includes the sequence-probability baseline) |
| `breakdown_category_type.md`, `breakdown_value.md`, `breakdown_era.md` | qualitative analysis section |
| `train_summaries/`, `pipeline_log.txt` | training details (epochs, dev scores, timings) |

## 4. Hand checks (no GPU, about 1.5 hours total)

1. **Grader check (most important, ~45 min).** Open `results/hand_check.csv` (made before shutting down the VM; on
   Colab, run the "Grader check" cells) in Google Sheets and fill `human_correct` with 1 (acceptable on Jeopardy!)
   or 0. Download it as CSV, then on any computer with the code: `python scripts/hand_check.py score --csv hand_check.csv`.
   Report agreement, false accepts and false rejects.
2. **Confident wrong answers (~30 min).** In `results/confident_wrong_abl_bce.csv` (and `..._logprob_sum.csv`),
   fill the last column for the top 50 rows with `near_miss` (plausible, related: Suriname for Brazil) or
   `made_up` (unrelated / invented). Report the split.
3. **Category audit (~15 min).** Look at `breakdown_category_type.md`. If a group looks odd, run
   `python -m jbuzz.categories runs/data/test.jsonl` (VM) to see which categories went where.

## 5. Things the final report must say (differences from the milestone)

* Labels come from the revised grader, so accuracy and Coryat differ from the milestone numbers.
* Prompt format ends in `Response:`; the buzz head uses GELU, input dropout 0.1, one-hot clue value, AdamW
  (lr 1e-3, weight decay 1e-2), up to 50 epochs with early stopping (patience 5).
* R-Tuning is an "R-Tuning-style" variant: wrong Train-B answers relabeled as PASS, LoRA training continued from
  the answer model, checkpoint chosen on a relabeled dev set.
* New baselines/variants: sequence probability (`logprob_sum`), buzz heads with log-prob inputs (`*_lp`),
  penalty-conditioned head (`buzz_es_lamcond`, the stretch goal).
