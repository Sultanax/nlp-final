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
