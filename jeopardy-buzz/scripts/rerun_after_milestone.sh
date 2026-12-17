#!/usr/bin/env bash
# Partial rerun for the final report. Reuses the trained Qwen, its graded answers and R-Tuning from the Dec 11 run
# and redoes only what changed: hidden states at all three reading spots, the layer sweep, the buzz heads,
# the self-rated confidence baseline, and the tables. Then, as the last stage, it teaches a copy of Qwen to say its own
# confidence. All main results are saved before that stage starts.
#
#   bash scripts/rerun_after_milestone.sh 2>&1 | tee pipeline_log_v2.txt
#
# New results go to results_v2/, so results/ from Dec 11 stays as it is. Safe to run again after a crash.
# If runs/ is gone, the same command does the full run instead (about 1.5 hours on an L4 last time).
set -euo pipefail
cd "$(dirname "$0")/.."
export WORK=${WORK:-runs}
OLD=${OLD_RESULTS:-results}
export RESULTS=${RESULTS:-results_v2}
if [[ "$RESULTS" == "$OLD" ]]; then echo "RESULTS must differ from $OLD, or the Dec 11 results get overwritten"; exit 1; fi

echo "What can be reused:"
for f in answer_model/train_args.json answer_model/graded/dev.jsonl answer_model/graded/test.jsonl \
         answer_model/graded/train_b.jsonl rtuning/graded/test.jsonl; do
  if [[ -f $WORK/$f ]]; then echo "  found    $WORK/$f"; else echo "  MISSING  $WORK/$f (will be redone)"; fi
done
# Graded answers belong to one trained model. Never mix old answers with a freshly trained one.
AM="$WORK/answer_model"

if [[ -d "$AM/graded" ]]; then
  if [[ ! -f "$AM/train_args.json" ||
        ! -f "$AM/adapter_config.json" ||
        ! -f "$AM/adapter_model.safetensors" ]]; then
    echo "The original Qwen checkpoint is incomplete."
    echo "Restore the trained adapter before reusing graded answers."
    exit 1
  fi
fi

mkdir -p "$RESULTS/preds"

# Keep going if the last stage fails, so the zip with the main results is always made.
STATUS=0
bash scripts/run_pipeline.sh || STATUS=$?

# Everything needed for the report, plus the trained adapter so it is not lost when the VM is deleted.
python - "$RESULTS" "$WORK" <<'PY'
import sys, zipfile
from pathlib import Path
res, work = map(Path, sys.argv[1:])
files = [p for p in res.rglob("*") if p.is_file()] + [work / "data/stats.json"]
files += list(work.glob("answer_model/graded/*.jsonl")) + list(work.glob("rtuning/graded/*.jsonl"))
for d in work.glob("say_*"):
    files += list(d.glob("graded/*.jsonl"))

    files += [
        d / "data_stats.json",
        d / "dev.jsonl"
    ]

    files += [
        p for p in (d / "model").rglob("*")
        if p.is_file()
    ]

# Preserve the trained R-Tuning model.
files += [
    p for p in (work / "rtuning/model").rglob("*")
    if p.is_file()
]
files += [p for p in (work / "answer_model").glob("*") if p.is_file()] + [work / "answer_model/feats_spots/best_layer.json"]
with zipfile.ZipFile("final_outputs_v2.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        if p.exists():
            z.write(p)
print("wrote final_outputs_v2.zip: download it (and pipeline_log_v2.txt) BEFORE stopping the VM")
PY
if [[ $STATUS -ne 0 ]]; then
  echo "!! The run stopped early (exit $STATUS). The zip has everything finished so far. Send the last 30 lines of the log,"
  echo "!! or just run the same command again: finished stages are skipped."
  exit $STATUS
fi
