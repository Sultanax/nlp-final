#!/usr/bin/env bash
# End-to-end pipeline. Every stage is resumable: it skips itself if its output exists, so a crashed or
# disconnected run picks up where it stopped (an interrupted stage restarts from its beginning; outputs are
# written atomically, so a half-finished stage never counts as done). Delete a stage's output to re-run it.
#
#   bash scripts/run_pipeline.sh                 # real run on a GPU (milestone-sized data by default)
#   bash scripts/run_pipeline.sh toy             # tiny CPU smoke test with fake data and a random tiny model
#
# Useful overrides (environment variables):
#   RAW=data/raw/JEOPARDY_CSV.csv     Kaggle file (CSV or JSON)
#   WORK=runs  RESULTS=results         where intermediate files / final tables go (point these at Drive on Colab)
#   DATA_ARGS="--max_train_a 20000 --max_train_b 30000 --max_eval 5000"   data sizes ("" = use everything)
#   LAYERS="7,10,14,18,21,-1"          hidden-state layers saved for the layer sweep
#   SKIP_RTUNING=1                     skip R-Tuning (the most expensive stage)
#   SKIP_SAY=1                         skip teaching Qwen to say its confidence (the last stage, two fine-tunes)
#   SAY_TEACHERS="probe"               only the buzz-head teacher (one fine-tune instead of two)
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "toy" ]]; then
  python scripts/make_toy_data.py --out data/raw/toy.json --n_shows 60
  RAW=data/raw/toy.json
  MODEL=${MODEL:-models/tiny-qwen2}
  [[ -d $MODEL ]] || python scripts/make_tiny_model.py --out "$MODEL"
  INSTRUCT_MODEL=${INSTRUCT_MODEL:-$MODEL}
  WORK=${WORK:-runs_toy}
  RESULTS=${RESULTS:-results_toy}
  DATA_ARGS=${DATA_ARGS-}
  SFT_ARGS="--epochs 30 --lr 1e-2 --lora_r 64 --lora_alpha 64 --batch_size 16 --grad_accum 1 --eval_every 100 --log_every 100"
  export JBUZZ_DEVICE=${JBUZZ_DEVICE:-cpu}
  GEN_ARGS="--batch_size 16 --max_new_tokens 8"
  LAYERS=${LAYERS:-all}
  SAY_ARGS=${SAY_ARGS:-"--n_conf 400 --n_keep 100 --folds 3 --seeds 0 --epochs 10"}
  SEEDS="0 1"
else
  RAW=${RAW:-data/raw/JEOPARDY_CSV.csv}
  MODEL=${MODEL:-Qwen/Qwen2.5-1.5B}
  INSTRUCT_MODEL=${INSTRUCT_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
  WORK=${WORK:-runs}
  RESULTS=${RESULTS:-results}
  # Same sizes as the milestone run. Set DATA_ARGS="" to use all of Train-B / dev / test (about 3x slower).
  DATA_ARGS=${DATA_ARGS---max_train_a 20000 --max_train_b 30000 --max_eval 5000}
  # Gradient checkpointing is needed to fit training on a 16 GB GPU (T4); it costs ~30% speed elsewhere.
  GC=$(python -c "import torch; print('--grad_checkpointing' if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 30e9 else '')")
  SFT_ARGS=${SFT_ARGS:-"--epochs 1 --batch_size 16 --grad_accum 2 $GC"}
  GEN_ARGS=${GEN_ARGS:-"--batch_size 64"}
  LAYERS=${LAYERS:-7,10,14,18,21,-1}
  SAY_ARGS=${SAY_ARGS:-}
  SEEDS=${SEEDS:-"0 1 2"}
fi
DATA=$WORK/data
AM=$WORK/answer_model
FEAT_ARGS=${FEAT_ARGS:-"--batch_size 32"}
# Features with all three reading spots. A new folder name, so features saved by older code (end marker only) are
# never reused by mistake.
FEATS=$AM/feats_spots
FEATS_NOMETA=$AM/feats_spots_nometa
PREDS=$RESULTS/preds
mkdir -p "$PREDS"
echo "RAW=$RAW MODEL=$MODEL WORK=$WORK RESULTS=$RESULTS DATA_ARGS='$DATA_ARGS' LAYERS=$LAYERS"

echo "== 1. data"
[[ -f $DATA/stats.json ]] || python -m jbuzz.data --raw "$RAW" --out "$DATA" $DATA_ARGS

echo "== 2. answer model (LoRA on Train-A)"
# train_args.json is written only when training finishes (mid-run checkpoints also create adapter files),
# so an interrupted run retrains instead of silently using a half-trained adapter.
[[ -f $AM/train_args.json ]] || python -m jbuzz.train_sft --model "$MODEL" \
  --train $DATA/train_a.jsonl --dev $DATA/dev.jsonl --out $AM $SFT_ARGS

echo "== 3. generate + grade (Train-B labels, dev, test)"
for split in dev test train_b; do   # small splits first so problems show up early
  [[ -f $AM/graded/$split.jsonl ]] || python -m jbuzz.generate --model "$MODEL" --adapter $AM \
    --input $DATA/$split.jsonl --out $AM/graded/$split.jsonl $GEN_ARGS
done

echo "== 4. features at every swept layer (before answering, last answer token, end marker) + token log-probs"
for split in dev test train_b; do
  [[ -f $FEATS/$split.pt ]] || python -m jbuzz.features --model "$MODEL" --adapter $AM \
    --input $AM/graded/$split.jsonl --out $FEATS/$split.pt --layers "$LAYERS" $FEAT_ARGS
done

echo "== 5. layer / reading-spot sweep (BCE probe, mean dev AUROC over 3 random starts) -> best_layer.json"
[[ -f $FEATS/best_layer.json ]] || python -m jbuzz.layer_sweep --feats_dir $FEATS --out $RESULTS --seeds $SEEDS
BEST_LAYER=$(python -c "import json; print(json.load(open('$FEATS/best_layer.json'))['layer'])")
echo "best layer: $BEST_LAYER"

echo "== 6. clue-only features at the best layer (ablation iii)"
for split in train_b dev test; do
  [[ -f $FEATS_NOMETA/$split.pt ]] || python -m jbuzz.features --model "$MODEL" --adapter $AM \
    --input $AM/graded/$split.jsonl --out $FEATS_NOMETA/$split.pt --prompt_style no_meta --layers "$BEST_LAYER" $FEAT_ARGS
done
cp $FEATS/best_layer.json $FEATS_NOMETA/best_layer.json

echo "== 7. untrained baselines"
python -m jbuzz.baselines simple --feats_dir $FEATS --preds_dir $PREDS
# Our own answer model rates itself (main version) ...
[[ -f $PREDS/verbalized_self.jsonl ]] || python -m jbuzz.verbalized --model "$MODEL" --adapter $AM --plain_prompt \
  --name verbalized_self --dev $AM/graded/dev.jsonl --test $AM/graded/test.jsonl --preds_dir $PREDS
# ... the same Qwen before our fine-tuning rates them (backup: the fine-tuned one may reply with an answer, not a number;
# check results/verbalized_stats/verbalized_self.json) ...
[[ -f $PREDS/verbalized_base.jsonl ]] || python -m jbuzz.verbalized --model "$MODEL" --plain_prompt \
  --name verbalized_base --dev $AM/graded/dev.jsonl --test $AM/graded/test.jsonl --preds_dir $PREDS
# ... and the instruct model rates our answers (milestone version, kept for comparison).
[[ -f $PREDS/verbalized.jsonl ]] || python -m jbuzz.verbalized --model "$INSTRUCT_MODEL" \
  --dev $AM/graded/dev.jsonl --test $AM/graded/test.jsonl --preds_dir $PREDS

echo "== 8. buzz heads: our method + ablations (best layer / reading spot from step 5)"
B="python -m jbuzz.buzz --layer best --preds_dir $PREDS --seeds $SEEDS"
$B --feats_dir $FEATS --features best --loss expected_score            --name buzz_es
$B --feats_dir $FEATS --features best --loss bce                       --name abl_bce
$B --feats_dir $FEATS --features best --loss weighted_bce              --name abl_wbce
$B --feats_dir $FEATS --features best --loss expected_score_unweighted --name abl_es_noweight
$B --feats_dir $FEATS_NOMETA --features best --loss expected_score --no_value --name abl_es_nometa
$B --feats_dir $FEATS --features prompt --loss expected_score           --name abl_es_prompt_only
$B --feats_dir $FEATS --features best --loss expected_score --logprob_feats --name buzz_es_lp
$B --feats_dir $FEATS --features best --loss bce --logprob_feats            --name abl_bce_lp
$B --feats_dir $FEATS --features best --loss expected_score --condition_on_penalty --name buzz_es_lamcond
# Reading-spot comparison on test: the same BCE head at each "after" spot, each at that spot's own best layer.
BS="python -m jbuzz.buzz --layer best_for_spot --preds_dir $PREDS --seeds $SEEDS --feats_dir $FEATS --loss bce"
$BS --features last_token --name spot_last_token
$BS --features end_marker --name spot_end_marker

if [[ "${SKIP_RTUNING:-0}" != "1" ]]; then
  echo "== 9. R-Tuning baseline (continue the answer model on Train-B relabeled with PASS)"
  RT=$WORK/rtuning
  [[ -f $RT/train.jsonl ]] || python -m jbuzz.baselines rtuning_data --graded $AM/graded/train_b.jsonl --out $RT/train.jsonl
  [[ -f $RT/dev.jsonl ]] || python -m jbuzz.baselines rtuning_data --graded $AM/graded/dev.jsonl --out $RT/dev.jsonl
  [[ -f $RT/model/train_args.json ]] || python -m jbuzz.train_sft --model "$MODEL" --init_adapter $AM \
    --train $RT/train.jsonl --dev $RT/dev.jsonl --target_field target --out $RT/model $SFT_ARGS
  [[ -f $RT/graded/test.jsonl ]] || python -m jbuzz.generate --model "$MODEL" --adapter $RT/model \
    --input $DATA/test.jsonl --out $RT/graded/test.jsonl $GEN_ARGS
  python -m jbuzz.baselines rtuning_preds --graded $RT/graded/test.jsonl --preds_dir $PREDS
else
  echo "== 9. R-Tuning skipped (SKIP_RTUNING=1)"
fi

evaluate() {
  python -m jbuzz.evaluate --preds_dir $PREDS --test $AM/graded/test.jsonl --out $RESULTS
  for b in abl_bce abl_bce_lp; do   # where does sequence probability disagree with the buzz head?
    python -m jbuzz.disagreement --preds_dir $PREDS --test $AM/graded/test.jsonl --out $RESULTS --a logprob_sum --b $b
  done
}

echo "== 10. evaluate (tables, penalty sweep, breakdowns, bootstrap, plots)"
evaluate
echo "main results are saved in $RESULTS/"

# Last on purpose: if anything below fails, every result above is already on disk.
if [[ "${SKIP_SAY:-0}" != "1" ]]; then
  echo "== 11. teach a copy of Qwen to say its own confidence (teacher: the buzz head, or the grader's right/wrong)"
  for teacher in ${SAY_TEACHERS:-probe label}; do
    SAY=$WORK/say_$teacher
    [[ -f $SAY/data_stats.json ]] || python -m jbuzz.say_confidence data --teacher $teacher --feats_dir $FEATS \
      --graded_dir $AM/graded --out $SAY $SAY_ARGS
    [[ -f $SAY/model/train_args.json ]] || python -m jbuzz.train_sft --model "$MODEL" --init_adapter $AM \
      --train $SAY/train.jsonl --dev $SAY/dev.jsonl --target_field target --out $SAY/model $SFT_ARGS
    # The same question, prompt and answers as verbalized_self, so the two are before and after.
    [[ -f $PREDS/say_$teacher.jsonl ]] || python -m jbuzz.verbalized --model "$MODEL" --adapter $SAY/model \
      --plain_prompt --also_analytic --name say_$teacher --dev $AM/graded/dev.jsonl --test $AM/graded/test.jsonl \
      --preds_dir $PREDS
    # Can it still answer clues as well as before?
    [[ -f $SAY/graded/test.jsonl ]] || python -m jbuzz.generate --model "$MODEL" --adapter $SAY/model \
      --input $DATA/test.jsonl --out $SAY/graded/test.jsonl $GEN_ARGS
    python -m jbuzz.say_confidence check --before $AM/graded/test.jsonl --after $SAY/graded/test.jsonl \
      --out $RESULTS/say_${teacher}_answers.json
    cp $SAY/data_stats.json $RESULTS/say_${teacher}_data_stats.json
    evaluate > $RESULTS/evaluate_with_say.log   # refresh the tables so they include the new rows
  done
  echo "== 12. final tables"
  cat $RESULTS/main_table.md $RESULTS/bootstrap_by_penalty.md
fi
echo "done: see $RESULTS/"
