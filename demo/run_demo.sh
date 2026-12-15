#!/usr/bin/env bash
# End-to-end demo on Banking77, CPU only. Writes reports to examples/banking77/.
# Frontier predictions and latency samples are cached in examples/banking77/, so a re-run spends no credits.
# Delete those files (or set REFRESH_FRONTIER=1) to query `claude -p` again (~$1.25 at list price for both models).
set -euo pipefail
cd "$(dirname "$0")/.."                      # -> repo root
W=demo/work
E=examples/banking77
export PYTHONPATH=ft-escape
FT="python3 -m ft_escape"
mkdir -p "$E"

echo "== 1. Stand-in customer file: Banking77 in OpenAI chat format, with injected defects"
python3 demo/make_openai_jsonl.py demo/data/banking77_train.csv "$W/banking77_openai_ft.jsonl"

echo "== 2. convert: validate, split, export"
$FT convert "$W/banking77_openai_ft.jsonl" --out "$W/converted"
cp "$W/converted/quality.html" "$W/converted/quality.json" "$E/"

echo "== 3. train-plan: recipes + estimates (not executed)"
$FT train-plan "$W/converted" --out "$E/train_plan"

echo "== 4. small model on CPU"
python3 demo/train_small_model.py "$W/converted" "$W/preds"
cp "$W/preds/small_model_summary.json" "$E/"

echo "== 5. frontier predictions (cached)"
for m in haiku sonnet; do
  if [[ "${REFRESH_FRONTIER:-0}" == "1" || ! -s "$E/frontier_${m}_test.jsonl" ]]; then
    python3 demo/frontier_predict.py "$W/converted" "$E/frontier_${m}_test.jsonl" --model "$m"
  fi
  if [[ "${REFRESH_FRONTIER:-0}" == "1" || ! -s "$E/latency_${m}.json" ]]; then
    python3 demo/measure_frontier_latency.py "$W/converted" "$E/latency_${m}.json" --model "$m" --n 6
  fi
  python3 demo/frontier_costs.py "$E/frontier_${m}_test.meta.json" "$E/latency_${m}.json" "$W/preds/small_model_summary.json" "$m" > "$E/costs_${m}.json"
done

echo "== 6. parity: small model vs each frontier model, against gold"
for m in sonnet haiku; do
  $FT parity --reference "$E/frontier_${m}_test.jsonl" --candidate "$W/preds/small_test.jsonl" \
    --gold "$W/converted/splits/test.jsonl" --reference-name "$m" --candidate-name small \
    --title "Parity: small model vs Claude ${m^} (Banking77 test)" --out "$E/parity_small_vs_${m}.html"
done

echo "== 7. cascade: small model first, Sonnet fallback"
for target in frontier max; do
  suffix=$([[ "$target" == "max" ]] && echo "_max" || echo "")
  $FT cascade --small "$W/preds/small_test.jsonl" --frontier "$E/frontier_sonnet_test.jsonl" \
    --gold "$W/converted/splits/test.jsonl" --calib-small "$W/preds/small_val.jsonl" --calib-gold "$W/converted/splits/val.jsonl" \
    --target "$target" --costs "$E/costs_sonnet.json" --write-predictions "$W/cascade${suffix}_routed.jsonl" \
    --title "Cascade: small model with Claude Sonnet fallback (target: $target)" --out "$E/cascade_sonnet${suffix}.html"
done

python3 demo/summarize.py "$E" > "$E/SUMMARY.md"
echo "== done: see $E/SUMMARY.md and the HTML reports in $E/"
