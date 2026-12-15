# Demo results: Banking77 (generated 2026-12-15)

Real public data (Banking77, CC BY 4.0), real frontier calls (`claude -p`), CPU-only small model. Every number below is computed by the scripts in `demo/`; nothing is hand-entered.

## Data (`convert`)
- 10,031 lines in the stand-in OpenAI fine-tuning file → 9,997 kept; issues found: bad_role 1, contradiction 8, duplicate 21, invalid_json 2, length_outlier 1, no_final_assistant 1, too_long 1
- Splits train/val/test: 7,995 / 991 / 1,011; 77 labels

## Small model (CPU)
- tfidf(word 1-2, char_wb 2-5) + logistic regression (C=20): trained in 18.9 s on 7,995 examples; test accuracy 89.7%; median latency 1.454 ms per request

## Parity: small model vs sonnet (claude-sonnet-5-5, few-shot, 2 examples per label)
- Frontier labeling cost: $1.14 for 1,011 test messages in 26 batched calls
- Accuracy: small 89.7% (95% CI 87.7%–91.6%) vs sonnet 81.4% (95% CI 79.0%–83.8%)
- Macro-F1: small 89.7% (95% CI 87.4%–91.2%) vs sonnet 81.5% (95% CI 78.6%–83.3%)
- Verdict: PASS — small is non-inferior to sonnet on accuracy: the 95% CI of the difference (+5.9% to +10.5%) stays above -1.0%.

## Parity: small model vs haiku (claude-haiku-5-5, few-shot, 2 examples per label)
- Frontier labeling cost: $0.07 for 1,011 test messages in 26 batched calls
- Accuracy: small 89.7% (95% CI 87.7%–91.6%) vs haiku 81.4% (95% CI 79.0%–83.8%)
- Macro-F1: small 89.7% (95% CI 87.4%–91.2%) vs haiku 81.8% (95% CI 79.0%–83.6%)
- Verdict: PASS — small is non-inferior to haiku on accuracy: the 95% CI of the difference (+6.1% to +10.7%) stays above -1.0%.

## Cascade (cascade_sonnet.html, target = frontier)
- Small model handles 99.8% (95% CI 99.5%–100.0%) of traffic (out-of-fold)
- Cascade accuracy 89.8% (95% CI 87.7%–91.7%) vs frontier-only 81.4% (95% CI 79.0%–83.8%) and small-only 89.7% (95% CI 87.7%–91.6%)
- Cost per 1M calls: frontier-only $551 → cascade $1.11 (~496× lower with the demo CPU model)
  - if the small model cost $1 per 1M calls: ~263.7× lower
  - if the small model cost $10 per 1M calls: ~49.7× lower
  - if the small model cost $50 per 1M calls: ~10.8× lower
  - if the small model cost $100 per 1M calls: ~5.5× lower
- Mean latency ~3 ms vs 878 ms frontier-only
- Calibration: multiclass temperature scaling, T = 0.70, ECE 0.064 → 0.022

## Cascade (cascade_sonnet_max.html, target = max)
- Small model handles 94.7% (95% CI 93.4%–96.0%) of traffic (out-of-fold)
- Cascade accuracy 90.6% (95% CI 88.7%–92.4%) vs frontier-only 81.4% (95% CI 79.0%–83.8%) and small-only 89.7% (95% CI 87.7%–91.6%)
- Cost per 1M calls: frontier-only $551 → cascade $29.47 (~19× lower with the demo CPU model)
  - if the small model cost $1 per 1M calls: ~18.1× lower
  - if the small model cost $10 per 1M calls: ~14.0× lower
  - if the small model cost $50 per 1M calls: ~6.9× lower
  - if the small model cost $100 per 1M calls: ~4.3× lower
- Mean latency ~48 ms vs 878 ms frontier-only
- Calibration: multiclass temperature scaling, T = 0.70, ECE 0.064 → 0.022

