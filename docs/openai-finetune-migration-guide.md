# Your OpenAI fine-tune stops working on January 14, 2027: a practical migration guide

*Written 2026-12-15. OpenAI facts are from its [deprecations page](https://developers.openai.com/api/docs/deprecations.md)
(copy retrieved 2026-12-14 20:07 UTC). Third-party facts carry their own source and date. Anything I could not check is
listed under [What I could not verify](#what-i-could-not-verify). Code: [`ft-escape`](../ft-escape) (MIT).*

## TL;DR

- **Since today (Dec 15, 2026) you cannot start a fine-tuning job on OpenAI**, and the job history is gone from the
  dashboard and the API. Existing fine-tuned model IDs keep working for inference until their base model shuts down.
- **On Jan 14, 2027, fine-tunes of `gpt-4o`, `gpt-4o-mini`, `gpt-4.1` and `gpt-4.1-mini` stop working**, together with
  their base models. The listed replacement is `gpt-6-luna`. The page does not say whether `gpt-6-luna` can be fine-tuned.
- **Fine-tunes of `gpt-4.1-nano`, `o4-mini` and `gpt-3.5-turbo` already stopped on Oct 23, 2026.**
- **This week, do three things:** save your job records and training files; **record your fine-tune's outputs on a
  held-out set while it still runs** (after Jan 14 there is no baseline to compare a replacement against); then pick
  one of the four paths below.

## Key dates

| Date | What happens | Source |
|---|---|---|
| May 7, 2026 | Organizations that had never run a fine-tuning job can no longer create one | OpenAI deprecations page |
| Jul 2, 2026 | Organizations with no fine-tuned-model inference in the previous 60 days can no longer create training jobs | OpenAI deprecations page |
| Oct 23, 2026 | `gpt-4.1-nano`, `o4-mini` (including `ft-o4-mini-2025-04-16`) and `gpt-3.5-turbo` shut down. The page's rule is that fine-tunes "follow the same shutdown schedule as their underlying base models" | OpenAI deprecations page |
| **Dec 15, 2026** | "OpenAI will stop accepting new self-serve fine-tuning jobs." The Fine-tuning tab and `/v1/fine_tuning/jobs`, checkpoint-listing, graders and `/model_limits` endpoints shut down. This was moved up from Jan 6, 2027 | OpenAI deprecations page |
| **Jan 14, 2027** | `gpt-4o` (`-2024-08-06`, `-2024-11-20`), `gpt-4o-mini` (`-2024-07-18`), `gpt-4.1` (`-2025-04-14`), `gpt-4.1-mini` (`-2025-04-14`) shut down, and their fine-tunes with them. Replacement listed: `gpt-6-luna` | OpenAI deprecations page |
| Oct 1 / Oct 14, 2027 | On Microsoft Foundry (Azure), deployments of fine-tuned `gpt-4o` / `gpt-4o-mini` retire Oct 1, 2027 and `gpt-4.1` / `gpt-4.1-mini` Oct 14, 2027. Training for existing customers runs to no earlier than April 2027. (A Feb 25, 2026 Foundry blog gave Mar 31, 2027; Microsoft's retirement table now lists the October dates.) | [Microsoft Learn: Azure OpenAI model retirements](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/model-retirements), fine-tuned models table, checked Dec 15, 2026 |

OpenAI also mentions "dedicated capacity for continued access" after a shutdown date, through its sales team. I found no
public terms for it.

## Step 0 (today): save what you will not be able to get back

OpenAI's checklist asked teams to do this *before* Dec 15: save one record per job with `id`, `model` (the base),
`fine_tuned_model` and `training_file`; save each `fine_tuned_model_checkpoint` with its job `id`; and "download any
available files you need and are allowed to keep." The job-lookup endpoints closed today, so if you missed it, the
mapping from model to training file now lives only in your own records. The Files API is not among the endpoints the
page lists as shut down, and the page names no deletion date for stored files, so download your training files now.

**Add one more item: a baseline snapshot.** Run your fine-tuned model on a few hundred to a few thousand held-out
examples (real recent traffic is best; otherwise the `test` split that `ft-escape convert` makes) and store the output,
the token log-probabilities and the latency per example. This is the yardstick every replacement will be measured
against, and it cannot be recreated after Jan 14. With `ft-escape` (standard library only; tested against a local mock
of the endpoint, not against OpenAI, since the build environment had no OpenAI key):

```bash
export OPENAI_API_KEY=...        # never commit it
python -m ft_escape predict converted/splits/test.jsonl --model "ft:gpt-4.1-mini-2025-04-14:your-org::abc123" \
  --out old_model_test.jsonl     # temperature 0, logprobs on; re-run to resume
```

Each row gets the output, a confidence (the product of output-token probabilities) and the latency, in the prediction
format that `ft-escape parity` reads. The same command scores any OpenAI-compatible endpoint (`--base-url`), such as a
LoRA served by vLLM or a frontier fallback.

## Step 1: pick a path

| Path | Choose it when | Watch out for |
|---|---|---|
| **A. Prompt a newer frontier model** (`gpt-6-luna` or any other provider) | Low volume; the fine-tune mainly enforced a format or tone; your evals show the prompted model holds up | OpenAI's stated reason for closing fine-tuning is that newer base models "are much better at following instructions and formats" ([Tessl](https://tessl.io/blog/openai-shutting-fine-tuning-signals-for-enterprise-ai), May 20, 2026). That is true for formats, less so for *your* label conventions: in the worked example below, a few-shot frontier prompt scored 8 points below a model trained on the same labels. Per-call cost of a long few-shot prompt adds up at volume |
| **B. Lift-and-shift to Microsoft Foundry** | You are already an Azure OpenAI fine-tuning customer and need time | Buys about 9–10 months (fine-tuned deployments run to Oct 1, 2027 for gpt-4o / 4o-mini and Oct 14, 2027 for gpt-4.1 / 4.1-mini), then the same problem |
| **C. Distill into a small open model** (1–9B, LoRA) | The task is narrow (labels, scores, extraction, short JSON), high-volume and stable, and you own the training data (you do: it is your fine-tuning JSONL) | You now own evals, serving and retraining. Do it with a parity test, not a vibe check |
| **D. C plus a calibrated fallback** to a frontier model for low-confidence requests | You want C's cost and latency but cannot accept a quality drop on the hard tail | Needs calibrated confidence and a threshold chosen out-of-sample. The fallback share sets your p99 latency |

The rest of this guide covers C and D, using the open-source `ft-escape` toolkit. Each step is one command.

## Step 2: audit and convert the training file

OpenAI's chat fine-tuning format (`{"messages": [...]}`, last message = assistant reply) is close to what open-model
trainers expect, so conversion is mostly about **finding problems before you spend GPU time**:

```bash
python -m ft_escape convert your_openai_train.jsonl --out converted/
```

It checks schema (invalid JSON, unknown roles, missing assistant reply, image content), exact duplicates,
**contradictions** (same prompt, different answer), token-length outliers and over-long rows, and, for
classification-like files, the label distribution with rare labels. Splits are content-addressed: the same prompt always
lands in the same split, so duplicates cannot leak from train into test. It writes:

- `splits/{train,val,test}.jsonl` with stable ids,
- `hf/` in TRL's conversational prompt/completion format (loss on the answer only) for Unsloth/TRL,
- `together/` in Together's conversational format (`{"messages": [...]}`; must start with system or user and then
  alternate user/assistant; rows that don't are skipped and counted),
- `fireworks/` in Fireworks' chat format (`{"messages": [...]}`, optional per-message `weight`),
- `quality.html`, a one-page data-quality report.

On a stand-in file built from the public Banking77 dataset with a few injected defects, it flagged 2 invalid JSON lines,
1 bad role, 1 missing reply, 21 duplicates (15 injected plus a few the original data already had after normalizing
case and whitespace), 8 contradictory rows, 1 length outlier and 1 over-long row, and kept 9,997 of 10,031 lines
([report](../examples/banking77/quality.html)).

## Step 3: train a LoRA (or have a platform do it)

```bash
python -m ft_escape train-plan converted/ --out plan/
```

This writes, but does not run, a notebook-style Unsloth/TRL script for one GPU or Colab
(default base `Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0) that also writes val/test predictions with a confidence per
example, plus Together and Fireworks runbooks and a `PLAN.md` with cost and time estimates. Every estimate names its
basis (for example "ASSUMPTION: $0.80/h for a 24 GB GPU"), and you should replace them after the first run. Two things
changed in 2026 that older tutorials miss:

- **Fireworks managed SFT no longer accepts new jobs.** Its docs point to the Training API cookbook
  (`training/recipes/sft_loop.py`), which reads a local JSONL directly (docs fetched 2026-12-15).
- **Together's CLI is `tg`** (`tg files upload`, `tg fine-tuning create … --lora`), per its quickstart fetched 2026-12-15.

For the Banking77 example (~8k short examples, 2 epochs, ~1M training tokens, estimated), `PLAN.md` estimates
0.3–0.4 GPU-hours, about $0.25–$0.35 on a rented 24 GB GPU (estimate), or the $4 job minimum on Together (estimate).

## Step 4: prove parity on your own data

```bash
python -m ft_escape parity --reference old_model_test.jsonl --candidate new_model_test.jsonl \
  --gold converted/splits/test.jsonl --out parity.html
```

The question is not "is accuracy similar?" but **"is the new model non-inferior, with uncertainty taken into account?"**
`parity` reports accuracy and macro-F1 (classification) or exact / fuzzy / token-F1 match and an optional LLM judge
(generation), with paired bootstrap 95% intervals, and passes only if the interval of (new − old) stays above a margin you
pick (default −1 point). It breaks results down by label and input length (worst slice first) and lists where the two
models disagree. If you have no gold labels, it reports agreement with the old model against a target instead.

## Step 5: add a calibrated fallback

```bash
python -m ft_escape cascade --small new_model_test.jsonl --frontier frontier_test.jsonl \
  --gold converted/splits/test.jsonl --calib-small new_model_val.jsonl --calib-gold converted/splits/val.jsonl \
  --target frontier --costs costs.json --out cascade.html
```

The small model answers when its confidence is above a threshold; everything else goes to a frontier model. `cascade`
calibrates the confidence with temperature scaling (reporting expected calibration error and reliability diagrams before
and after), traces accuracy, cost and latency over every threshold, and picks the threshold with 2-fold cross-fitting,
so the headline share of traffic is measured on examples that were not used to choose it. This is standard practice in
ads ranking, where a cheap model screens and an expensive one handles the uncertain tail.

## Step 6: ship it like a ranking change

1. Serve the adapter behind an OpenAI-compatible endpoint (vLLM with LoRA, or a Together/Fireworks deployment).
2. **Shadow** live traffic for a few days and re-run `parity` on the shadow logs (production inputs drift from training files).
3. **A/B behind a feature flag**, with the frontier model as the rollback, and watch the fallback share and p99 latency.
4. Re-train on fresh traffic on a schedule; re-run `parity` before every swap.

## Worked example: Banking77 (all numbers computed, nothing hand-entered)

Data: Banking77 (PolyAI, CC BY 4.0), 10,003 real-style banking support messages, 77 intents, wrapped in OpenAI format
(stand-in for a customer file). Test split: 1,011 messages. Run on 2026-12-15 with `demo/run_demo.sh`.

| Model | Test accuracy (95% CI) | Cost per 1M calls | Latency |
|---|---|---|---|
| Small model trained on the file (CPU: TF-IDF + logistic regression; stands in for a LoRA'd LLM) | **89.7%** (87.7–91.6) | ~$0.02 (measured CPU time × assumed $0.05/vCPU-h) | 1.5 ms median, measured |
| Claude Sonnet 5.5, few-shot (77 labels + 2 examples each) | 81.4% (79.0–83.8) | ~$551 with prompt caching (list prices; ~$7,528 uncached) | ~0.9 s median API time (upper bound, via CLI) |
| Claude Haiku 5.5, same prompt | 81.4% (79.0–83.8) | ~$46 with prompt caching | ~0.6 s median API time (upper bound, via CLI) |
| **Cascade: small model first, Sonnet for the least-confident 5.3%** | **90.6%** (88.7–92.4) | ~$29 (~19× below Sonnet-only; ~14× if the small model costs $10 per 1M calls) | ~48 ms mean |

- `parity`: the small model is non-inferior to the few-shot frontier model; the 95% CI of the accuracy difference is
  +5.9 to +10.5 points ([report](../examples/banking77/parity_small_vs_sonnet.html)).
- `cascade`: with the threshold fit to match frontier-only accuracy, the small model handles 99.8% of traffic out-of-fold;
  with the threshold fit for the best reachable accuracy, it handles 94.7% and the fallback adds about one point over the
  small model alone ([report](../examples/banking77/cascade_sonnet_max.html)).
- Why the trained model wins here: Banking77's 77 labels are fine-grained and partly overlapping, and the labels encode
  the annotators' conventions. A model trained on those labels learns the conventions; a prompted model has to guess them.
  Both frontier models got the same 81.4% while disagreeing on 10% of messages. This is one dataset; run the same check
  on yours.

What this example does **not** show: a real OpenAI fine-tune as the baseline (none was available), or a LoRA'd LLM as
the small model (no GPU in the build environment). The toolkit only reads prediction files, so both slot in unchanged.

## What I could not verify

- Whether `gpt-6-luna` (or any current OpenAI model) can be fine-tuned through a non-self-serve channel, and the terms of
  OpenAI's "dedicated capacity" option.
- Whether OpenAI will delete stored training files after the shutdowns; the page names no date.
- Current Together per-token LoRA prices for Qwen3.5 models and Fireworks Training API prices. The estimates in
  `train-plan` use figures from `docs/research.md` (dated, labeled COVERAGE) and should be checked on the pricing pages.
- The Together CLI flag for a validation file, and the exact import path of Fireworks' `sft_loop` recipe.
- The generated Unsloth/TRL script was syntax-checked but not executed (no GPU).
- `ft-escape predict` was tested against a local mock endpoint only (no OpenAI key here).
- Microsoft's table lists the training extension date as "2026-09-31", which does not exist; read their page for current terms.

## Sources

- OpenAI, Deprecations: https://developers.openai.com/api/docs/deprecations.md (retrieved 2026-12-14 20:07 UTC)
- Microsoft Foundry blog, "Announcing extended support for fine-tuning gpt-4o and gpt-4o-mini," Feb 25, 2026:
  https://techcommunity.microsoft.com/t5/microsoft-foundry-blog/announcing-extended-support-for-fine-tuning-gpt-4o-and-gpt-4o/ba-p/4488525
- Together AI fine-tuning data preparation and quickstart: https://docs.together.ai/docs/fine-tuning-data-preparation ,
  https://docs.together.ai/docs/fine-tuning-quickstart (fetched 2026-12-15)
- Fireworks fine-tuning docs and migration guide: https://docs.fireworks.ai/fine-tuning/fine-tuning-models ,
  https://docs.fireworks.ai/fine-tuning/migrate-from-managed-training.md (fetched 2026-12-15)
- Anthropic pricing: https://platform.claude.com/docs/en/about-claude/pricing (fetched 2026-12-15)
- Banking77: Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders," 2020, https://arxiv.org/abs/2003.04807 ;
  data https://github.com/PolyAI-LDN/task-specific-datasets (CC BY 4.0)
- Guo et al., "On Calibration of Modern Neural Networks," ICML 2017 (temperature scaling)
- Tessl, May 20, 2026: https://tessl.io/blog/openai-shutting-fine-tuning-signals-for-enterprise-ai (quoted via `docs/research.md`)
