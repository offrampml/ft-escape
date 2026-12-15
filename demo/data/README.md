# Demo data: Banking77

`banking77_train.csv` is the training split of **Banking77** (PolyAI), 10,003 online-banking customer messages labeled
with 77 intents. Downloaded on 2026-12-15 from
https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data. License: CC BY 4.0.

Citation: Casanueva, Temčinas, Gerz, Henderson, Vulić. *Efficient Intent Detection with Dual Sentence Encoders.*
NLP for ConvAI workshop, ACL 2020. https://arxiv.org/abs/2003.04807

The demo wraps these rows in OpenAI's chat fine-tuning format and injects a few labeled defects
(`../make_openai_jsonl.py`); it does not modify this file.
