---
title: Essay Evaluator
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
short_description: Score an English essay from 1 to 6
models:
  - DanielHafezi/essayevaluator
---

# Essay Evaluator

Paste an English argumentative essay and get a holistic score from 1 to 6.

The scorer is [DanielHafezi/essayevaluator](https://huggingface.co/DanielHafezi/essayevaluator),
a Phi-3.5 Mini Instruct model (3.8B parameters) fine-tuned for an MSc
dissertation at the University of Northampton (January 2025). On 2,597
held-out essays it reached a quadratic weighted kappa of 0.816 against human
scores. See the model page for the full results and limits.

This Space runs on ZeroGPU. Source code:
[github.com/danielhafezi/EssayEvaluator](https://github.com/danielhafezi/EssayEvaluator).
