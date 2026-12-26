---
language:
  - en
license: mit
base_model: microsoft/Phi-3.5-mini-instruct
pipeline_tag: text-generation
library_name: transformers
tags:
  - phi-3.5
  - finetuned
  - essay-evaluation
  - automated-essay-scoring
  - education
  - nlp
metrics:
  - cohen_kappa
  - mae
  - accuracy
---

# Essay Evaluator: fine-tuned Phi-3.5 Mini Instruct

A fine-tune of [microsoft/Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)
(3.8B parameters) that reads an English student essay and returns a holistic
score from 1 to 6, based on content, organisation and language use.

It was built for an MSc Computing dissertation at the University of
Northampton, *Fine-Tuning Phi-3.5 Mini Instruct for Automated Essay Scoring: A
Comparative Analysis of Single-Agent and Multi-Agent Approaches* (January 2025).

**Try it:** [online demo](https://huggingface.co/spaces/DanielHafezi/essay-evaluator)
· **Code:** [github.com/danielhafezi/EssayEvaluator](https://github.com/danielhafezi/EssayEvaluator)

## Results

All figures are from the dissertation (January 2025). The model was tested on
2,597 essays that were held out from training, with their original score
distribution, and compared with the human-assigned scores.

| Metric | Phi-3.5 Mini before fine-tuning | This model |
| --- | --- | --- |
| Quadratic weighted kappa (QWK) | 0.289 | **0.816** |
| Mean absolute error (points) | 1.04 | **0.385** |
| Pearson correlation | not reported | **0.818** |
| Exact agreement with human score | 26.1% | **63.6%** |
| Within one point of human score | 74.3% | **98.0%** |

On the common kappa scale, values from 0.81 to 1.00 are read as almost perfect agreement.

### Accuracy by score

| Human score | Essays in test set | Model gave the same score | Model scored higher | Model scored lower |
| --- | --- | --- | --- | --- |
| 1 | 188 | 62.2% | 37.8% | 0.0% |
| 2 | 709 | 68.7% | 21.3% | 10.0% |
| 3 | 942 | 57.9% | 21.0% | 21.1% |
| 4 | 589 | 63.7% | 16.5% | 19.9% |
| 5 | 146 | 81.5% | 1.4% | 17.1% |
| 6 | 23 | 34.8% | 0.0% | 65.2% |

The model is weakest on the very best essays: only 23 test essays had a score
of 6, and it marked most of them as a 5.

### What else the dissertation found

- A second version trained on the original, unbalanced score distribution
  scored slightly higher overall (QWK 0.820, mean absolute error 0.368). The
  difference in QWK was not statistically significant (p = 0.064). The balanced
  version was published so that the model would not simply learn that most
  essays are a 3 or a 4.
- Splitting the task across three agents (content, structure, language) and
  averaging their scores did not beat a single model after fine-tuning. The
  difference was not statistically significant, and the three-agent setup
  needs three model calls per essay.

### How to read these numbers

- They come from one dataset and one test split. They have not been
  reproduced on other essay collections.
- The work dates from late 2024. No comparison with newer models has been run.
- The dissertation did not compare this model like for like with large
  commercial models on the full test set, so no claim is made about them here.

## Training

- **Data:** 17,307 argumentative essays with holistic scores from 1 to 6, from
  the public Kaggle competition
  [Learning Agency Lab: Automated Essay Scoring 2.0](https://www.kaggle.com/competitions/learning-agency-lab-automated-essay-scoring-2/).
  Split 70/15/15 into training, validation and test sets, stratified by score.
- **Balancing:** the training set was balanced to about 2,010 essays per score
  (12,063 in total; 2,577 for validation). Over-represented scores were
  undersampled. Under-represented scores were topped up with synthetic
  variants made by GPT-4o Mini, which was asked to swap some adjectives for
  synonyms and keep everything else the same. Essays were hashed and any
  overlap with the test set was removed.
- **Settings:** fine-tuned for 2 epochs with AdamW, learning rate 2e-5,
  batch size 1 with 64 gradient accumulation steps, 100 warm-up steps, weight
  decay 0.01, maximum gradient norm 0.5, maximum sequence length 512 tokens.
- **Compute:** one NVIDIA A100 (40 GB) on Google Colab Pro, about 2 hours 7
  minutes.

## How to use

The model expects the system prompt below and the essay as the user message.
It replies with a single digit.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "DanielHafezi/essayevaluator"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)

essay = "..."  # the essay text

messages = [
    {
        "role": "system",
        "content": (
            "You are an experienced English teacher specializing in grading "
            "high school student essays. Read the following essay carefully "
            "and provide a holistic score from 1 to 6 based on content, "
            "organization, and language use. Provide only the numerical score."
        ),
    },
    {"role": "user", "content": essay},
]

inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
).to(model.device)
output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

On older versions of `transformers`, pass `torch_dtype=` in place of `dtype=`.

## Intended use

- Research on automated essay scoring with small language models.
- A first-pass or second-opinion score for teachers, alongside their own marking.
- Self-assessment practice for students.

## Limits

- English only.
- Trained on school-level argumentative essays from a single source. Scores
  for other genres, age groups or marking schemes are less reliable.
- It gives a score with no explanation, and how it reaches the score is not
  interpretable.
- Part of the training data is synthetic, which may have introduced biases
  that were not measured. Fairness across different groups of writers was not
  tested.
- Training used a 512-token limit, so the model saw only the first part of
  longer essays.
- It should support human marking and not replace it, and should not be used
  on its own for decisions that matter to a student.

## Citation

```bibtex
@mastersthesis{hafezi2025essayevaluator,
  title  = {Fine-Tuning Phi-3.5 Mini Instruct for Automated Essay Scoring: A Comparative Analysis of Single-Agent and Multi-Agent Approaches},
  author = {Hafezi, Daniel},
  school = {University of Northampton},
  year   = {2025},
  month  = jan,
  type   = {MSc dissertation}
}
```
