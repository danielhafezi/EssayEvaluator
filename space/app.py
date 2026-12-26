"""Essay Evaluator demo for Hugging Face Spaces (ZeroGPU).

Paste an English essay and get a holistic score from 1 to 6 from
DanielHafezi/essayevaluator, a fine-tuned Phi-3.5 Mini Instruct model.
"""

import os
import re

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "DanielHafezi/essayevaluator")
MAX_WORDS = 1500

# The system prompt the model was fine-tuned and evaluated with.
SYSTEM_PROMPT = (
    "You are an experienced English teacher specializing in grading high school "
    "student essays. Read the following essay carefully and provide a holistic "
    "score from 1 to 6 based on content, organization, and language use. "
    "Provide only the numerical score."
)

SCORE_MEANING = {
    1: "Very limited: little development, serious problems with organisation and language.",
    2: "Limited: a position is attempted but support is thin and errors get in the way.",
    3: "Developing: a clear position with some support, uneven organisation or language.",
    4: "Competent: a clear position, adequate support and organisation, some errors.",
    5: "Strong: well developed and organised, with good control of language.",
    6: "Excellent: insightful, well structured and fluent throughout.",
}

EXAMPLES = [
    [
        "I think school should start later. Kids are tired in the morning and "
        "they cant think good. When I get up at 6 I am so sleepy and I dont "
        "learn nothing in first class. If school start at 9 everyone will be "
        "more happy and get better grades. Some people say parents have work "
        "but they can figure it out. That is why school should start later."
    ],
    [
        "Many schools are debating whether the day should begin later, and "
        "the evidence suggests that it should. Teenagers need between eight "
        "and ten hours of sleep, yet early start times make that almost "
        "impossible for students who have homework, sports and family "
        "duties in the evening. A tired student is not simply "
        "uncomfortable; they find it harder to concentrate, to remember "
        "what was taught, and to manage their mood.\n\n"
        "Opponents argue that a later start would disrupt parents' working "
        "hours and push activities into the night. These are real concerns, "
        "but they are problems of scheduling rather than reasons to accept "
        "poorer learning. Districts that have moved their start time have "
        "adjusted bus routes and practice times, and families have adapted.\n\n"
        "A school's first duty is to help students learn. If a change as "
        "simple as starting an hour later gives students a better chance of "
        "arriving rested and ready, then the inconvenience is worth it. "
        "Schools should start later."
    ],
]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
if torch.cuda.is_available() or os.getenv("SPACES_ZERO_GPU"):
    # On ZeroGPU this runs at start-up in CUDA emulation mode, as the docs ask.
    model.to("cuda")
model.eval()


def parse_score(text: str) -> int | None:
    """Return the first digit from 1 to 6 in the model's reply, if any."""
    match = re.search(r"[1-6]", text)
    return int(match.group()) if match else None


@spaces.GPU(duration=30)
def generate_reply(essay: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": essay},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    new_tokens = output[0, inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def score_essay(essay: str) -> str:
    essay = (essay or "").strip()
    words = essay.split()
    if len(words) < 30:
        return "Please paste an essay of at least 30 words."
    note = ""
    if len(words) > MAX_WORDS:
        essay = " ".join(words[:MAX_WORDS])
        note = f"\n\n_Only the first {MAX_WORDS} words were scored._"

    reply = generate_reply(essay)
    score = parse_score(reply)
    if score is None:
        return f"The model did not return a score from 1 to 6. It replied: `{reply.strip()}`"
    return f"# {score} / 6\n\n{SCORE_MEANING[score]}{note}"


with gr.Blocks(title="Essay Evaluator") as demo:
    gr.Markdown(
        "# Essay Evaluator\n"
        "Paste an English argumentative essay and get a holistic score from 1 to 6. "
        "The scorer is [DanielHafezi/essayevaluator]"
        "(https://huggingface.co/DanielHafezi/essayevaluator), a 3.8B-parameter "
        "Phi-3.5 Mini Instruct model fine-tuned for an MSc dissertation "
        "(University of Northampton, January 2025)."
    )
    with gr.Row():
        with gr.Column(scale=2):
            essay_box = gr.Textbox(
                label="Essay",
                lines=16,
                placeholder="Paste an essay here (30 to 1,500 words).",
            )
            score_button = gr.Button("Score essay", variant="primary")
        with gr.Column(scale=1):
            result = gr.Markdown("The score will appear here.")
    gr.Examples(examples=EXAMPLES, inputs=essay_box, label="Sample essays (written for this demo)")
    gr.Markdown(
        "**How well does it work?** On 2,597 held-out essays, the model agreed "
        "exactly with the human score 63.6% of the time and was within one point "
        "98.0% of the time (quadratic weighted kappa 0.816). Results are from the "
        "January 2025 dissertation; see the model page for details.\n\n"
        "**Limits.** English only. Trained on school-level argumentative essays "
        "from one dataset, so scores for other kinds of writing are less reliable. "
        "The short descriptions next to each score are generic guides, not the "
        "model's own feedback. This is a research demo and does not replace a "
        "teacher. Essays are not stored by this app."
    )
    score_button.click(score_essay, inputs=essay_box, outputs=result)

if __name__ == "__main__":
    demo.launch()
