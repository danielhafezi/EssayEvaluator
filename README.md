# Essay Evaluation Assistant

A Streamlit-based web application that uses a fine-tuned Phi-3.5 model to provide comprehensive essay evaluation and feedback.

![App Overview](app_overview.png)

## Features

- Essay scoring (1-6 scale) using a fine-tuned Phi-3.5 model
- Detailed feedback generation including:
  - Key strengths (3 points)
  - Areas for improvement (3 points)
  - Specific recommendations for reaching the next score level
- Sentence clarity and structure analysis:
  - Readability rating
  - Detailed sentence structure feedback
  - Specific examples with suggested fixes
- Comprehensive spelling check:
  - Identifies misspelled words with occurrence count
  - Provides up to 3 suggestions per misspelled word
  - Smart handling of contractions and possessives
- Modern, responsive UI with:
  - Real-time evaluation progress tracking
  - Split-view layout for essay and feedback
  - Collapsible sections for organized feedback
  - Dark mode interface

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment variables:
- Copy `.env.example` to `.env`
- Set the following variables:
  - `SCORING_MODEL_URL`: Hugging Face inference API endpoint
  - `SCORING_MODEL_API_KEY`: Hugging Face API key for accessing the model

3. Run the application:
```bash
streamlit run app.py
```

## Usage

1. Open the application in your web browser (default: http://localhost:8501)
2. Enter or paste your essay in the text area
3. Click "Evaluate Essay" to start the analysis
4. View the comprehensive feedback:
   - Overall score (1-6)
   - Key strengths and areas for improvement
   - Sentence structure analysis
   - Spelling check results
5. Use the "Reset" button to evaluate another essay

## Results

The scoring model was built for an MSc dissertation (University of Northampton, January 2025). On 2,597 held-out essays, compared with human scores:

| Metric | Phi-3.5 Mini before fine-tuning | Fine-tuned model |
| --- | --- | --- |
| Quadratic weighted kappa | 0.289 | **0.816** |
| Mean absolute error (points) | 1.04 | **0.385** |
| Exact agreement | 26.1% | **63.6%** |
| Within one point | 74.3% | **98.0%** |

These figures cover the 1 to 6 score only. The written feedback in this app (strengths, improvements, sentence clarity) comes from prompting the same model and was not evaluated. Full results, training details and limits are on the [model page](https://huggingface.co/DanielHafezi/essayevaluator).

## Online demo

`space/` holds a small Gradio app for Hugging Face Spaces (ZeroGPU) that scores an essay in the browser with no set-up. `model-card/README.md` is the source of the model page on Hugging Face.

## Technical Details

- **Model**: [Fine-tuned Phi-3.5 mini model](https://huggingface.co/DanielHafezi/essayevaluator) (3.8B parameters)
  - Base model: microsoft/Phi-3.5-mini-instruct
  - Training: Supervised fine-tuning on a balanced set of scored argumentative essays
- **Frontend**: Streamlit with custom CSS for enhanced UI
- **Backend**: Python with the following key packages:
  - `streamlit`: Web interface
  - `requests`: API communication
  - `python-dotenv`: Environment configuration
  - `pyspellchecker`: Spelling analysis
- **API Integration**: RESTful communication with a Hugging Face Inference Endpoint

## Note

This is a demonstration project showcasing AI-powered essay evaluation capabilities. The feedback provided should be used as guidance and supplemented with human review when possible. 