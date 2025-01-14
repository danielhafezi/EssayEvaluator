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

## Technical Details

- **Model**: [Fine-tuned Phi-3.5 mini model](https://huggingface.co/DanielHafezi/essayevaluator) (3.8B parameters)
  - Base model: microsoft/Phi-3.5-mini-instruct
  - Training: Supervised fine-tuning on balanced dataset of scored academic essays
  - Performance: Consistent scoring with structured numerical output
- **Frontend**: Streamlit with custom CSS for enhanced UI
- **Backend**: Python with the following key packages:
  - `streamlit`: Web interface
  - `requests`: API communication
  - `python-dotenv`: Environment configuration
  - `pyspellchecker`: Spelling analysis
- **API Integration**: RESTful communication with Hugging Face Inference API

## Note

This is a demonstration project showcasing AI-powered essay evaluation capabilities. The feedback provided should be used as guidance and supplemented with human review when possible. 