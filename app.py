import streamlit as st
import requests
import os
from dotenv import load_dotenv
import json
import re
from spellchecker import SpellChecker
import time

load_dotenv()

SCORING_MODEL_URL = os.getenv('SCORING_MODEL_URL')
SCORING_MODEL_API_KEY = os.getenv('SCORING_MODEL_API_KEY')

def get_essay_score(essay):
    """Get essay score from fine-tuned model"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {SCORING_MODEL_API_KEY}"
    }
    
    data = {
        "messages": [
            {
                "role": "system",
                "content": "You are an experienced English teacher specializing in grading high school student essays. Read the following essay carefully and provide a holistic score from 1 to 6 based on content, organization, and language use. Provide only the numerical score."
            },
            {
                "role": "user",
                "content": f"{essay}"
            }
        ],
        "max_tokens": 5000,
        "model": "tgi"
    }
    
    try:
        response = requests.post(
            SCORING_MODEL_URL,
            headers=headers,
            json=data,
            timeout=120
        )
        if response.status_code == 200:
            result = response.json()
            score = result['choices'][0]['message']['content'].strip()
            return int(score)
        else:
            st.error(f"Error: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def get_essay_feedback(essay, score):
    """Get detailed feedback using the same scoring model"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {SCORING_MODEL_API_KEY}"
    }
    
    prompt = f"""As an experienced English teacher specializing in grading high school student essays. Analyze the following essay that received a score of {score}/6. 
    Provide concise feedback in exactly these three sections:

    1. Key Strengths (list exactly 3 key strengths)
    2. Areas for Improvement (list exactly 3 areas)
    3. Specific Recommendations (provide 3 clear, actionable recommendations for reaching the next score level)

    Focus on content, organization, critical thinking, language use, and mechanics in your analysis.
    Keep each point brief and actionable. Do not number the points in your response.

    Essay:
    {essay}
    """
    
    data = {
        "messages": [
            {
                "role": "system",
                "content": "You are an experienced English teacher providing detailed feedback on essays. Keep your feedback clear, concise, and actionable."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 1000,
        "model": "tgi"
    }
    
    try:
        response = requests.post(
            SCORING_MODEL_URL,
            headers=headers,
            json=data,
            timeout=120
        )
        if response.status_code == 200:
            result = response.json()
            feedback = result['choices'][0]['message']['content'].strip()
            return feedback
        else:
            st.error(f"Error: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

def check_spelling(text):
    """Check spelling in the essay and return misspelled words with suggestions"""
    spell = SpellChecker()
    
    # Add common contractions to the dictionary
    contractions = {
        "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
        "i've", "you've", "we've", "they've",
        "i'll", "you'll", "he'll", "she'll", "it'll", "we'll", "they'll",
        "i'd", "you'd", "he'd", "she'd", "it'd", "we'd", "they'd",
        "isn't", "aren't", "wasn't", "weren't",
        "don't", "doesn't", "didn't",
        "can't", "couldn't",
        "won't", "wouldn't",
        "shouldn't", "wouldn't've", "couldn't've", "should've", "could've", "would've"
    }
    
    # Add contractions to the dictionary
    spell.word_frequency.load_words(contractions)
    
    # Split text into words, handling contractions and possessives better
    # This regex splits on word boundaries but keeps contractions and possessives together
    words = re.findall(r"\b[a-zA-Z]+(?:[''][a-zA-Z]+)*\b", text.lower())
    
    # Find misspelled words
    misspelled = spell.unknown(words)
    
    # Filter out possessives that are formed correctly
    filtered_misspelled = set()
    for word in misspelled:
        if len(word) <= 2:  # Skip very short words
            continue
        if word.endswith("'s"):
            base_word = word[:-2]
            # Check if base word is known using the correction method
            if spell.correction(base_word) == base_word:
                continue
        filtered_misspelled.add(word)
    
    # Get word frequencies and suggestions
    results = []
    for word in filtered_misspelled:
        # Skip words that are part of common contractions
        if any(contr in word for contr in ["'s", "'t", "'ll", "'ve", "'d", "'m", "'re"]):
            base_word = word.split("'")[0]
            if base_word and spell.correction(base_word) == base_word:
                continue
        
        try:
            # Get suggestions and handle potential None or non-iterable results
            suggestions = spell.candidates(word)
            suggestion_list = list(suggestions) if suggestions else []
            # Count occurrences of the misspelled word
            count = words.count(word)
            results.append({
                'word': word,
                'count': count,
                'suggestions': suggestion_list[:3]  # Limit to top 3 suggestions
            })
        except (TypeError, AttributeError):
            # If there's any error getting suggestions, just use an empty list
            count = words.count(word)
            results.append({
                'word': word,
                'count': count,
                'suggestions': []
            })
    
    return sorted(results, key=lambda x: x['count'], reverse=True)

def get_sentence_clarity(essay, score):
    """Analyze sentence clarity and structure"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {SCORING_MODEL_API_KEY}"
    }
    
    prompt = f"""Analyze the following essay (scored {score}/6) for sentence clarity and structure.

INSTRUCTIONS:
1. Start with ONLY the readability rating in this exact format:
   Readability Rating: Year X

2. Then list 2-3 main sentence structure issues in markdown format.
   Each point should:
   - Be on its own line
   - Start with a number and period (e.g. "1.")
   - Focus only on sentence structure problems
   - Be concise (max 2 lines per point)
   - Include a specific example from the text
   - If possible, suggest a quick fix

EXAMPLE FORMAT (provide in markdown):
Readability Rating: Year 10

1. Run-on sentence in paragraph 2: "The cat ran... and then..." Should be split into two sentences.

2. Awkward structure in conclusion: "Because therefore..." Rewrite using clearer transitions.

IMPORTANT: Format your response in markdown with proper line breaks between numbered points.

Now analyze this essay:
{essay}
"""
    
    data = {
        "messages": [
            {
                "role": "system",
                "content": "You are an expert in analyzing sentence structure and readability. Provide clear, numbered feedback in markdown format with proper line breaks between points."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": 1000,
        "model": "tgi"
    }
    
    try:
        response = requests.post(
            SCORING_MODEL_URL,
            headers=headers,
            json=data,
            timeout=120
        )
        if response.status_code == 200:
            result = response.json()
            analysis = result['choices'][0]['message']['content'].strip()
            return analysis
        else:
            st.error(f"Error: {response.status_code}, {response.text}")
            return None
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return None

st.set_page_config(page_title="Essay Evaluation Assistant", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css');
    
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
        padding: 2rem;
    }
    
    /* Progress text styling */
    [data-testid="stText"] {
        font-size: 1.8rem !important;
        text-align: center !important;
        background: linear-gradient(45deg, #9e9e9e, #616161) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        font-weight: 600 !important;
        margin-bottom: 1rem !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }
    
    /* Container styling */
    .block-container {
        padding: 2rem !important;
        max-width: 1400px !important;
        margin: 0 auto !important;
    }
    
    /* Title and description styling */
    h1 {
        margin-bottom: 1rem !important;
    }
    
    /* Column alignment */
    [data-testid="column"] {
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Textarea styling */
    .stTextArea>div>div {
        background-color: #1E1E1E !important;
        color: #E0E0E0 !important;
        border-radius: 10px;
        border: 1px solid #2D2D2D;
        margin-bottom: 1rem;
    }
    
    .stTextArea textarea {
        color: #E0E0E0 !important;
        background-color: #1E1E1E !important;
        height: 350px !important;
        min-height: 350px !important;
    }
    
    /* Score display */
    .score-display {
        background-color: #1E1E1E;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        border: 1px solid #2D2D2D;
        height: 350px !important;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        padding: 2rem;
        margin-bottom: 1rem;
    }
    
    .score-label {
        font-size: 2rem;
        color: #888;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    
    .score-value {
        font-size: 5rem;
        font-weight: bold;
        color: #E0E0E0;
        margin: 1rem 0;
    }
    
    /* Feedback sections container */
    .feedback-container {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1rem;
        margin-top: 1rem;
        width: 100%;
    }
    
    /* Feedback sections */
    .feedback-section {
        background-color: #1E1E1E;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        border: 1px solid #2D2D2D;
        height: 350px !important;
        display: flex;
        flex-direction: column;
        margin-top: 1rem;
    }
    
    .feedback-section.strengths {
        border-left: 4px solid #4CAF50;
    }
    
    .feedback-section.improvements {
        border-left: 4px solid #FF5252;
    }
    
    .section-header {
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #2D2D2D;
        justify-content: flex-start;
    }
    
    .section-header span {
        color: #64B5F6;
        font-weight: bold;
        margin-left: auto;
    }
    
    .section-content {
        color: #E0E0E0;
        padding: 1rem;
        background-color: rgba(255, 255, 255, 0.03);
        border-radius: 8px;
        flex-grow: 1;
        overflow-y: auto;
        margin-top: 0.5rem;
    }
    
    .feedback-item {
        margin-bottom: 1rem;
        line-height: 1.5;
        color: #E0E0E0;
        padding: 0.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .feedback-item:last-child {
        border-bottom: none;
        margin-bottom: 0;
    }
    
    /* Header colors */
    .strengths-header {
        color: #4CAF50;
    }
    
    .improvements-header {
        color: #FF5252;
    }
    
    /* Ensure columns take full width */
    [data-testid="column"] {
        width: 100% !important;
        padding: 0 0.5rem !important;
    }
    
    /* Ensure stColumns container takes full width */
    [data-testid="stHorizontalBlock"] {
        width: 100% !important;
        gap: 1rem !important;
    }
    
    /* Add consistent spacing between components */
    [data-testid="column"] > div {
        margin-bottom: 1rem;
    }
    
    /* Ensure the text area container matches other components */
    .stTextArea > div {
        margin-bottom: 1rem;
    }
    
    /* Remove default margins and padding */
    [data-testid="column"] {
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Standardize spacing between columns */
    [data-testid="stHorizontalBlock"] {
        gap: 2rem !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Consistent spacing for all components */
    .stTextArea, .score-display, .feedback-section {
        margin-bottom: 2rem !important;
    }
    
    /* Remove any default margins from text area container */
    .stTextArea > div {
        margin: 0 !important;
    }
    
    /* Ensure text area and score display are perfectly aligned */
    .stTextArea textarea, .score-display {
        height: 350px !important;
        min-height: 350px !important;
        margin: 0 !important;
        box-sizing: border-box !important;
    }
    
    /* Ensure feedback sections are perfectly aligned */
    .feedback-section {
        height: 350px !important;
        margin: 0 !important;
        box-sizing: border-box !important;
    }
    
    /* Add consistent gap between top and bottom components */
    [data-testid="column"] > div:nth-child(2) {
        margin-top: 2rem !important;
    }
    
    /* Ensure content doesn't create unexpected margins */
    .section-content {
        margin: 0 !important;
        padding: 1rem !important;
    }
    
    /* Remove any default streamlit element margins */
    .element-container {
        margin: 0 !important;
    }
    
    /* Grid layout container */
    .grid-container {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 2rem;
        width: 100%;
    }
    
    /* Make all cards exactly the same size */
    .card {
        background-color: #1E1E1E;
        border-radius: 10px;
        border: 1px solid #2D2D2D;
        height: 350px !important;
        margin: 0 0 2rem 0 !important;
        padding: 1.5rem;
        box-sizing: border-box;
    }
    
    /* Ensure text area matches other cards */
    .stTextArea textarea {
        height: 350px !important;
        min-height: 350px !important;
        padding: 1.5rem;
        margin: 0 !important;
        box-sizing: border-box;
    }
    
    /* Remove any default column padding */
    [data-testid="column"] {
        padding: 0 !important;
        margin: 0 !important;
    }
    
    [data-testid="stHorizontalBlock"] {
        gap: 2rem !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    
    /* Ensure consistent spacing between components */
    .stTextArea, .score-display, .feedback-section {
        margin-bottom: 2rem !important;
    }
    
    /* Ensure content areas are properly contained */
    .section-content {
        height: calc(100% - 40px);
        overflow-y: auto;
    }
    
    /* Add this CSS to your existing styles */
    .markdown-body {
        color: #E0E0E0;
    }
    
    .markdown-body ol {
        list-style-type: decimal;
        padding-left: 1.5em;
        margin: 0;
    }
    
    .markdown-body li {
        margin-bottom: 1rem;
        line-height: 1.5;
    }
    
    /* Improvements header */
    .improvements-header {
        color: #FF5252;
    }
    
    /* Simple button size adjustment */
    .stButton>button {
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("📝 Essay Evaluation Assistant")

if 'evaluated' not in st.session_state:
    st.session_state.evaluated = False

essay_score_container = st.empty()

# Create a container for the main content
main_content = st.container()

with main_content:
    # Input and evaluation section
    if not st.session_state.evaluated:
        with essay_score_container:
            essay = st.text_area("Enter your essay here:", height=400)

        if st.button("Evaluate Essay"):
            if essay:
                progress_text = st.empty()
                my_bar = st.progress(0, text="")
                progress_text.markdown("<h1 style='text-align: center; background: linear-gradient(45deg, #e0e0e0, #404040); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;'>Evaluating Essay...</h1>", unsafe_allow_html=True)
                score = get_essay_score(essay)
                
                if score is not None:
                    my_bar.progress(25, text="")
                    progress_text.markdown("<h1 style='text-align: center; background: linear-gradient(45deg, #e0e0e0, #404040); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;'>Identifying Strengths...</h1>", unsafe_allow_html=True)
                    feedback = get_essay_feedback(essay, score)
                    
                    my_bar.progress(50, text="")
                    progress_text.markdown("<h1 style='text-align: center; background: linear-gradient(45deg, #e0e0e0, #404040); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;'>Analyzing Structure...</h1>", unsafe_allow_html=True)
                    clarity_analysis = get_sentence_clarity(essay, score)
                    
                    my_bar.progress(75, text="")
                    progress_text.markdown("<h1 style='text-align: center; background: linear-gradient(45deg, #e0e0e0, #404040); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;'>Finding Improvements...</h1>", unsafe_allow_html=True)
                    spelling_errors = check_spelling(essay)
                    
                    my_bar.progress(100, text="")
                    progress_text.markdown("<h1 style='text-align: center; background: linear-gradient(45deg, #e0e0e0, #404040); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem;'>Checking Spelling...</h1>", unsafe_allow_html=True)
                    
                    # Store results in session state
                    st.session_state.score = score
                    st.session_state.essay = essay
                    st.session_state.feedback = feedback
                    st.session_state.clarity_analysis = clarity_analysis
                    st.session_state.spelling_errors = spelling_errors
                    st.session_state.evaluated = True
                    
                    # Clear progress indicators
                    time.sleep(0.5)
                    progress_text.empty()
                    my_bar.empty()
                    
                    st.rerun()
                else:
                    st.error("Failed to generate score. Please try again.")
            else:
                st.warning("Please enter an essay to evaluate.")

    # Display section for evaluated essays
    else:
        left_col, right_col = st.columns(2, gap="large")
        
        with left_col:
            st.markdown(f'''
            <div class="card" style="background-color: #1E1E1E; padding: 1.5rem; overflow-y: auto;">
                {st.session_state.essay}
            </div>
            ''', unsafe_allow_html=True)
            
            if st.session_state.feedback:
                sections = st.session_state.feedback.split('\n\n')
                for section in sections:
                    if "Key Strengths" in section:
                        points = [p.strip() for p in section.split('\n')[1:] if p.strip()]
                        points_html = '\n'.join([f'<div class="feedback-item">{re.sub(r"^\d+\.\s*", "", point)}</div>' 
                                               for point in points])
                        st.markdown(f"""
                        <div class="card feedback-section strengths">
                            <div class="section-header strengths-header">
                                <i class="fas fa-star"></i> Key Strengths
                            </div>
                            <div class="section-content">
                                {points_html}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            
            # Sentence Clarity Analysis
            if 'clarity_analysis' in st.session_state and st.session_state.clarity_analysis:
                readability_match = re.search(r'Readability Rating:\s*(Year \d+)', st.session_state.clarity_analysis, re.IGNORECASE)
                readability_rating = readability_match.group(1) if readability_match else "Not Available"
                
                analysis_lines = [line.strip() for line in st.session_state.clarity_analysis.split('\n') 
                                if line.strip() and not line.lower().startswith('readability')]
                formatted_content = '<br><br>'.join(analysis_lines)
                
                st.markdown(f"""
                <div class="card feedback-section clarity">
                    <div class="section-header clarity-header" style="color: #64B5F6;">
                        <i class="fas fa-align-left"></i> Sentence Clarity & Structure
                        <span style="margin-left: auto; font-size: 0.9em;">Readability: <b>{readability_rating}</b></span>
                    </div>
                    <div class="section-content markdown-body">
                        {formatted_content}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        
        with right_col:
            st.markdown(f'''
            <div class="card score-display">
                <div class="score-label">Suggested Score</div>
                <div class="score-value">{st.session_state.score}/6</div>
            </div>
            ''', unsafe_allow_html=True)
            
            if st.session_state.feedback:
                for section in sections:
                    if "Areas for Improvement" in section:
                        points = [p.strip() for p in section.split('\n')[1:] if p.strip()]
                        points_html = '\n'.join([f'<div class="feedback-item">{re.sub(r"^\d+\.\s*", "", point)}</div>' 
                                               for point in points])
                        st.markdown(f"""
                        <div class="card feedback-section improvements">
                            <div class="section-header improvements-header">
                                <i class="fas fa-exclamation-circle"></i> Areas for Improvement
                            </div>
                            <div class="section-content">
                                {points_html}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                
                if st.session_state.spelling_errors:
                    errors_html = '\n'.join([
                        f'<div class="feedback-item">'
                        f'<b>{error["word"]}</b> ({error["count"]} occurrence{"s" if error["count"] > 1 else ""})<br>'
                        f'Suggestions: {", ".join(error["suggestions"])}'
                        f'</div>'
                        for error in st.session_state.spelling_errors
                    ])
                    
                    st.markdown(f"""
                    <div class="card feedback-section spelling">
                        <div class="section-header spelling-header" style="color: #FFA726;">
                            <i class="fas fa-spell-check"></i> Spelling Check
                        </div>
                        <div class="section-content">
                            {errors_html if errors_html else '<div class="feedback-item">No spelling errors found.</div>'}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Reset button
        if st.button("Reset"):
            st.session_state.clear()
            st.rerun()

# Add notices at the bottom, outside all conditions
st.markdown("""
<div style='margin-top: 3rem; padding: 1.5rem; background-color: #1E1E1E; border-radius: 10px; border: 1px solid #2D2D2D;'>
    <p style='color: #9e9e9e; font-size: 0.9rem; margin-bottom: 1rem; border-bottom: 1px solid #2D2D2D; padding-bottom: 1rem;'>
        🤖 Powered by a <a href='https://huggingface.co/DanielHafezi/essayevaluator' target='_blank' style='color: #64B5F6;'>fine-tuned Phi-3.5 model</a>, specifically trained for essay evaluation.
    </p>
    <p style='color: #9e9e9e; font-size: 0.9rem; margin-bottom: 0.5rem;'>
        ⚠️ This is an automated evaluation tool and not a human teacher. Results should be used as guidance only.
    </p>
    <p style='color: #9e9e9e; font-size: 0.9rem;'>
        📝 Please review all suggestions in context and verify their appropriateness before applying them to your work.
    </p>
</div>
""", unsafe_allow_html=True) 