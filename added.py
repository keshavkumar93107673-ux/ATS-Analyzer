import streamlit as st
import matplotlib.pyplot as plt
from sklearn .feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk import pos_tag

import sys

sys.stdout.reconfigure(encoding="utf-8")


from google import genai

api_key = st.secrets.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY in .streamlit/secrets.toml")
    st.stop()

client = genai.Client(api_key=api_key)

# Download NLTK resources

nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger_eng")


                    # Page Setup

st.set_page_config(page_title="Resume Job Match Scorer",page_icon="📄",layout="wide")

st.markdown("""
Upload your resume (PDF) and paste a job description to see how well they match!  
This tool uses **TF-IDF + Cosine Similarity** to analyze your resume against job requirements.
""")

with st.sidebar:
    st.header("About")
    st.info("""
    This tool helps you:
    - Measures how your resume matches a job description
    - Identify important job keywords
    - Improve your reseume based on missing terms
    """)
    st.header("How It works")
    st.write("""
    1. Upload your resume (PDF)
    2. Paste the job description
    3. Click **Analyze Match**
    4. Review score & suggetion
    """)



                # helper function


def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reder=PyPDF2.PdfReader(uploaded_file)
        text=""
        for page in pdf_reder.pages:
            text=text+page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF:{e}")
        return ""
    
    
def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-zA-Z\s]','',text)
    text=re.sub(r'\s+',' ',text).strip()
    return text


def  remove_stopwords(text):
    stop_words=set(stopwords.words('english'))
    words=word_tokenize(text)
    return " ".join([word for word in words if word not in stop_words])


def calculate_similarity(resume_text,job_description):
    resume_processed=remove_stopwords(clean_text(resume_text))
    job_processed=remove_stopwords(clean_text(job_description))
    vectorizer=TfidfVectorizer()
    tfidf_matrix=vectorizer.fit_transform([resume_processed,job_processed])
    score=cosine_similarity(tfidf_matrix[0:1],tfidf_matrix[1:2])[0][0]*100
    return round(score,2),resume_processed,job_processed




                    # Main aap

def main():

    uploaded_file = st.file_uploader(
        "Upload your resume (PDF)",
        type=["pdf"]
    )

    job_description = st.text_area(
        "Paste the job description",
        height=200
    )

    # -----------------------------
    # Analyze Resume Button
    # -----------------------------

    if st.button("Analyze Match"):

        if not uploaded_file:
            st.warning("Please upload your resume.")
            return

        if not job_description.strip():
            st.warning("Please paste the job description.")
            return

        with st.spinner("Analyzing your resume..."):

            resume_text = extract_text_from_pdf(uploaded_file)

            if not resume_text.strip():
                st.error(
                    "Could not extract text from this PDF. "
                    "Please try another PDF."
                )
                return

            try:

                # Calculate similarity
                similarity_score, resume_processed, job_processed = calculate_similarity(
                    resume_text,
                    job_description
                )

                # Save everything in session state
                st.session_state.resume_text = resume_text
                st.session_state.job_description = job_description
                st.session_state.similarity_score = similarity_score
                st.session_state.resume_processed = resume_processed
                st.session_state.job_processed = job_processed

                # Reset chat when a new resume is analyzed
                st.session_state.messages = []

                st.success("Resume analyzed successfully!")

            except Exception as e:
                st.error("Error while analyzing the resume.")
                st.exception(e)
                return

    # =====================================================
    # SHOW RESULTS
    # This is OUTSIDE the button so Streamlit does not
    # remove the results when the user sends a chat message.
    # =====================================================

    if "similarity_score" in st.session_state:

        similarity_score = st.session_state.similarity_score
        resume_text = st.session_state.resume_text
        resume_processed = st.session_state.resume_processed
        job_processed = st.session_state.job_processed

        # -----------------------------
        # Results
        # -----------------------------

        st.divider()

        st.subheader("📊 Results")

        st.metric(
            "Match Score",
            f"{similarity_score:.2f}%"
        )

        # -----------------------------
        # Match Bar
        # -----------------------------

        fig, ax = plt.subplots(figsize=(8, 0.8))

        colors = ['#EF4444', '#7C3AED', '#22C55E']

        color_index = min(
            int(similarity_score // 33),
            2
        )

        ax.barh(
            [0],
            [similarity_score],
            color=colors[color_index]
        )

        ax.set_xlim(0, 100)
        ax.set_xlabel("Match Percentage")
        ax.set_yticks([])
        ax.set_title("Resume vs Job Description")

        st.pyplot(fig)

        plt.close(fig)

        # -----------------------------
        # Match Status
        # -----------------------------

        if similarity_score < 40:

            st.warning(
                "Low Match — consider tailoring your resume "
                "more closely to the job description."
            )

        elif similarity_score < 70:

            st.info(
                "Good Match — your resume aligns fairly well "
                "with the job description."
            )

        else:

            st.success(
                "Excellent Match — your resume strongly aligns "
                "with the job description."
            )

        # =================================================
        # Resume Statistics
        # =================================================

        st.subheader("📄 Resume Statistics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Words",
            len(resume_text.split())
        )

        col2.metric(
            "Characters",
            len(resume_text)
        )

        col3.metric(
            "Unique Words",
            len(set(resume_processed.split()))
        )

        # =================================================
        # Keyword Analysis
        # =================================================

        st.subheader("🔍 Keyword Analysis")

        resume_words = set(resume_processed.split())
        job_words = set(job_processed.split())

        # Words present in job description but missing
        # from the resume
        missing_keywords = sorted(
            job_words - resume_words
        )

        # Common keywords
        matched_keywords = sorted(
            resume_words.intersection(job_words)
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write("### ✅ Matched Keywords")

            if matched_keywords:

                st.write(
                    ", ".join(matched_keywords[:30])
                )

            else:

                st.write("No strong keyword matches found.")

        with col2:

            st.write("### ⚠️ Missing Keywords")

            if missing_keywords:

                st.write(
                    ", ".join(missing_keywords[:30])
                )

            else:

                st.write(
                    "No major missing keywords detected."
                )

        # =================================================
        # Extracted Resume
        # =================================================

        with st.expander("📄 View Extracted Resume"):

            st.text(resume_text)

        # =================================================
        # Gemini Chat
        # =================================================

        st.divider()

        st.subheader("💬 Ask Gemini")

        st.caption(
            "Ask questions about your resume, job description, "
            "missing skills, ATS score, or how to improve your resume."
        )

        # Initialize chat history
        if "messages" not in st.session_state:

            st.session_state.messages = []

        # Display previous messages
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

        # Chat input
        user_input = st.chat_input(
            "Ask Gemini about your resume..."
        )

        if user_input:

            # Show user message
            with st.chat_message("user"):

                st.markdown(user_input)

            # Save user message
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": user_input
                }
            )

            # Gemini prompt
            prompt = f"""
You are an expert ATS Resume Analyzer and Career Coach.

Your job is to help the user understand and improve
their resume based on the provided job description.

Rules:

1. If the user simply says hello or greets you,
   greet them naturally.

2. If the user asks about their resume,
   use the resume provided below.

3. If the user asks about the job,
   use the job description provided below.

4. If the user asks how to improve their resume,
   provide specific and practical suggestions.

5. Never invent experience, skills, education,
   achievements, companies, or qualifications
   that are not present in the resume.

6. If information is missing, clearly tell the user.

7. Keep answers clear, useful, and professional.

--------------------------------
RESUME
--------------------------------

{resume_text}

--------------------------------
JOB DESCRIPTION
--------------------------------

{st.session_state.job_description}

--------------------------------
CURRENT MATCH SCORE
--------------------------------

{similarity_score:.2f}%

--------------------------------
MATCHED KEYWORDS
--------------------------------

{", ".join(matched_keywords[:50])}

--------------------------------
MISSING KEYWORDS
--------------------------------

{", ".join(missing_keywords[:50])}

--------------------------------
USER QUESTION
--------------------------------

{user_input}

--------------------------------
ANSWER
--------------------------------
"""

            try:

                with st.chat_message("assistant"):

                    with st.spinner("Gemini is thinking..."):

                        response = client.models.generate_content(
                            model="gemini-3-flash-preview",
                            contents=prompt
                        )

                        answer = response.text

                    st.markdown(answer)

                # Save Gemini response
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                st.error(
                    "Unable to get a response from Gemini."
                )

                st.exception(e)

        # =================================================
        # Clear Chat Button
        # =================================================

        if st.session_state.messages:

            if st.button("🗑️ Clear Chat"):

                st.session_state.messages = []

                st.rerun()


if __name__ == "__main__":
    main()
```[cite: 5]

### 2. `llm_2.py` (replace full file)

```python
import sys

sys.stdout.reconfigure(encoding="utf-8")


import os
from google import genai

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=api_key)

print("say exit if want to end the conversation!!!!")

while True:
    
    text=input("you: ").strip()

    if text.lower()=="exit":
        print("Goodbye!!!!")
        
        break




    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=text
        )

        print("gemini: " ,response.text)
        print()


    except Exception as e:
        print(type(e))
        print(e)
```[cite: 7]

### 3. `.gitignore` and `.streamlit/secrets.toml` (exact contents)

* **`.gitignore`** (in `Resume analyzer`):
  ```gitignore
  .streamlit/secrets.toml
  __pycache__/
  *.pyc