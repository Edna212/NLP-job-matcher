"""
NLP Job Matcher — Streamlit App
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import os
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Job Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-title { font-size: 2.4rem; font-weight: 700; color: #1a1a2e; margin-bottom: 0; }
    .subtitle   { color: #666; font-size: 1rem; margin-top: 0.2rem; margin-bottom: 1.5rem; }
    .match-card {
        border: 1px solid #e0e0e0; border-radius: 12px;
        padding: 1rem 1.2rem; margin-bottom: 0.8rem;
        background: white; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .score-pill {
        display: inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 0.8rem; font-weight: 600; color: white;
    }
    .score-high { background: #27ae60; }
    .score-med  { background: #f39c12; }
    .score-low  { background: #e74c3c; }
    .stProgress > div > div { background-color: #3b82f6 !important; }
    div[data-testid="stTextArea"] textarea { font-family: 'Inter', sans-serif; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s.,;:()-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


@st.cache_resource(show_spinner="Loading embedding model…")
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')


@st.cache_data(show_spinner="Loading job dataset…")
def load_jobs():
    artifact = Path('./artifacts/job_embeddings.pkl')
    if artifact.exists():
        with open(artifact, 'rb') as f:
            data = pickle.load(f)
        return data['df'], data['embeddings']

    # Fallback: built-in sample data
    sample = [
        {"job_title": "Data Scientist",
         "job_description": "We are looking for a Data Scientist with expertise in Python, machine learning, deep learning frameworks (PyTorch, TensorFlow), NLP, and statistical modelling. Experience with pandas, scikit-learn, and SQL required."},
        {"job_title": "Software Engineer",
         "job_description": "Seeking a backend Software Engineer proficient in Python or Java, RESTful APIs, microservices, Docker, Kubernetes, and cloud platforms (AWS/GCP). CI/CD and agile experience required."},
        {"job_title": "ML Engineer",
         "job_description": "ML Engineer with hands-on experience in model deployment, MLOps, feature engineering, Airflow, Spark, and familiarity with LLMs and transformer architectures."},
        {"job_title": "Product Manager",
         "job_description": "Product Manager to lead roadmap planning, stakeholder communication, Agile/Scrum, user research, A/B testing, and data-driven decision making."},
        {"job_title": "Data Analyst",
         "job_description": "Data Analyst skilled in SQL, Excel, Tableau or Power BI. Build dashboards, clean data, present insights. Python or R experience preferred."},
        {"job_title": "DevOps Engineer",
         "job_description": "DevOps Engineer skilled in Linux, bash, Docker, Kubernetes, Terraform, Jenkins, GitHub Actions, and AWS cloud infrastructure."},
        {"job_title": "NLP Research Scientist",
         "job_description": "NLP Research Scientist to develop language models. Deep knowledge of transformer architectures, BERT, GPT, fine-tuning, NER, and information retrieval."},
        {"job_title": "Frontend Developer",
         "job_description": "Frontend Developer proficient in React, TypeScript, HTML/CSS, REST APIs, responsive design, and component-based architecture."},
        {"job_title": "Cloud Architect",
         "job_description": "Cloud Architect with expertise in AWS/Azure/GCP, infrastructure-as-code, security, networking, and designing scalable distributed systems."},
        {"job_title": "Cybersecurity Analyst",
         "job_description": "Cybersecurity Analyst with experience in threat detection, SIEM tools, penetration testing, incident response, and security compliance frameworks."},
    ]
    df = pd.DataFrame(sample)
    return df, None   # embeddings computed on first use


def get_job_embeddings(df_jobs, model):
    """Return cached embeddings, computing if not yet done."""
    artifact = Path('./artifacts/job_embeddings.pkl')
    if artifact.exists():
        with open(artifact, 'rb') as f:
            return pickle.load(f)['embeddings']
    return model.encode(df_jobs['job_description'].apply(clean_text).tolist(), show_progress_bar=False)


def score_color_class(score_pct: float) -> str:
    if score_pct >= 60:
        return "score-high"
    elif score_pct >= 40:
        return "score-med"
    return "score-low"


def match_resume(resume_text: str, job_embeddings, df_jobs, model, top_k: int = 5):
    from sklearn.metrics.pairwise import cosine_similarity
    emb = model.encode([clean_text(resume_text)])
    scores = cosine_similarity(emb, job_embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = df_jobs.iloc[top_idx].copy()
    results['score'] = scores[top_idx]
    results['match_pct'] = (results['score'] * 100).round(1)
    return results.reset_index(drop=True)


def extract_pdf_text(uploaded_file) -> str:
    """Extract text from uploaded PDF."""
    try:
        import pdfplumber
        import io
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except ImportError:
        return "[pdfplumber not installed — paste your CV text below instead]"
    except Exception as e:
        return f"[PDF parse error: {e}]"


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    top_k = st.slider("Top matches to show", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown("### 📦 Dataset")
    st.markdown("""
**Jobs dataset:**  
[kshitizregmi/jobs-and-job-description](https://www.kaggle.com/datasets/kshitizregmi/jobs-and-job-description)

**Resumes dataset:**  
[jillanisofttech/updated-resume-dataset](https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset)

After downloading, run the Jupyter notebook first to generate `./artifacts/` embeddings.
""")
    st.markdown("---")
    st.markdown("### 🤖 Model")
    st.markdown("`all-MiniLM-L6-v2`  \n384-dim · Fast · Accurate")
    st.markdown("---")
    st.caption("Built with sentence-transformers · Streamlit")


# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-title">🎯 NLP Job Matcher</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Paste a CV or job description — get instant semantic matches powered by sentence embeddings</p>', unsafe_allow_html=True)

# Load resources
model = load_model()
df_jobs, _ = load_jobs()
job_embeddings = get_job_embeddings(df_jobs, model)

# Tabs
tab1, tab2, tab3 = st.tabs(["📄 Match CV → Jobs", "🔍 Match Job → CVs", "📊 Dataset Explorer"])

# ── Tab 1: CV → Jobs ──────────────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("#### Upload or paste your CV")

        uploaded = st.file_uploader("Upload CV (PDF)", type=["pdf"], key="cv_upload")
        cv_text = ""
        if uploaded:
            cv_text = extract_pdf_text(uploaded)
            st.success(f"PDF loaded — {len(cv_text.split())} words extracted")

        cv_text = st.text_area(
            "Or paste CV text here",
            value=cv_text if cv_text else (
                "Python developer with 3 years experience in data science and machine learning. "
                "Proficient in pandas, scikit-learn, TensorFlow, PyTorch, and SQL. "
                "Built NLP models for text classification and named entity recognition. "
                "MSc Data Science from UCL. Experience with model deployment and MLOps."
            ),
            height=280,
            placeholder="Paste your CV / resume text…",
            key="cv_text"
        )

        run_btn = st.button("🔍 Find Matching Jobs", type="primary", use_container_width=True)

    with col2:
        st.markdown("#### Top job matches")
        if run_btn or cv_text:
            if len(cv_text.strip()) < 30:
                st.warning("Please enter more text (at least a few sentences).")
            else:
                with st.spinner("Computing similarity…"):
                    results = match_resume(cv_text, job_embeddings, df_jobs, model, top_k=top_k)

                for _, row in results.iterrows():
                    pct = row['match_pct']
                    pill_cls = score_color_class(pct)
                    with st.container():
                        st.markdown(f"""
<div class="match-card">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px">
    <strong style="font-size:1rem">{row['job_title']}</strong>
    <span class="score-pill {pill_cls}">{pct}% match</span>
  </div>
  <div style="margin-bottom:6px">
""", unsafe_allow_html=True)
                        st.progress(int(pct))
                        with st.expander("View job description"):
                            st.write(row['job_description'])
        else:
            st.info("Enter your CV on the left and click **Find Matching Jobs**.")


# ── Tab 2: Job → CVs ──────────────────────────────────────────────────────────
with tab2:
    from sklearn.metrics.pairwise import cosine_similarity

    st.markdown("#### Paste a job description to find the best-matching resumes")
    jd_text = st.text_area(
        "Job description",
        height=200,
        value=(
            "Looking for a Data Scientist with strong Python, machine learning, and NLP skills. "
            "Must have experience with scikit-learn, pandas, SQL, and at least one deep learning framework. "
            "Familiarity with model deployment and cloud platforms preferred."
        ),
        placeholder="Paste a job description here…",
        key="jd_text"
    )

    if st.button("🔍 Find Matching Resumes", type="primary"):
        if len(jd_text.strip()) < 30:
            st.warning("Please enter a longer job description.")
        else:
            # Check if resume embeddings exist
            artifact = Path('./artifacts/resume_embeddings.pkl')
            if not artifact.exists():
                st.info(
                    "Resume embeddings not found. Run the Jupyter notebook first "
                    "(`Step 9: Save embeddings`) to generate `./artifacts/resume_embeddings.pkl`."
                )
            else:
                with open(artifact, 'rb') as f:
                    res_data = pickle.load(f)
                res_embeddings = res_data['embeddings']
                df_resumes = res_data['df']

                with st.spinner("Computing similarity…"):
                    jd_emb = model.encode([clean_text(jd_text)])
                    scores = cosine_similarity(jd_emb, res_embeddings)[0]
                    top_idx = np.argsort(scores)[::-1][:top_k]

                for rank, idx in enumerate(top_idx, 1):
                    pct = round(float(scores[idx]) * 100, 1)
                    pill_cls = score_color_class(pct)
                    cat = df_resumes.iloc[idx].get('category', f'Resume #{idx}')
                    resume_snippet = str(df_resumes.iloc[idx].get('resume', ''))[:300]
                    st.markdown(f"""
<div class="match-card">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px">
    <strong>#{rank} · {cat}</strong>
    <span class="score-pill {pill_cls}">{pct}% match</span>
  </div>
""", unsafe_allow_html=True)
                    st.progress(int(pct))
                    with st.expander("View resume snippet"):
                        st.write(resume_snippet + ("…" if len(resume_snippet) == 300 else ""))


# ── Tab 3: Dataset Explorer ───────────────────────────────────────────────────
with tab3:
    st.markdown("#### Job postings in dataset")
    st.dataframe(df_jobs[['job_title', 'job_description']], use_container_width=True, height=380)

    st.markdown("#### Similarity heatmap (all jobs vs all jobs)")
    import matplotlib.pyplot as plt
    import seaborn as sns

    self_sim = cosine_similarity(job_embeddings)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(
        self_sim,
        annot=True, fmt='.2f', cmap='Blues',
        xticklabels=df_jobs['job_title'].tolist(),
        yticklabels=df_jobs['job_title'].tolist(),
        ax=ax
    )
    ax.set_title('Job–Job Semantic Similarity', fontsize=12)
    plt.xticks(rotation=40, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
