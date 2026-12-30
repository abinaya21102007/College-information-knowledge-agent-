# CampusAssist AI — College Information Knowledge Agent

An interactive, retrieval-augmented conversational knowledge agent that answers student, applicant, and parent questions across admissions, tuition fees, scholarships, academic rules, hostel facilities, library services, placements, and key deadlines. Built with 100% free, open-source Python libraries and zero external API dependencies.

## Overview

CampusAssist AI uses a hybrid retrieval pipeline combining **TF-IDF n-gram cosine similarity** (`scikit-learn`) with **semantic tag overlap boosting** and structured **academic calendar lookup**. Every answer is grounded directly in the institutional knowledge base with transparent confidence scores, department contact details, and source document citations.

## Key Features

- **Conversational Q&A Interface:** Natural language chat interface with one-click sample prompts, department topic filters, and expandable source attribution cards.
- **Hybrid Retrieval Engine:** Combines unigram/bigram TF-IDF vectorization with keyword tag boosting and date-aware academic calendar matching.
- **Knowledge Base Explorer:** Searchable repository of institutional policies with visual coverage analytics across departments.
- **Academic Calendar Viewer:** Filterable schedule of registration dates, add/drop deadlines, exams, and placement drives.
- **Live Knowledge Base Administration:** Add new FAQs and policy records through the UI—entries are persisted to JSON and re-indexed in real time.

## Tech Stack

- **Frontend / UI:** Streamlit, Plotly
- **Information Retrieval & NLP:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), NumPy
- **Data Management:** Pandas, JSON, CSV

## Project Structure

```text
college_info_knowledge_agent/
├── app.py                              # Main Streamlit conversational UI & admin dashboard
├── retrieval_engine.py                 # Hybrid TF-IDF + tag-boosted knowledge retrieval engine
├── requirements.txt                    # Open-source Python dependencies
├── README.md                           # Project documentation
└── data/
    ├── college_knowledge_base.json     # Structured institutional FAQ & policy dataset
    └── academic_calendar.csv           # Academic dates & deadline schedule
```

## Setup & Run Instructions

1. **Extract the archive and enter the project directory:**
   ```bash
   unzip college_info_knowledge_agent.zip
   cd college_info_knowledge_agent
   ```

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL printed in your terminal (default: `http://localhost:8501`).
