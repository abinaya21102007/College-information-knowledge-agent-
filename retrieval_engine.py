"""
retrieval_engine.py
Implements a self-contained, zero-API-key hybrid retrieval engine combining
TF-IDF cosine similarity (unigrams + bigrams) with keyword tag boosting
and structured academic calendar filtering.
"""

import json
import os
import re
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def normalize_text(text: str) -> str:
    """Lowercases and cleans punctuation while preserving numbers and academic terms."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\+\-%]", " ", text)
    return re.sub(r"\s+", " ", text)


class CollegeKnowledgeAgent:
    """
    Hybrid Retrieval-Augmented Knowledge Agent for institutional FAQs,
    policies, department contacts, and academic calendar events.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.kb_path = os.path.join(data_dir, "college_knowledge_base.json")
        self.cal_path = os.path.join(data_dir, "academic_calendar.csv")
        self.entries: List[Dict[str, Any]] = []
        self.calendar_df: pd.DataFrame = pd.DataFrame()
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_matrix = None
        self.reload()

    def reload(self):
        """Loads knowledge base entries and fits the TF-IDF retrieval index."""
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.entries = json.load(f)

        if os.path.exists(self.cal_path):
            self.calendar_df = pd.read_csv(self.cal_path)

        corpus = []
        for item in self.entries:
            tags_str = " ".join(item.get("tags", []))
            # Weight question and tags more heavily in the indexed representation
            combined = (
                f"{item['question']} {item['question']} "
                f"{item['category']} {tags_str} {tags_str} "
                f"{item['answer']}"
            )
            corpus.append(normalize_text(combined))

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def add_entry(
        self,
        category: str,
        question: str,
        answer: str,
        tags: List[str],
        department: str,
        contact_email: str,
    ) -> Dict[str, Any]:
        """Adds a new FAQ entry to the JSON knowledge base and rebuilds the search index."""
        new_id = f"USR-{len(self.entries) + 1:03d}"
        entry = {
            "id": new_id,
            "category": category.strip(),
            "question": question.strip(),
            "answer": answer.strip(),
            "tags": [t.strip().lower() for t in tags if t.strip()],
            "department": department.strip() or "General Administration",
            "contact_email": contact_email.strip() or "info@campus-portal.edu",
            "last_updated": pd.Timestamp.now().strftime("%Y-%m-%d"),
        }
        self.entries.append(entry)
        with open(self.kb_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)
        self.reload()
        return entry

    def query(
        self,
        user_query: str,
        category_filter: str = "All Categories",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Retrieves the most relevant knowledge base articles and matching calendar dates,
        synthesizing a grounded response with confidence scoring and citations.
        """
        cleaned_q = normalize_text(user_query)
        if not cleaned_q:
            return {
                "response": "Please enter a question about admissions, fees, scholarships, exams, hostels, library, or placements.",
                "confidence": 0.0,
                "matches": [],
                "calendar_hits": [],
            }

        q_vec = self.vectorizer.transform([cleaned_q])
        base_scores = cosine_similarity(q_vec, self.doc_matrix).flatten()

        # Apply exact tag overlap boost and optional category filter
        query_tokens = set(cleaned_q.split())
        boosted_scores = np.zeros_like(base_scores)

        for idx, item in enumerate(self.entries):
            if category_filter != "All Categories" and item["category"] != category_filter:
                boosted_scores[idx] = -1.0
                continue

            tag_tokens = set(normalize_text(" ".join(item.get("tags", []))).split())
            overlap = len(query_tokens.intersection(tag_tokens))
            tag_boost = min(0.22, overlap * 0.055)
            boosted_scores[idx] = base_scores[idx] + tag_boost

        ranked_indices = np.argsort(boosted_scores)[::-1]
        matches = []
        for idx in ranked_indices[:top_k]:
            score = float(boosted_scores[idx])
            if score > 0.06:
                record = dict(self.entries[idx])
                record["score"] = min(1.0, score)
                matches.append(record)

        # Also check academic calendar events for date- or deadline-related queries
        calendar_hits = []
        if not self.calendar_df.empty:
            for _, row in self.calendar_df.iterrows():
                event_tokens = set(normalize_text(f"{row['event']} {row['category']}").split())
                if len(query_tokens.intersection(event_tokens)) >= 1 and any(
                    kw in query_tokens for kw in {"date", "dates", "deadline", "when", "schedule", "calendar", "exam", "semester", "registration", "placement", "scholarship"}
                ):
                    calendar_hits.append(row.to_dict())

        if not matches and not calendar_hits:
            return {
                "response": (
                    "I could not find an exact policy match in the current knowledge base for that query. "
                    "Try rephrasing with keywords like **admissions, tuition fees, scholarships, attendance, hostel, library, or placements**, "
                    "or add a new entry in the **Knowledge Base Manager** tab."
                ),
                "confidence": 0.0,
                "matches": [],
                "calendar_hits": [],
            }

        # Synthesize grounded primary response from top match(es)
        if matches:
            primary = matches[0]
            confidence = primary["score"]
            response_parts = [primary["answer"]]
            if len(matches) > 1 and matches[1]["score"] >= 0.28:
                response_parts.append(
                    f"**Related Policy ({matches[1]['category']}):** {matches[1]['answer']}"
                )
            response_parts.append(
                f"*Department Contact:* **{primary['department']}** (`{primary['contact_email']}`) • *Source ID:* `{primary['id']}`"
            )
            synthesized = "\n\n".join(response_parts)
        else:
            confidence = 0.65
            synthesized = "Here are the matching upcoming dates from the institutional Academic Calendar:"

        return {
            "response": synthesized,
            "confidence": confidence,
            "matches": matches,
            "calendar_hits": calendar_hits,
        }
