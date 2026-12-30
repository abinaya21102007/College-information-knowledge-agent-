"""
app.py - CampusAssist AI: College Information Knowledge Agent
-------------------------------------------------------------
Summary:
An interactive, 100% open-source Retrieval-Augmented Knowledge Agent built with
Streamlit, scikit-learn, Pandas, and Plotly. It answers student and applicant
questions on admissions, fees, scholarships, academics, hostels, library rules,
and placements using hybrid TF-IDF + tag-boosted retrieval with source citations,
confidence meters, academic calendar search, and live knowledge base editing.
"""

import pandas as pd
import streamlit as st
import plotly.express as px

from retrieval_engine import CollegeKnowledgeAgent

st.set_page_config(
    page_title="CampusAssist AI | College Knowledge Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_agent():
    return CollegeKnowledgeAgent(data_dir="data")


def main():
    agent = get_agent()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am **CampusAssist AI**, your institutional information knowledge agent. "
                    "Ask me anything about **admissions, tuition fees, scholarships, attendance rules, "
                    "hostels, library hours, placements, or academic deadlines**."
                ),
                "meta": None,
            }
        ]

    # Sidebar: Domain Filters, Quick Prompts & KB Summary
    with st.sidebar:
        st.title("🎓 CampusAssist AI")
        st.caption("Hybrid TF-IDF & Semantic Tag Knowledge Agent")
        st.divider()

        categories = ["All Categories"] + sorted({e["category"] for e in agent.entries})
        selected_category = st.selectbox(
            "Filter by Department / Topic",
            options=categories,
            index=0,
        )

        top_k = st.slider("Max Retrieved Sources", min_value=1, max_value=5, value=3)

        st.divider()
        st.markdown("**Sample Questions (Click to Ask)**")
        sample_prompts = [
            "What is the minimum attendance requirement for exams?",
            "Tell me about merit scholarships and tuition fees.",
            "What are the undergraduate admission eligibility criteria?",
            "What are the hostel curfew rules and facilities?",
            "When is the course add/drop deadline and mid-sem exam?",
            "How do campus placements and internships work?",
        ]
        queued_prompt = None
        for q in sample_prompts:
            if st.button(q, use_container_width=True):
                queued_prompt = q

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("KB Articles", len(agent.entries))
        col2.metric("Calendar Events", len(agent.calendar_df))

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = [st.session_state.messages[0]]
            st.rerun()

    # Main Title
    st.title("College Information Knowledge Agent")
    st.markdown(
        "Grounded institutional Q&A assistant with **source citations**, **confidence scoring**, "
        "**academic calendar lookup**, and **live knowledge base administration**."
    )

    tab_chat, tab_explorer, tab_calendar, tab_admin = st.tabs([
        "💬 Ask the Knowledge Agent",
        "📚 Knowledge Base Explorer",
        "📅 Academic Calendar",
        "🛠️ Add / Manage Knowledge",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Conversational Knowledge Agent
    # -------------------------------------------------------------------------
    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                meta = msg.get("meta")
                if meta:
                    if meta.get("calendar_hits"):
                        st.markdown("**Matching Academic Calendar Dates:**")
                        st.dataframe(
                            pd.DataFrame(meta["calendar_hits"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    if meta.get("matches"):
                        with st.expander(
                            f"View Retrieved Sources & Confidence ({meta['confidence']*100:.0f}% match)",
                            expanded=False,
                        ):
                            for m in meta["matches"]:
                                st.markdown(
                                    f"- **[{m['id']}] {m['question']}** *(Score: {m['score']*100:.1f}% | {m['category']})*  \n"
                                    f"  {m['answer']}"
                                )

        user_input = st.chat_input("Ask a question about admissions, fees, exams, hostels, placements...")
        active_query = queued_prompt or user_input

        if active_query:
            st.session_state.messages.append({"role": "user", "content": active_query, "meta": None})
            result = agent.query(active_query, category_filter=selected_category, top_k=top_k)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["response"],
                    "meta": result,
                }
            )
            st.rerun()

    # -------------------------------------------------------------------------
    # TAB 2: Knowledge Base Explorer & Analytics
    # -------------------------------------------------------------------------
    with tab_explorer:
        st.subheader("Institutional Knowledge Repository")
        search_kw = st.text_input("Filter articles by keyword", placeholder="e.g., scholarship, library, CGPA, curfew...")

        kb_df = pd.DataFrame(agent.entries)
        if search_kw.strip():
            mask = kb_df.apply(
                lambda r: search_kw.lower() in f"{r['question']} {r['answer']} {r['category']} {' '.join(r['tags'])}".lower(),
                axis=1,
            )
            kb_df = kb_df[mask]

        display_cols = ["id", "category", "question", "answer", "department", "contact_email", "last_updated"]
        st.dataframe(kb_df[display_cols], use_container_width=True, hide_index=True)

        # Category distribution chart
        cat_counts = pd.DataFrame(agent.entries)["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Articles"]
        fig = px.bar(
            cat_counts,
            x="Articles",
            y="Category",
            orientation="h",
            title="Knowledge Coverage by Department Category",
            color="Articles",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=340, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 3: Academic Calendar & Deadlines
    # -------------------------------------------------------------------------
    with tab_calendar:
        st.subheader("Academic Calendar & Key Institutional Deadlines")
        if not agent.calendar_df.empty:
            cal_cats = ["All"] + sorted(agent.calendar_df["category"].unique().tolist())
            sel_cal = st.selectbox("Filter Calendar Category", cal_cats)
            cal_view = (
                agent.calendar_df
                if sel_cal == "All"
                else agent.calendar_df[agent.calendar_df["category"] == sel_cal]
            )
            st.dataframe(cal_view, use_container_width=True, hide_index=True)
        else:
            st.info("No academic calendar file found in `data/academic_calendar.csv`.")

    # -------------------------------------------------------------------------
    # TAB 4: Live Knowledge Base Manager
    # -------------------------------------------------------------------------
    with tab_admin:
        st.subheader("Add New FAQ / Policy to Knowledge Base")
        st.markdown("New entries are saved immediately to `data/college_knowledge_base.json` and indexed for live Q&A.")

        with st.form("add_kb_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            new_cat = c1.selectbox(
                "Category",
                options=[
                    "Admissions & Eligibility",
                    "Fees & Scholarships",
                    "Academics & Exams",
                    "Hostel & Campus Life",
                    "Library & Labs",
                    "Placements & Internships",
                    "Student Support & IT",
                ],
            )
            new_dept = c2.text_input("Responsible Department", value="Office of Academic Affairs")
            new_question = st.text_input("Question / Policy Title", placeholder="e.g., What is the procedure for applying for a bonafide certificate?")
            new_answer = st.text_area("Official Answer / Policy Details", height=120)
            c3, c4 = st.columns(2)
            new_tags = c3.text_input("Search Tags (comma-separated)", placeholder="bonafide, certificate, student portal, admin")
            new_email = c4.text_input("Contact Email", value="support@campus-portal.edu")

            submitted = st.form_submit_button("💾 Save & Index Knowledge Entry")
            if submitted:
                if not new_question.strip() or not new_answer.strip():
                    st.error("Both Question and Official Answer are required.")
                else:
                    created = agent.add_entry(
                        category=new_cat,
                        question=new_question,
                        answer=new_answer,
                        tags=new_tags.split(","),
                        department=new_dept,
                        contact_email=new_email,
                    )
                    st.success(f"Saved and indexed entry **{created['id']}**! You can now query it in the chat tab.")


if __name__ == "__main__":
    main()
