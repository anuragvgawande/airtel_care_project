"""app.py - the care console. Run it with: streamlit run app.py (local only)."""
import json

import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import Index, answer


@st.cache_resource
def load_assistant():
    """Build the chunk store once, using the configuration chosen in outputs/rag_choice.json."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    articles = pd.read_csv("data/kb_articles.csv")
    return Index(articles, choice["strategy"]), choice


index, choice = load_assistant()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Care desk assistant")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked (" + decision + ")"
    else:
        reply = answer(index, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in reversed(st.session_state.history):
    st.sidebar.markdown("%s  \n*%s*" % (item["question"], item["outcome"]))
    st.sidebar.divider()