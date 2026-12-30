"""Small web demo. Run:  streamlit run app_streamlit.py"""
import json

import streamlit as st

import config
from agent import EnergyAgent

st.set_page_config(page_title="Energy Docs Agent", page_icon="⚡")
st.title("⚡ Energy Docs Agent")
st.caption(f"RAG + tool-calling agent · model: {config.CHAT_MODEL}")


@st.cache_resource
def get_agent():
    return EnergyAgent()


agent = get_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []   # for display
    st.session_state.history = []    # for the model

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("trace"):
            with st.expander("How the agent got here"):
                st.code(m["trace"], language="json")

if q := st.chat_input("Ask about energy saving, tariffs, costs..."):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            r = agent.ask(q, st.session_state.history)
        st.session_state.history = agent.last_contents
        st.markdown(r.answer)
        trace = json.dumps(
            {"tool_calls": [{"name": t["name"], "args": t["args"]} for t in r.tool_calls],
             "steps": r.steps, "latency_s": r.latency_s,
             "tokens": {"input": r.input_tokens, "output": r.output_tokens},
             "cost_usd": r.cost_usd},
            ensure_ascii=False, indent=2)
        with st.expander("How the agent got here"):
            st.code(trace, language="json")
    st.session_state.messages.append({"role": "assistant", "content": r.answer, "trace": trace})

with st.sidebar:
    if st.button("Clear conversation"):
        st.session_state.messages, st.session_state.history = [], []
        st.rerun()
