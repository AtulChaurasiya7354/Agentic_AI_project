"""
Streamlit UI for the LinkedIn Post Generator agent.

This file does NOT modify linkedin_agent.py in any way.
It loads the graph-building portion of that file (everything up to and
including `app = graph.compile()`) at runtime and executes it in an
isolated namespace. This is necessary because linkedin_agent.py ends
with an interactive `input()` prompt and a console `app.invoke(...)`
call -- code that must never run when this module is imported by
Streamlit. Slicing the source string at the `app = graph.compile()`
line means that trailing interactive block is simply never included,
so it can never execute, while every line of actual logic (state,
prompts, nodes, edges, graph) runs completely unchanged.
"""

import os
import streamlit as st

AGENT_FILE = os.path.join(os.path.dirname(__file__), "linkedin_agent.py")
SPLIT_MARKER = "app = graph.compile()"


@st.cache_resource(show_spinner=False)
def load_agent():
    """Exec the original file's source up through graph compilation."""
    with open(AGENT_FILE, "r", encoding="utf-8") as f:
        source = f.read()

    if SPLIT_MARKER not in source:
        raise RuntimeError(
            f"Could not find '{SPLIT_MARKER}' in {AGENT_FILE}. "
            "The original file structure may have changed."
        )

    idx = source.index(SPLIT_MARKER) + len(SPLIT_MARKER)
    graph_source = source[:idx]

    namespace = {"__name__": "linkedin_agent_graph"}
    exec(compile(graph_source, AGENT_FILE, "exec"), namespace)
    return namespace["app"]


st.set_page_config(page_title="LinkedIn Post Generator", page_icon="📝", layout="centered")

st.title("📝 LinkedIn Post Generator")
st.caption("Writer + Reviewer agent loop, powered by your existing LangGraph pipeline.")

with st.sidebar:
    st.subheader("Environment")
    st.markdown(
        "This app relies on the same `.env` file / environment variables "
        "your original script uses:\n\n"
        "- `MISTRAL_API_KEY`\n"
        "- `GROQ_API_KEY`\n"
        "- `TAVILY_API_KEY`"
    )
    missing = [
        k for k in ["MISTRAL_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"]
        if not os.environ.get(k)
    ]
    if missing:
        st.warning("Missing from environment: " + ", ".join(missing))
    else:
        st.success("All required API keys detected.")

# Load (and cache) the compiled graph. Any import/env error surfaces here.
try:
    app = load_agent()
    load_error = None
except Exception as e:  # noqa: BLE001
    app = None
    load_error = e

if load_error:
    st.error(f"Failed to load the agent graph: {load_error}")
    st.stop()

topic = st.text_input("What topic do you want a LinkedIn post about?", placeholder="e.g. the rise of agentic AI in 2026")

generate_clicked = st.button("Generate post", type="primary", disabled=not topic.strip())

if generate_clicked:
    initial_state = {
        "topic": topic.strip(),
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "attempt": 0,
    }

    progress_box = st.status("Running writer → reviewer loop...", expanded=True)
    final_state = None

    try:
        # Stream node-by-node so the user can watch each attempt happen live.
        for step in app.stream(initial_state, stream_mode="values"):
            final_state = step
            attempt = step.get("attempt", 0)
            draft = step.get("draft", "")
            feedback = step.get("review_feedback", "")
            approved = step.get("is_approved", False)

            if draft:
                progress_box.write(f"**Attempt {attempt} draft generated.**")
            if feedback:
                verdict = "✅ APPROVED" if approved else "❌ REJECTED"
                progress_box.write(f"**Attempt {attempt} review:** {verdict}")
                progress_box.write(feedback)

        progress_box.update(label="Done", state="complete", expanded=False)
    except Exception as e:  # noqa: BLE001
        progress_box.update(label="Failed", state="error")
        st.error(f"The agent run failed: {e}")
        st.stop()

    if final_state:
        st.subheader("Final LinkedIn Post")
        st.markdown(final_state.get("draft", "*(no draft produced)*"))

        col1, col2 = st.columns(2)
        col1.metric("Total attempts", final_state.get("attempt", 0))
        col2.metric("Approved", "Yes" if final_state.get("is_approved") else "No")

        if not final_state.get("is_approved"):
            st.info("Max attempts reached without approval. Last reviewer feedback:")
            st.write(final_state.get("review_feedback", ""))

        st.download_button(
            "Download post as .txt",
            data=final_state.get("draft", ""),
            file_name="linkedin_post.txt",
            mime="text/plain",
        )
else:
    st.info("Enter a topic above and click **Generate post** to start.")
    