import os
import uuid
from typing import TypedDict, Annotated

import streamlit as st
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv

load_dotenv()

# ----------------------------------------------------------------------------
# ORIGINAL GRAPH LOGIC (unchanged from humanintheloop.py)
# ----------------------------------------------------------------------------

writer_llm = ChatMistralAI(model="mistral-small-2603", temperature=0.7)


class State(TypedDict):
    topic: str
    messages: Annotated[list, add_messages]
    draft: str
    review_feedback: str
    is_approved: bool
    attempt: int


WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Write engaging, professional "
    "LinkedIn posts about the given topic. "
    "Rules: strong hook in the first line, one clear takeaway, easy to skim "
    "with short paragraphs, roughly 150-200 words, end with an engaging "
    "question or CTA, no hashtags. "
    "If you receive feedback on a previous draft, address every point carefully."
)


def writer_node(state: State) -> dict:
    """Writes (or rewrites) the LinkedIn post."""
    attempt = state.get("attempt", 0) + 1
    topic = state["topic"]
    previous_feedback = state.get("review_feedback", "")

    print(f"\n[Attempt {attempt}] Writer is drafting the post...")

    if attempt == 1:
        user_message = f"Write a LinkedIn post on this topic: {topic}"
    else:
        user_message = (
            f"Your previous draft on '{topic}' was rejected.\n\n"
            f"Reviewer feedback:\n{previous_feedback}\n\n"
            f"Write a NEW improved LinkedIn post that fixes every issue mentioned."
        )

    messages = [("system", WRITER_SYSTEM_PROMPT), ("human", user_message)]
    response = writer_llm.invoke(messages)

    draft = response.content
    print(f"\n[Draft ready]\n{'-' * 55}\n{draft}\n{'-' * 55}")

    return {
        "draft": draft,
        "attempt": attempt
    }


def human_review_node(state: State) -> dict:
    """Pauses the graph and waits for the human to approve or give feedback."""
    print(f"\n[Reached human review — Attempt {state['attempt']}]")

    human_response = interrupt({
        "draft": state["draft"],
        "attempt": state["attempt"],
        "instruction": "Type 'approved' to accept, or type your feedback to request a rewrite."
    })

    response = human_response.strip()

    if response.lower() in ["approved", "approve", "yes", "ok", "good"]:
        return {
            "is_approved": True,
            "review_feedback": "Approved by human."
        }
    else:
        return {
            "is_approved": False,
            "review_feedback": response
        }


def should_stop_looping(state: State):
    if state['is_approved']:
        print("\n[Post approved by human. Ending workflow.]")
        return END
    if state['attempt'] >= 3:
        print("\n[Reached max 3 attempts. Ending with last draft.]")
        return END
    print(f"\n[Rejected. Looping back to writer for attempt {state['attempt'] + 1}...]")
    return "writer"


@st.cache_resource
def get_app():
    graph = StateGraph(State)

    graph.add_node("writer", writer_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "writer")
    graph.add_edge("writer", "human_review")

    graph.add_conditional_edges(
        "human_review",
        should_stop_looping,
        {
            "writer": "writer",
            END: END,
        },
    )

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


app = get_app()

# ----------------------------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------------------------

st.set_page_config(page_title="LinkedIn Post Generator (HITL)", page_icon="📝", layout="centered")

# --- session state setup ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "stage" not in st.session_state:
    st.session_state.stage = "input"   # input -> reviewing -> done
if "result" not in st.session_state:
    st.session_state.result = None
if "topic" not in st.session_state:
    st.session_state.topic = ""

config = {"configurable": {"thread_id": st.session_state.thread_id}}


def reset_session():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.stage = "input"
    st.session_state.result = None
    st.session_state.topic = ""


def get_interrupt_data(result):
    if result and "__interrupt__" in result:
        return result["__interrupt__"][0].value
    return None


st.title("📝 LinkedIn Post Generator")
st.caption("Human-in-the-loop workflow · powered by LangGraph + Mistral")

st.divider()

# ---------------- STAGE: INPUT ----------------
if st.session_state.stage == "input":
    with st.form("topic_form"):
        topic = st.text_input(
            "What topic do you want a LinkedIn post about?",
            placeholder="e.g. Why remote work makes teams stronger",
        )
        submitted = st.form_submit_button("🚀 Generate Draft", use_container_width=True)

    if submitted:
        if not topic.strip():
            st.warning("Please enter a topic first.")
        else:
            st.session_state.topic = topic.strip()
            initial_state = {
                "topic": st.session_state.topic,
                "messages": [],
                "draft": "",
                "review_feedback": "",
                "is_approved": False,
                "attempt": 0,
            }
            with st.spinner("Writer is drafting your post..."):
                result = app.invoke(initial_state, config=config)
            st.session_state.result = result
            st.session_state.stage = "reviewing" if get_interrupt_data(result) else "done"
            st.rerun()

# ---------------- STAGE: REVIEWING ----------------
elif st.session_state.stage == "reviewing":
    interrupt_data = get_interrupt_data(st.session_state.result)

    st.subheader(f"Topic: {st.session_state.topic}")
    st.markdown(f"**Attempt {interrupt_data['attempt']} of 3**")
    st.progress(min(interrupt_data['attempt'] / 3, 1.0))

    st.markdown("#### 📄 Draft for your review")
    with st.container(border=True):
        st.markdown(interrupt_data["draft"])

    st.markdown("#### Your decision")

    col1, col2 = st.columns([1, 1])
    with col1:
        approve_clicked = st.button("✅ Approve", use_container_width=True, type="primary")
    with col2:
        st.write("")

    feedback = st.text_area(
        "Or, give feedback for a rewrite:",
        placeholder="e.g. Make the hook punchier and shorten the second paragraph...",
        key=f"feedback_{interrupt_data['attempt']}",
    )
    reject_clicked = st.button("🔁 Request Rewrite with Feedback", use_container_width=True)

    if approve_clicked:
        with st.spinner("Finalizing post..."):
            result = app.invoke(Command(resume="approved"), config=config)
        st.session_state.result = result
        st.session_state.stage = "reviewing" if get_interrupt_data(result) else "done"
        st.rerun()

    if reject_clicked:
        if not feedback.strip():
            st.warning("Please enter feedback, or click Approve instead.")
        else:
            with st.spinner("Writer is revising the post based on your feedback..."):
                result = app.invoke(Command(resume=feedback.strip()), config=config)
            st.session_state.result = result
            st.session_state.stage = "reviewing" if get_interrupt_data(result) else "done"
            st.rerun()

# ---------------- STAGE: DONE ----------------
elif st.session_state.stage == "done":
    result = st.session_state.result
    st.success("Workflow complete!")

    st.markdown("#### 🎉 Final LinkedIn Post")
    with st.container(border=True):
        st.markdown(result["draft"])

    c1, c2 = st.columns(2)
    c1.metric("Total attempts", result["attempt"])
    c2.metric("Approved by human", "Yes" if result["is_approved"] else "No (max attempts reached)")

    st.download_button(
        "⬇️ Download post as .txt",
        data=result["draft"],
        file_name="linkedin_post.txt",
        mime="text/plain",
        use_container_width=True,
    )

    if st.button("🔄 Start New Post", use_container_width=True):
        reset_session()
        st.rerun()