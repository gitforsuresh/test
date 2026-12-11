import uuid

import streamlit as st
from langchain_core.messages import AIMessageChunk, HumanMessage

from agent_chatbot import MODEL_ENDPOINT, workflow

st.set_page_config(
    page_title="Chat for Humans",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

AVATARS = {"user": "🧑‍💻", "assistant": "🤖"}


@st.cache_resource
def _thread_registry() -> dict:
    """thread_id -> label registry, rebuilt from the persisted checkpoints."""
    threads: dict = {}
    try:
        for ckpt in workflow.checkpointer.list(None):
            tid = ckpt.config["configurable"]["thread_id"]
            if tid in threads:
                continue
            label = ""
            for m in ckpt.checkpoint["channel_values"].get("messages", []):
                if m.type == "human":
                    label = m.content[:60]
                    break
            threads[tid] = label or tid[:8]
    except Exception:
        pass
    return threads


THREADS = _thread_registry()

# --- per-session thread state -------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of (role, content) tuples


def new_chat() -> None:
    """Start a fresh conversation under a new thread_id."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def load_history() -> None:
    """Rebuild the displayed messages from the checkpoint of the current thread."""
    try:
        checkpoint_messages = workflow.get_state(get_config()).values["messages"]
    except Exception:
        checkpoint_messages = []
    st.session_state.messages = [
        ("user" if m.type == "human" else "assistant", m.content)
        for m in checkpoint_messages
        if m.type in ("human", "ai") and getattr(m, "content", "")
    ]


def get_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


# --- sidebar -------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 Chat for Humans")
    st.caption("Streamlit front end for the agent_chatbot LangGraph workflow, hosted on Databricks Apps.")

    if st.button("➕ New chat", type="primary", use_container_width=True):
        new_chat()
        st.rerun()

    st.divider()
    st.subheader("Conversation")

    # switcher for previous conversations (thread ids + labels)
    options = list(THREADS.keys())
    if st.session_state.thread_id not in options:
        options.append(st.session_state.thread_id)  # fresh, not-yet-labeled thread
    if len(options) > 1:
        labels = {
            tid: f"{THREADS.get(tid, '🆕 New conversation')} · {tid[:8]}"
            for tid in options
        }
        selected = st.selectbox(
            "Previous conversations",
            options,
            index=options.index(st.session_state.thread_id),
            format_func=lambda tid: labels[tid],
        )
        if selected != st.session_state.thread_id:
            st.session_state.thread_id = selected
            load_history()
            st.rerun()

    st.markdown(f"**Thread ID:**\n`{st.session_state.thread_id}`")
    st.markdown(f"**Messages exchanged:** {len(st.session_state.messages)}")
    st.markdown(f"**Model endpoint:**\n`{MODEL_ENDPOINT}`")

    with st.expander("How it works"):
        st.markdown(
            "- Every browser session gets its own LangGraph **thread_id**.\n"
            "- History is checkpointed by `SqliteSaver` to a UC volume, so conversations survive restarts.\n"
            "- The graph is one `chatbot` node wired `START → chatbot → END`.\n"
            "- Replies stream token by token as the assistant role."
        )

# --- header --------------------------------------------------------------------
st.title("Chat with Databricks Qwen 🤖")
st.caption("LangGraph + ChatDatabricks — per-session threads, role-based chat, streaming replies.")

# --- chat history ---------------------------------------------------------------
for role, content in st.session_state.messages:
    with st.chat_message(role, avatar=AVATARS.get(role)):
        st.markdown(content)

# --- chat input -----------------------------------------------------------------
prompt = st.chat_input("Type here...")

if prompt:
    # register this thread in the sidebar registry on its first message
    if st.session_state.thread_id not in THREADS:
        THREADS[st.session_state.thread_id] = prompt[:60]

    # user message
    st.session_state.messages.append(("user", prompt))
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    # assistant reply (streamed, written under the assistant role)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        placeholder = st.empty()
        reply = ""
        try:
            with st.spinner("Thinking..."):
                for message_chunk, _metadata in workflow.stream(
                    {"messages": [HumanMessage(content=prompt)]},
                    get_config(),
                    stream_mode="messages",
                ):
                    if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                        reply += message_chunk.content
                        placeholder.markdown(reply + "▌")
        except Exception:
            reply = ""

        # Fallback / source of truth: read the final answer from the checkpoint
        if not reply:
            try:
                last_message = workflow.get_state(get_config()).values["messages"][-1]
                reply = (
                    last_message.content
                    if not isinstance(last_message, HumanMessage)
                    else "⚠️ Sorry — something went wrong. Please try again."
                )
            except Exception:
                reply = "⚠️ Sorry — something went wrong. Please try again."

        placeholder.markdown(reply)

    st.session_state.messages.append(("assistant", reply))
