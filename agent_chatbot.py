from typing import Annotated, TypedDict
import os
import sqlite3

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_databricks import ChatDatabricks
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


MODEL_ENDPOINT = "databricks-qwen3-next-80b-a3b-instruct"

llm = ChatDatabricks(endpoint=MODEL_ENDPOINT)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chatbot(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

DB_DIR = os.getenv("CHAT_DB_DIR", "")
DB_PATH = os.path.join(DB_DIR or ".", "chats.db")

print(f"[chat-db] CHAT_DB_DIR={DB_DIR!r}", flush=True)
if DB_DIR:
    print(
        f"[chat-db] dir exists={os.path.exists(DB_DIR)} writable={os.access(DB_DIR, os.W_OK)}",
        flush=True,
    )
    try:
        probe = os.path.join(DB_DIR, ".write_test")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        print("[chat-db] sequential write test: OK", flush=True)
    except Exception as e:
        print(f"[chat-db] sequential write test FAILED: {e!r}", flush=True)

try:
    _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    saver = SqliteSaver(_conn)
    saver.setup()  # creates the checkpoint tables on first run
    print("[chat-db] SqliteSaver initialized", flush=True)
except Exception as e:
    print(f"[chat-db] sqlite3 FAILED ({DB_PATH!r}): {e!r} - falling back to MemorySaver", flush=True)
    from langgraph.checkpoint.memory import MemorySaver

    saver = MemorySaver()

workflow = graph.compile(checkpointer=saver)


def ask(user_message: str, thread_id: str = "1") -> str:
    """Send one user message to the chatbot and return its reply text."""
    config = {"configurable": {"thread_id": thread_id}}
    response = workflow.invoke({"messages": [HumanMessage(content=user_message)]}, config)
    return response["messages"][-1].content


if __name__ == "__main__":
    while True:
        user_message = input("Type Here: ")
        if user_message.strip().lower() in ["exit", "bye", "quit"]:
            break
        print(ask(user_message))
