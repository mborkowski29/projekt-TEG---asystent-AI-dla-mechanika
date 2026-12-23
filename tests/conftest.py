import os
import sqlite3
import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

os.environ["OPENAI_API_KEY"] = "sk-test-key"
os.environ["OPENROUTER_API_KEY"] = "sk-or-test-key"
os.environ["TAVILY_API_KEY"] = "tvly-test-key"
os.environ["LANGSMITH_API_KEY"] = "test-key"

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

@pytest.fixture
def graph():
    from ai.workflow import builder

    connection = sqlite3.connect(
        ":memory:",
        check_same_thread=False
    )

    try:
        memory = SqliteSaver(connection)
        yield builder.compile(checkpointer=memory)
    finally:
        connection.close()