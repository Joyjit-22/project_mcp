import os
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

def build_react_agent(tools):
    """
    Builds a LangGraph ReAct agent using dynamically loaded MCP tools.
    """
    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Check your .env file."
        )
    llm = init_chat_model(
        "groq:llama-3.3-70b-versatile",
        api_key = groq_api_key
    )

    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    return agent
