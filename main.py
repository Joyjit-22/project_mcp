import asyncio
import sys
from contextlib import AsyncExitStack
from langchain_core.messages import HumanMessage
from mcp_client.loader import MCPToolLoader
from agent.react_agent import build_react_agent
from dotenv import load_dotenv

load_dotenv()

async def main():

    async with AsyncExitStack() as stack:
        # Load Calculator Tools
        loader1 = MCPToolLoader(
            command=sys.executable,
            args=["mcp_server\\calculator_tool.py"]
        )
        tools1 = await stack.enter_async_context(loader1)

        # Load Math Tools
        loader2 = MCPToolLoader(
            command=sys.executable,
            args=["mcp_server\\math_tools.py"]
        )
        tools2 = await stack.enter_async_context(loader2)
        
        # Combine all tools
        tools = tools1 + tools2
        
        # Build ReAct agent
        agent = build_react_agent(tools)

        print("\nquit ->\n")

        messages = []

        while True:
            user_input = input("You: ").strip()

            if user_input.lower() == "quit":
                print("END ->")
                break

            messages.append(HumanMessage(content=user_input))

            result = await agent.ainvoke(
                {"messages": messages}
            )

            messages = result["messages"]

            last_msg = messages[-1]
            print(f"Agent: {last_msg.content}\n")


if __name__ == "__main__":
    asyncio.run(main())
