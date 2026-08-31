"""
MCP client using FastMCP and Azure ChatOpenAI(currently Replaced with Groq)
This client connects to the MCP server and uses Azure OpenAI(currently Replaced with Groq) to answer queries
"""

import asyncio
import json
import os
import requests
from typing import Any, TypedDict, Annotated, Sequence
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Import configuration
try:
    from config import (
        GROQ_API_KEY
    )
except ImportError:
    print("Error: config.py not found or variables missing.")
    # Define dummy variables if config.py is not found, to avoid immediate crash
    GROQ_API_KEY = None


# --- NOTE: Lines 23-109 were not provided in the images ---


# Define the state for our LangGraph
class AgentState(TypedDict):
    """State of the agent conversation"""
    # Using operator.add ensures messages are appended to the list
    messages: Annotated[Sequence[BaseMessage], lambda x, y: x + y]


class MCPClient:
    """MCP Client that integrates with Azure ChatOpenAI using LangGraph"""

    def __init__(self):
        self.session = None
        self.tools = []
        self.llm = None
        self.llm_with_tools = None
        self.graph = None
        self.runnable = None

    async def connect_to_server(self, server_script_path: str):
        """Connect to the MCP server"""
        print(f" Connecting to MCP server...")

        server_params = StdioServerParameters(
            command=["python", server_script_path],
            args=[],
            env=None
        )

        # Get the transport using async context manager
        stdio_context = stdio_client(server_params)
        self.stdio, self.write = await stdio_context.__aenter__()
        self.stdio_context = stdio_context

        # Create and initialize session
        self.session = ClientSession(self.stdio, self.write)
        await self.session.__aenter__()

        # Initialize the connection
        await self.session.initialize()
        print(" Connected to MCP server")


    async def get_available_tools(self):
        """Retrieve available tools from the MCP server"""
        print(" Fetching available tools...")

        # List available tools
        response = await self.session.list_tools()

        print(f" Found {len(response.tools)} tools:")
        for tool_info in response.tools:
            print(f" - {tool_info.name}: {tool_info.description}")

        return response.tools

    def create_langchain_tools(self, mcp_tools):
        """Convert MCP tools to Langchain tools"""
        langchain_tools = []

        for mcp_tool in mcp_tools:
            # Create a Langchain tool wrapper for each MCP tool
            @tool(mcp_tool.name)
            async def mcp_tool_wrapper(*args, **kwargs) -> Any:
                """dynamically created tool wrapper"""
                tool_name = mcp_tool_wrapper.__name__

                # Call the MCP tool
                result = await self.session.call_tool(tool_name, kwargs)

                # Extract the result
                if result.content:
                    return result.content[0].text if hasattr(result.content[0], 'text') else str(result.content[0])
                return str(result)

            # Set the correct name and description
            mcp_tool_wrapper.__name__ = mcp_tool.name
            mcp_tool_wrapper.__doc__ = mcp_tool.description or f"MCP tool: {mcp_tool.name}"

            # Add input schema information
            if hasattr(mcp_tool, 'inputSchema') and mcp_tool.inputSchema:
                schema_props = mcp_tool.inputSchema.get('properties', {})
                params_desc = ", ".join([f"{k} (v.get('type', 'unknown'))" for k, v in schema_props.items()])
                mcp_tool_wrapper.__doc__ += f"\nParameters: {params_desc}"

            langchain_tools.append(mcp_tool_wrapper)

        return langchain_tools

    def setup_llm(self):
        """Setup Groq Chat model"""
        print(" Initializing Groq model...")

        # Verify we have the required credential
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY not found in config.py.\n"
                "Please add your Groq API key to the config.py file."
            )

        # Initialize Groq Chat model
        self.llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name="mixtral-8x7b-32768",
            temperature=0.7,
            max_tokens=1000
        )

        print(f" LLM initialized with model: mixtral-8x7b-32768")


    async def setup_agent(self):
        """Setup the Langgraph agent with MCP tools"""
        print(" Setting up LangGraph agent...")

        # Get MCP tools
        mcp_tools = await self.get_available_tools()

        # Convert to Langchain tools
        self.tools = self.create_langchain_tools(mcp_tools)

        # Bind tools to the LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)

        # Create LangGraph workflow
        workflow = StateGraph(AgentState, None, AgentState, AgentState)(AgentState)

        # Define the function that calls the model
        async def call_model(state: AgentState):
            messages = state["messages"]
            response = await self.llm_with_tools.ainvoke(messages)
            # Return just the new message, it will be appended
            return {"messages": [response]}

        # Define the function that executes tools
        async def call_tools(state: AgentState):
            messages = state["messages"]
            last_message = messages[-1]

            tool_results = []
            for tool_call in last_message.tool_calls:
                tool_name = tool_call['name']
                tool_args = tool_call['args']

                # Unwrap args if wrapped in 'args' key
                if 'args' in tool_args and isinstance(tool_args['args'], list):
                    args_list = tool_args['args']
                    if tool_name == 'generate_random_number' and len(args_list) == 2:
                        tool_args = {'min_value': args_list[0], 'max_value': args_list[1]}
                    elif tool_name == 'is_prime_number' and len(args_list) == 1:
                        tool_args = {'number': args_list[0]}
                    elif tool_name == 'calculate_age' and len(args_list) == 2:
                        tool_args = {'date_of_birth': args_list[0], 'birth_time': args_list[1]}

                print(f" Calling tool: {tool_name}")

                # Call the MCP tool
                result = await self.session.call_tool(tool_name, tool_args)

                # Extract result
                if result.content:
                    tool_result = result.content[0].text if hasattr(result.content[0], 'text') else str(result.content[0])
                else:
                    tool_result = str(result)

                # Create ToolMessage
                tool_message = ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call['id']
                )
                tool_results.append(tool_message)

            # Return just the tool results, they will be appended
            return {"messages": tool_results}

        # Define a conditional edge to decide what to do next
        def should_continue(state: AgentState):
            messages = state["messages"]
            last_message = messages[-1]

            # If there are tool calls, continue to tools node
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                return "tools"
            # Otherwise, end
            return "end"

        # Add nodes to the graph
        workflow.add_node("agent", call_model)
        workflow.add_node("tools", call_tools)

        # Set the entry point
        workflow.set_entry_point("agent")

        # Add conditional edges
        workflow.add_conditional_edges(
            "agent",
            should_continue,
            {
                "tools": "tools",
                "end": END
            }
        )

        # Add edge from tools back to agent
        workflow.add_edge("tools", "agent")

        # Compile the graph
        self.graph = workflow.compile()

        print(" LangGraph agent ready!")
        print(" Graph has 2 nodes: agent -> tools -> agent (loop)")
        print(" will automatically call tools and continue until complete")

    async def query(self, user_input: str, verbose: bool = True):
        """Process a user query using LangGraph"""

        if verbose:
            print(f"\n User input: {user_input}")
            print(" Running LangGraph workflow...\n")

        try:
            from langchain_core.messages import SystemMessage

            # Create system message
            system_msg = SystemMessage(content="""You are a helpful assistant with access to mathematical and utility tools.

Available tools:
1. generate_random_number: Generate a random number between a min and max value
2. is_prime_number: check if a number is prime
3. calculate_age: Calculate age in years, months, days, hours, and minutes from DOB and birth time (format: YYYY-MM-DD and HH:MM)

When users ask questions:
- Use the appropriate tools to help them
- Parse dates naturally (e.g., "9th January 1990" -> "1990-01-09")
- Convert times to 24-hour format (e.g., "11.06 am" -> "11:06")
- After using tools, provide a natural, conversational response
- Explain what you found in a helpful way""")

            # Create human message
            human_msg = HumanMessage(content=user_input)

            # Initialize state
            initial_state = {"messages": [system_msg, human_msg]}

            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)

            # Get the final message
            messages = final_state["messages"]
            final_message = messages[-1]

            # Extract the response
            if isinstance(final_message, AIMessage):
                response = final_message.content
            else:
                response = str(final_message)

            if verbose:
                print(f"\n Assistant: {response}\n")

            return response

        except Exception as e:
            import traceback
            error_msg = f"Error processing query: {str(e)}\n{traceback.format_exc()}"
            print(f"\n Error: {error_msg}\n")
            return error_msg

    async def interactive_mode(self):
        """Run the client in interactive mode"""
        print("\n" + "="*70)
        print(" MCP Client - Interactive Mode (Powered by LangGraph)")
        print("="*70)
        print(" Available commands:")
        print(" - Type your question to get started")
        print(" - Type 'examples' to see example queries")
        print(" - Type 'tools' to list available tools")
        print(" - Type 'quit' or 'exit' to stop")
        print("="*70 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n Goodbye!")
                    break

                if not user_input:
                    continue

                if user_input.lower() == 'examples':
                    print("\n Example Queries:")
                    print(" - Generate a random number between 1 and 100")
                    print(" - Is 97 a prime number?")
                    print(" - What's my age in hours if I was born on January 9, 1998 at 11:06 AM?")
                    print(" - Give me a random number between 50 and 200")
                    print(" - Check if 2027 is prime")
                    print(" - Calculate age for DOB 2000-05-15 at 08:30")
                    print()
                    continue

                if user_input.lower() == 'tools':
                    print("\n Available Tools:")
                    print(" 1. generate_random_number - Generate random numbers")
                    print(" 2. is_prime_number - Check if a number is prime")
                    print(" 3. calculate_age - Calculate age from DOB and time")
                    print()
                    continue

                await self.query(user_input, verbose=True)

            except KeyboardInterrupt:
                print("\n Goodbye!")
                break
            except Exception as e:
                print(f"\n Error: {str(e)}\n")

    async def close(self):
        """Close the MCP session"""
        if self.session:
            await self.session.__aexit__(None, None, None)
        if hasattr(self, 'stdio_context'):
            await self.stdio_context.__aexit__(None, None, None)
        print(" Disconnected from MCP server")


async def main():
    """Main function to run the MCP client"""

    client = MCPClient()

    try:
        # Connect to the MCP server
        server_path = os.path.join(os.path.dirname(__file__), "server.py")
        await client.connect_to_server(server_path)

        # Setup LLM
        client.setup_llm()

        # Setup LangGraph agent with MCP tools
        await client.setup_agent()

        # Enable interactive mode by default - user can provide queries at runtime!
        print("\n" + "="*70)
        print(" MCP Client with LangGraph - Ready!")
        print("="*70)
        print(" All systems initialized:")
        print(" - Groq API connected")
        print(" - MCP Server connected")
        print(" - LangGraph agent configured")
        print(" - 3 tools available")

        # Go straight to interactive mode for runtime queries
        await client.interactive_mode()

    except Exception as e:
        print(f"\n Error: {str(e)}")

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
