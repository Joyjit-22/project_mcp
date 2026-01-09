from typing import List, Any
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_core.tools import tool, BaseTool, StructuredTool
from pydantic import create_model, Field
from contextlib import AsyncExitStack

class MCPToolLoader:
    def __init__(self, command: str, args: list[str]):
        self.params = StdioServerParameters(command=command, args=args, env=None)
        self.session = None
        self._exit_stack = AsyncExitStack()

    async def __aenter__(self):
        stdio_ctx = stdio_client(self.params)
        read, write = await self._exit_stack.enter_async_context(stdio_ctx)
        self.session = ClientSession(read, write)
        await self._exit_stack.enter_async_context(self.session)
        await self.session.initialize()
        
        mcp_tools = await self.get_available_tools()
        return self.create_langchain_tools(mcp_tools)

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self._exit_stack.aclose()

    async def get_available_tools(self):
        """Retrieve available tools from the MCP server"""
        response = await self.session.list_tools()
        return response.tools

    def create_langchain_tools(self, mcp_tools) -> List[BaseTool]:
        """Convert MCP tools to Langchain tools"""
        langchain_tools = []

        for mcp_tool in mcp_tools:
            tool_name = mcp_tool.name
            
            # Create the Pydantic model for arguments
            fields = {}
            if hasattr(mcp_tool, 'inputSchema') and isinstance(mcp_tool.inputSchema, dict):
                 for name, prop in mcp_tool.inputSchema.get("properties", {}).items():
                    type_map = {"integer": int, "number": float, "boolean": bool, "array": list, "object": dict, "string": str}
                    py_type = type_map.get(prop.get("type"), str)
                    default = ... if name in mcp_tool.inputSchema.get("required", []) else None
                    fields[name] = (py_type, Field(default=default, description=prop.get("description", "")))
            
            ArgsModel = create_model(f"{tool_name}Args", **fields) if fields else None

            # Create async wrapper
            # Create async wrapper with captured tool_name
            async def tool_fn(t_name=tool_name, **kwargs):
                res = await self.session.call_tool(t_name, kwargs)
                if res.content:
                    return res.content[0].text if hasattr(res.content[0], 'text') else str(res.content[0])
                return str(res)
            
            lc_tool = StructuredTool.from_function(
                func=None,
                coroutine=tool_fn,
                name=tool_name,
                description=mcp_tool.description or "",
                args_schema=ArgsModel
            )
            langchain_tools.append(lc_tool)

        return langchain_tools
