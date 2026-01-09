# MCP Client-Server Testing Project

## Overview
This project is designed to test and demonstrate the **Model Context Protocol (MCP)** using a client-server architecture implemented in Python. It showcases how an AI agent can dynamically discover and utilize tools provided by separate MCP servers.

## Key Components

### 1. Agent (`agent/react_agent.py`)
- Implements a **ReAct Agent** using **LangGraph**.
- Powered by the `groq:llama-3.3-70b-versatile` model via **Groq API**.
- Capable of reasoning and executing tools to answer user queries.

### 2. MCP Client (`mcp_client/loader.py`)
- Contains the `MCPToolLoader` class.
- Responsible for connecting to MCP server processes.
- Loads tools dynamically and exposes them to the agent.

### 3. MCP Servers (`mcp_server/`)
- Standalone Python scripts that define specific tools.
- Examples:
    - `calculator_tool.py`: Provides basic calculation capabilities.
    - `math_tools.py`: Provides advanced math functions.

### 4. Entry Point (`main.py`)
- Orchestrates the system startup.
- Loads environment variables.
- Initializes MCP tool loaders for available servers.
- Builds the ReAct agent with the loaded tools.
- Runs an interactive CLI loop for user interaction.

## Setup & configuration

1.  **Prerequisites**:
    - Python 3.x installed.
    - A Groq API key.

2.  **Environment Variables**:
    - Create a `.env` file in the root directory.
    - Add your Groq API key:
      ```
      GROQ_API_KEY=your_api_key_here
      ```

3.  **Installation**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

Run the main script to start the interactive session:
```bash
python main.py
```

Once running, you can interact with the agent via the terminal. Type `quit` to exit.
