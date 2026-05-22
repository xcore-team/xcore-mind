# GEMINI.md - XMind Project Context

## Project Overview
**XMind** is an advanced AI plugin developed for the **XCore** ecosystem. It provides a modular, multi-agent framework capable of complex reasoning, task decomposition, and tool execution using various LLM providers.

### Core Architecture
- **Multi-Agent Orchestration:** Managed by `AgentManager`, which supports routing, sequential pipelines, and broadcasting to multiple agents.
- **Agent Types:**
    - `BaseAgent`: A ReAct-based agent using LangChain, supporting tools and configurable memory.
    - `SmartAgent`: A specialized agent for higher-level planning (Plan -> Execute -> Synthesize).
- **LLM Agnostic:** Supports Ollama, OpenAI, Anthropic, and Google Generative AI via a centralized `LLMFactory`.
- **XCore Integration:** Exposed via `src/main.py` using the XCore SDK, allowing dynamic integration through `data/xflow_integration.json`.

## Technical Stack
- **Language:** Python 3.x
- **Frameworks:** LangChain (Core, Community), XCore SDK.
- **Configuration:** YAML (`plugin.yaml`, `agents_config.yaml`).
- **Data:** JSON for contract integration.

## Building and Running
As a plugin, XMind is designed to run within the XCore runtime.

### Prerequisites
- Python 3.x
- Install dependencies (TODO: Create `requirements.txt` based on imports):
  - `langchain`, `langchain-openai`, `langchain-ollama`, `langchain-anthropic`, `langchain-google-genai`
  - `pyyaml`, `openai`
  - `xcore.sdk`

### Environment Variables
Configure the following in your `.env` file (based on `plugin.yaml` and provider usage):
- `OLLAMA_KEY`: API Key for Ollama (if applicable).
- `OPENAI_API_KEY`: API Key for OpenAI models.
- `ANTHROPIC_API_KEY`: API Key for Anthropic (Claude).
- `GOOGLE_API_KEY`: API Key for Google Gemini.

### Entry Point
The main entry point is `src/main.py`.

## Development Conventions
- **Agent Definitions:** All agents should be defined or referenced in `src/agents_config.yaml`.
- **Modular Tools:** Tools should be registered in `src/ai/tools/registry.py` (referenced by `AgentManager`).
- **Prompting:** ReAct templates are centralized in `src/ai/agents/base_agent.py`.
- **Memory:** Memory management is abstracted via `src/ai/memory/factory.py`.

## Key Files
- `plugin.yaml`: Plugin manifest and runtime configuration.
- `src/main.py`: Integration bridge with XCore.
- `src/ai/orchestrator/agent_manager.py`: Central logic for agent coordination.
- `src/ai/agents/smart_agent.py`: Implementation of the planning logic.
- `data/xflow_integration.json`: Integration contract for XFlow.
