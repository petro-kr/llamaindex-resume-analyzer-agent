from __future__ import annotations
import bootstrap_env  # must be imported before llamaindex/chroma

from typing import List, Any
import asyncio

from dotenv import load_dotenv
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import FunctionTool

# Workflow-based ReAct Agent API for LlamaIndex 0.14.x
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.workflow import Context


class _SimpleChatResponse:
    """Small adapter to mimic .response access like other LlamaIndex chat engines."""
    def __init__(self, text: str) -> None:
        self.response = text

    def __str__(self) -> str:
        return self.response


class _WorkflowReActWrapper:
    """
    Thin wrapper exposing .chat(message) over a workflow-based ReActAgent.
    Internally runs the async handler and returns a _SimpleChatResponse.
    """
    def __init__(self, agent: ReActAgent) -> None:
        self._agent = agent

    def chat(self, message: str) -> _SimpleChatResponse:
        # Build a fresh context per request (simple stateless behavior).
        ctx = Context(self._agent)

        async def _run() -> str:
            handler = self._agent.run(message, ctx=ctx)
            # handler is awaitable and yields a final response when awaited
            result = await handler  # -> an object convertible to str
            return str(result)

        # Safely run coroutine in environments where a loop may or may not exist.
        try:
            return _SimpleChatResponse(asyncio.run(_run()))
        except RuntimeError:
            # Fallback for environments with a running loop (rare in Streamlit main thread)
            import nest_asyncio  # installed in the environment
            nest_asyncio.apply()
            loop = asyncio.get_event_loop()
            return _SimpleChatResponse(loop.run_until_complete(_run()))


def build_agent(tools: List[Any]) -> _WorkflowReActWrapper:
    """
    Build a workflow-based ReAct agent compatible with LlamaIndex 0.14.x.

    Args:
        tools: List of LlamaIndex Tool objects (e.g., FunctionTool).
               Workflow ReActAgent accepts both raw callables and Tool objects.

    Returns:
        _WorkflowReActWrapper with a .chat(...) method.
    """
    load_dotenv()

    # Main LLM for agent reasoning
    llm = OpenAI(model="gpt-4o-mini")

    normalized_tools: List[FunctionTool] = []
    for t in tools:
        if isinstance(t, FunctionTool):
            normalized_tools.append(t)
        else:
            raise ValueError("All tools must be instances of LlamaIndex FunctionTool.")

    # Build workflow ReAct agent (tools can be FunctionTool objects)
    agent = ReActAgent(tools=normalized_tools, llm=llm)  # workflow API
    return _WorkflowReActWrapper(agent)