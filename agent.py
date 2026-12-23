"""AI agent for video_explain using hjarni MCP over Streamable HTTP JSON-RPC."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from SETTINGS import (
    ENDPOINT,
    HJARNI_API_KEY,
    HJARNI_MCP_ENDPOINT,
    MODEL,
    OMNIROUTE_API_KEY,
    SYSTEM_PROMPT,
)


class HjarniMCPClient:
    """Minimal hjarni MCP client over Streamable HTTP JSON-RPC 2.0.

    ``initialize``/``list_tools`` set up the session per hjarni's docs
    (https://hjarni.com/docs/mcp).  Every tool dispatches through the single
    ``call_tool`` — no per-tool wrapper methods.
    """

    def __init__(self, endpoint: str | None = None, token: str | None = None) -> None:
        self.endpoint = endpoint or HJARNI_MCP_ENDPOINT
        self.token = token or HJARNI_API_KEY
        self._id = 0

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        last_exc: Exception | None = None
        for attempt in range(4):
            self._id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
            if params is not None:
                payload["params"] = params
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint, data=data, headers=self._headers(), method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = resp.read()
            except urllib.error.HTTPError as exc:  # pragma: no cover - network
                body = exc.read()
                if exc.code == 429 and attempt < 3:
                    last_exc = exc
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = (
                            max(0.0, float(retry_after))
                            if retry_after
                            else min(30.0, 2**attempt)
                        )
                    except ValueError:
                        delay = min(30.0, 2**attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"MCP {method} failed HTTP {exc.code}: {body!r}"
                ) from exc
            envelope = json.loads(body)
            if "error" in envelope:
                raise RuntimeError(f"MCP {method} error: {envelope['error']}")
            return envelope.get("result")
        raise RuntimeError(f"MCP {method} failed after retries: {last_exc!r}")

    def initialize(self) -> dict[str, Any]:
        return self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "video_explain", "version": "1.0.0"},
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        return self._rpc("tools/list", {}).get("tools", [])

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Dispatch any hjarni MCP tool by name (one function for all tools)."""
        result = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        if isinstance(result, dict) and (
            result.get("error") is True or result.get("ok") is False
        ):
            raise RuntimeError(f"MCP tool {name} refused: {result!r}")
        return result


class Agent:
    """LLM agent that summarises video transcripts and can act on hjarni MCP.

    The LLM client and the compiled LangChain agent are created once and reused
    across calls.  The MCP session is established with ``initialize`` on
    construction (per hjarni's docs).
    """

    def __init__(
        self,
        model_name: str | None = None,
        endpoint: str | None = None,
        api_key: str | None = None,
        mcp_client: HjarniMCPClient | None = None,
    ) -> None:
        model_name = model_name or MODEL
        endpoint = endpoint or ENDPOINT
        api_key = api_key or OMNIROUTE_API_KEY
        self.llm = ChatOpenAI(model=model_name, base_url=endpoint, api_key=api_key)
        self.mcp = mcp_client or HjarniMCPClient()

        @tool
        def hjarni_me() -> str:
            """Get the connected hjarni account identity and limits. Call this first."""
            return self.mcp.call_tool("me")

        @tool
        def hjarni_search(query: str, search_scope: str = "all") -> str:
            """Search hjarni notes. Args: query (str), search_scope (str, default 'all')."""
            return self.mcp.call_tool("search", {"query": query, "search_scope": search_scope})

        @tool
        def hjarni_notes_create(title: str, body: str) -> str:
            """Create a hjarni note. Args: title (str), body (str)."""
            return self.mcp.call_tool("notes-create", {"title": title, "body": body})

        @tool
        def hjarni_notes_update(
            note_id: str, title: str | None = None, body: str | None = None
        ) -> str:
            """Update a hjarni note by id. Args: note_id (str), title (str, optional), body (str, optional)."""
            return self.mcp.call_tool(
                "notes-update",
                {"id": note_id}
                | ({} if title is None else {"title": title})
                | ({} if body is None else {"body": body}),
            )

        self.tools = [
            hjarni_me,
            hjarni_search,
            # hjarni_notes_create, So the agent won't create, only we will
            hjarni_notes_update,
        ]
        self.agent = create_agent(
            model=self.llm,
            system_prompt=SYSTEM_PROMPT,
            tools=self.tools,
        )

        # Establish the MCP session per hjarni's docs (initialize then
        # tools/list), and fail fast if the tools we need aren't available.
        self.mcp.initialize()
        available = {t.get("name") for t in self.mcp.list_tools()}
        needed = {"me", "search", "notes-create", "notes-update"}
        missing = needed - available
        if missing:
            raise RuntimeError(
                f"Hjarni MCP server is missing required tools: {sorted(missing)}"
            )

    # -- public API --------------------------------------------------------
    def think(self, prompt: str, title: str | None = None) -> str:
        """Run the LLM over ``prompt`` and return the response text.

        The ``title`` (cleaned video title) is prepended to the prompt so the
        LLM knows which video/note it is summarizing and won't target the
        wrong note.
        """
        if title:
            prompt = f"Video title: {title}\n\nTranscript:\n{prompt}"
        resp = self.agent.invoke({"messages": [HumanMessage(content=prompt)]})
        messages = (
            resp.get("messages", []) if isinstance(resp, dict) else getattr(resp, "messages", [])
        )
        ai_msg = messages[-1] if messages else None
        text = (
            ai_msg.content if ai_msg and hasattr(ai_msg, "content") else str(resp)
        )
        return text

    # Direct MCP escape hatches (Python decides, not the LLM).
    def save_to_hjarni(self, title: str, body: str) -> Any:
        return self.mcp.call_tool("notes-create", {"title": title, "body": body})

    def search_hjarni(self, query: str) -> Any:
        return self.mcp.call_tool("search", {"query": query})

    @staticmethod
    def _normalize_search_results(result: Any) -> list[dict[str, Any]]:
        if result is None:
            return []
        if isinstance(result, list):
            return [r for r in result if isinstance(r, dict)]
        if isinstance(result, dict):
            for key in ("results", "notes", "data", "items"):
                val = result.get(key)
                if isinstance(val, list):
                    return [r for r in val if isinstance(r, dict)]
            return [result] if result.get("id") or result.get("title") else []
        return []

    def upsert_note_by_title(self, title: str, body: str) -> Any:
        """Update an existing hjarni note by title; create only if absent.

        Searches hjarni for a note whose title matches ``title`` (case-insensitive)
        and updates it in place. Falls back to create only when no matching note
        exists, so a run never silently loses the summary.
        """
        result = self.mcp.call_tool("search", {"query": title, "search_scope": "all"})
        notes = self._normalize_search_results(result)
        target = title.strip().lower()
        note_id = None
        for note in notes:
            if not isinstance(note, dict):
                continue
            note_title = str(note.get("title") or note.get("name") or "")
            if note_title.strip().lower() == target:
                note_id = str(note.get("id") or note.get("note_id") or "")
                break
        if note_id:
            return self.mcp.call_tool(
                "notes-update", {"id": note_id, "body": body}
            )
        return self.mcp.call_tool("notes-create", {"title": title, "body": body})

