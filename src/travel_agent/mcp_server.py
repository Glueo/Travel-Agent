"""Stage 7.9: the inventory tools as an MCP server (Cat Café lessons 00 and 05).

Cat Café gives every cat the same tools through MCP, "the USB port for tools": one
server, any client. Until now our tools were reachable only from our own tool loop
(provider.py turns the catalog into OpenAI function definitions). This module
speaks the Model Context Protocol over stdio, so any MCP client (Claude Code,
Cursor, an IDE, another agent framework) can query the ChinaTravel sandbox with the
same role permissions, paging and error statuses:

    travel mcp --role guide          # stdin/stdout JSON-RPC, one message per line

Only the standard library is used. Implemented methods: initialize, ping, tools/list,
tools/call (plus the notifications a client sends, which get no reply). The role's
permissions come from roles.py exactly as in the tool loop, so a guide server cannot
call the driver's tools; a tool error is returned as a result with isError=true (the
MCP convention), not as a protocol error, so the client's model can read it and retry.
"""

from __future__ import annotations

import json
import sys
from typing import Any, IO

from .provider import ERROR_STATUSES, compact_result, split_arguments, to_openai_tool

SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "travel-agent-inventory", "version": "0.7.0"}
MAX_RESULT_CHARS = 20000

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32600, -32601, -32602


class McpServer:
    def __init__(self, tools: Any):
        self.tools = tools
        self.initialized = False
        self.calls = 0

    # -- protocol ------------------------------------------------------------------
    def handle(self, message: Any) -> dict[str, Any] | None:
        """One decoded JSON-RPC message in, one response (or None for a notification) out."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return _error(message.get("id") if isinstance(message, dict) else None, INVALID_REQUEST, "invalid request")
        method, params, ident = message["method"], message.get("params") or {}, message.get("id")
        if "id" not in message:  # a notification, e.g. notifications/initialized
            if method == "notifications/initialized":
                self.initialized = True
            return None
        try:
            if method == "initialize":
                return _result(ident, self.initialize(params))
            if method == "ping":
                return _result(ident, {})
            if method == "tools/list":
                return _result(ident, {"tools": self.list_tools()})
            if method == "tools/call":
                return _result(ident, self.call_tool(params))
        except ValueError as exc:
            return _error(ident, INVALID_PARAMS, str(exc))
        return _error(ident, METHOD_NOT_FOUND, f"method not found: {method}")

    def initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        asked = params.get("protocolVersion")
        version = asked if asked in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
        return {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
                "instructions": "ChinaTravel 沙盒库存查询。查询类工具支持 offset/limit/filters/sort_by；"
                                "结果里的 query_id 可用来引用这次查询。"}

    def list_tools(self) -> list[dict[str, Any]]:
        catalog = self.tools.catalog()
        if catalog.get("status") != "ok":
            raise ValueError(f"tool catalog unavailable: {catalog.get('error', catalog.get('status'))}")
        listed = []
        for tool in catalog["tools"]:
            function = to_openai_tool(tool)["function"]  # same schema (with paging) as the tool loop
            listed.append({"name": function["name"], "description": function["description"],
                           "inputSchema": function["parameters"]})
        return listed

    def call_tool(self, params: dict[str, Any]) -> dict[str, Any]:
        name, arguments = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("tools/call needs a string name and an object of arguments")
        allowed = {tool["name"] for tool in self.tools.catalog().get("tools", [])}
        self.calls += 1
        if name not in allowed:
            result = {"status": "forbidden", "error": f"this server's role cannot use tool {name}"}
        else:
            tool_arguments, paging = split_arguments(name, arguments)
            result = self.tools.call(name, tool_arguments, **paging)
        return {"content": [{"type": "text", "text": compact_result(result, MAX_RESULT_CHARS)}],
                "isError": result.get("status") in ERROR_STATUSES}

    # -- transport: newline-delimited JSON over stdio ------------------------------------
    def serve(self, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout) -> int:
        for line in stdin:
            if not line.strip():
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError as exc:
                response = _error(None, PARSE_ERROR, f"parse error: {exc.msg}")
            else:
                if isinstance(message, list):  # a batch
                    replies = [reply for item in message if (reply := self.handle(item)) is not None]
                    response = replies or None
                else:
                    response = self.handle(message)
            if response is not None:
                stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                stdout.flush()
        return 0


def _result(ident: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def _error(ident: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}



class ChatBridgeTools:
    """Stage 9 E2: the group-chat tools over MCP, forwarded to the room's callback server.

    `travel mcp --role driver --callback http://127.0.0.1:PORT` with TRAVEL_INVOCATION_ID and
    TRAVEL_CALLBACK_TOKEN set (the credentials of one turn) gives an external MCP client the
    role's inventory tools plus ask / propose_plan / vote / hold_ball / ...; the chat calls
    go to the room over HTTP and are checked there exactly like in-process calls."""

    def __init__(self, base: Any, url: str, invocation_id: str, token: str):
        from .callbacks import CHAT_TOOL_NAMES, forward

        self.base, self.url, self.invocation_id, self.token = base, url, invocation_id, token
        self._names = CHAT_TOOL_NAMES
        self._forward = forward

    def _chat_tools(self) -> list[dict[str, Any]]:
        import urllib.request

        request = urllib.request.Request(f"{self.url.rstrip('/')}/api/callbacks",
                                         headers={"X-Invocation-Id": self.invocation_id,
                                                  "X-Callback-Token": self.token})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.loads(response.read()).get("tools", [])
        except OSError:
            return []

    def catalog(self) -> dict[str, Any]:
        base = self.base.catalog() if self.base is not None else {"status": "ok", "tools": []}
        if base.get("status") != "ok":
            return base
        return {**base, "tools": [*base["tools"], *self._chat_tools()]}

    def call(self, name: str, arguments: dict[str, Any], **paging: Any) -> dict[str, Any]:
        if name in self._names:
            return self._forward(self.url, self.invocation_id, self.token, name, arguments)
        return self.base.call(name, arguments, **paging)
