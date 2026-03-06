"""
Test doubles and MITM interceptors used across the test suite.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from rag_app.core.models import Chunk, RequestContext


class _AwaitableNone:
    """No-op awaitable used for sync/async compatibility methods."""

    def __await__(self):
        if False:
            yield None
        return None


_AWAITABLE_NONE = _AwaitableNone()


@dataclass
class CallRecord:
    """One recorded call through a MITM interceptor."""

    method: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    result: Any = None
    error: Optional[Exception] = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class MITMInterceptor:
    """Base interceptor with call logging, failure injection, and latency injection."""

    def __init__(self) -> None:
        self.call_log: list[CallRecord] = []
        self._failure_config: dict[str, dict[str, Any]] = {}
        self._latency_config: dict[str, float] = {}

    def _record(
        self,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        result: Any = None,
        error: Optional[Exception] = None,
    ) -> None:
        self.call_log.append(
            CallRecord(
                method=method,
                args=args,
                kwargs=kwargs,
                result=result,
                error=error,
            )
        )

    def calls_to(self, method: str) -> list[CallRecord]:
        return [c for c in self.call_log if c.method == method]

    def call_count(self, method: str) -> int:
        return len(self.calls_to(method))

    def was_called(self, method: str) -> bool:
        return self.call_count(method) > 0

    def last_call(self, method: str) -> Optional[CallRecord]:
        calls = self.calls_to(method)
        return calls[-1] if calls else None

    def fail_on(
        self,
        method: str,
        after: int = 0,
        error: Optional[Exception] = None,
    ) -> "MITMInterceptor":
        self._failure_config[method] = {
            "after": after,
            "calls_so_far": 0,
            "error": error or RuntimeError(f"injected failure on {method}"),
        }
        return self

    def _check_failure(self, method: str) -> None:
        cfg = self._failure_config.get(method)
        if not cfg:
            return
        cfg["calls_so_far"] += 1
        if cfg["calls_so_far"] > cfg["after"]:
            raise cfg["error"]

    def add_latency(self, method: str, latency_ms: float) -> "MITMInterceptor":
        self._latency_config[method] = latency_ms
        return self

    async def _apply_latency(self, method: str) -> None:
        latency_ms = self._latency_config.get(method)
        if latency_ms:
            await asyncio.sleep(latency_ms / 1000.0)

    def reset(self) -> None:
        self.call_log.clear()
        self._failure_config.clear()
        self._latency_config.clear()


class FakeRetriever(MITMInterceptor):
    """
    In-memory retriever with ACL-aware filtering.

    Supports both direct `retrieve(query, ctx)` (sync) and `await search(query, ctx)`.
    """

    def __init__(
        self,
        chunks: Optional[list[Chunk]] = None,
        tracer: Any | None = None,
    ) -> None:
        super().__init__()
        self.chunks: list[Chunk] = list(chunks or [])
        self.tracer = tracer

    @property
    def _index(self) -> list[Chunk]:
        """Backward-compatible alias used by older tests."""
        return self.chunks

    async def index(self, chunks: list[Chunk]) -> None:
        """Append chunks to the in-memory index."""
        self._check_failure("index")
        await self._apply_latency("index")
        try:
            self.chunks.extend(chunks)
            self._record("index", (chunks,), {}, result=None)
        except Exception as exc:
            self._record("index", (chunks,), {}, result=None, error=exc)
            raise

    def clear(self):
        """
        Clear the in-memory index.

        Compatibility behavior:
        - Older tests call `retriever.clear()` synchronously.
        - Newer code paths call `await retriever.clear()`.
        This method performs the side effect immediately and returns a no-op
        awaitable so both call styles are valid.
        """
        self._check_failure("clear")
        try:
            self.chunks.clear()
            self._record("clear", (), {}, result=None)
        except Exception as exc:
            self._record("clear", (), {}, result=None, error=exc)
            raise
        return _AWAITABLE_NONE

    def _filter_authorized(
        self,
        ctx: RequestContext | None,
        *,
        include_deprecated: bool = False,
    ) -> list[Chunk]:
        results: list[Chunk] = []

        for chunk in self.chunks:
            if ctx is not None:
                # Prefer the model-level ACL check when available.
                if hasattr(chunk, "is_accessible_to") and not chunk.is_accessible_to(ctx):
                    continue

            if not include_deprecated:
                is_deprecated = bool(getattr(chunk, "is_deprecated", False))
                metadata = getattr(chunk, "metadata", {}) or {}
                if is_deprecated or bool(metadata.get("deprecated", False)):
                    continue

            results.append(chunk)

        return results

    async def search(
        self,
        query: str,
        ctx: RequestContext,
        top_k: int = 5,
    ) -> list[Chunk]:
        async def _perform_search(trace_span: Any | None = None) -> list[Chunk]:
            self._check_failure("search")
            await self._apply_latency("search")

            try:
                results = self._filter_authorized(ctx)
                if top_k >= 0:
                    results = results[:top_k]

                if trace_span is not None:
                    trace_span.set_attribute("result_count", len(results))
                    trace_span.set_attribute(
                        "chunk_ids",
                        [getattr(c, "chunk_id", "") for c in results],
                    )
                    trace_span.set_attribute("retriever", "FakeRetriever")
                    trace_span.set_attribute("top_k", top_k)

                self._record("search", (query, ctx), {"top_k": top_k}, result=list(results))
                return list(results)
            except Exception as exc:
                if trace_span is not None:
                    trace_span.set_attribute("error", str(exc))
                self._record("search", (query, ctx), {"top_k": top_k}, result=None, error=exc)
                raise

        tracer = self.tracer
        if tracer is None:
            return await _perform_search()

        active_spans = getattr(tracer, "_active", None)
        if isinstance(active_spans, list):
            for span in reversed(active_spans):
                if getattr(span, "name", "") == "retrieval.call":
                    return await _perform_search(span)

        if hasattr(tracer, "async_span"):
            async with tracer.async_span(
                "retrieval.call",
                {"query": query, "top_k": top_k, "retriever": "FakeRetriever"},
            ) as span:
                return await _perform_search(span)

        return await _perform_search()

    def retrieve(
        self,
        query: str,
        ctx: RequestContext | None = None,
    ) -> list[Chunk]:
        """Sync compatibility path used by some skills."""
        def _perform_retrieve(trace_span: Any | None = None) -> list[Chunk]:
            self._check_failure("retrieve")
            results = self._filter_authorized(ctx)

            if trace_span is not None:
                trace_span.set_attribute("result_count", len(results))
                trace_span.set_attribute(
                    "chunk_ids",
                    [getattr(c, "chunk_id", "") for c in results],
                )
                trace_span.set_attribute("retriever", "FakeRetriever")

            self._record("retrieve", (query, ctx), {}, result=list(results))
            return list(results)

        tracer = self.tracer
        if tracer is None:
            return _perform_retrieve()

        active_spans = getattr(tracer, "_active", None)
        if isinstance(active_spans, list):
            for span in reversed(active_spans):
                if getattr(span, "name", "") == "retrieval.call":
                    return _perform_retrieve(span)

        if hasattr(tracer, "span"):
            with tracer.span(
                "retrieval.call",
                {"query": query, "retriever": "FakeRetriever"},
            ) as span:
                return _perform_retrieve(span)

        return _perform_retrieve()

    def __call__(self, query: str) -> list[Chunk]:
        return self.retrieve(query, None)


class FakeLLM(MITMInterceptor):
    """Deterministic LLM fake with optional substring-based response routing."""

    def __init__(
        self,
        response: str,
        response_map: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__()
        self.response = response
        self.response_map: dict[str, str] = dict(response_map or {})

    def _resolve_response(self, prompt: str) -> str:
        prompt_lower = prompt.lower()
        for key, mapped in self.response_map.items():
            if key.lower() in prompt_lower:
                return mapped
        return self.response

    @staticmethod
    def _extract_prompt(prompt: str, kwargs: dict[str, Any]) -> str:
        if prompt:
            return prompt
        kw_prompt = kwargs.get("prompt", "")
        return kw_prompt if isinstance(kw_prompt, str) else str(kw_prompt)

    def complete(self, prompt: str = "", **kwargs: Any) -> str:
        prompt = self._extract_prompt(prompt, kwargs)
        self._check_failure("complete")
        try:
            result = self._resolve_response(prompt)
            self._record("complete", (prompt,), dict(kwargs), result=result)
            return result
        except Exception as exc:
            self._record("complete", (prompt,), dict(kwargs), result=None, error=exc)
            raise

    async def async_complete(self, prompt: str = "", **kwargs: Any) -> str:
        prompt = self._extract_prompt(prompt, kwargs)
        self._check_failure("complete")
        await self._apply_latency("complete")
        try:
            result = self._resolve_response(prompt)
            self._record("complete", (prompt,), dict(kwargs), result=result)
            return result
        except Exception as exc:
            self._record("complete", (prompt,), dict(kwargs), result=None, error=exc)
            raise

    def generate(self, prompt: str = "", **kwargs: Any):
        """
        Return an awaitable for compatibility with async LLM interfaces.

        Newer generator code does `await llm.generate(prompt=..., system=...)`.
        Older code paths still call complete()/__call__ synchronously.
        """
        return self.async_complete(prompt, **kwargs)

    async def async_generate(self, prompt: str = "", **kwargs: Any) -> str:
        return await self.async_complete(prompt, **kwargs)

    def __call__(self, prompt: str) -> str:
        return self.complete(prompt)

    def last_prompt(self) -> str:
        calls = self.calls_to("complete")
        if not calls:
            raise IndexError("No LLM calls recorded yet")
        return str(calls[-1].args[0])


@dataclass
class FailingRetriever:
    """Retriever that always raises a runtime error."""

    error_message: str = "Retrieval service temporarily unavailable"

    async def search(self, query: str, ctx: RequestContext, top_k: int = 5) -> list[Chunk]:
        raise RuntimeError(self.error_message)

    def retrieve(self, query: str, ctx: RequestContext | None = None) -> list[Chunk]:
        raise RuntimeError(self.error_message)

    def __call__(self, query: str) -> list[Chunk]:
        raise RuntimeError(self.error_message)


@dataclass
class EmptyRetriever:
    """Retriever that always returns no results."""

    async def search(self, query: str, ctx: RequestContext, top_k: int = 5) -> list[Chunk]:
        return []

    def retrieve(self, query: str, ctx: RequestContext | None = None) -> list[Chunk]:
        return []

    def __call__(self, query: str) -> list[Chunk]:
        return []


@dataclass(frozen=True)
class MockMCPTool:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


class MockMCPServer:
    """In-process MCP server fake storing tool definitions in memory."""

    def __init__(
        self,
        server_name: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        server_id: Optional[str] = None,
    ) -> None:
        self.server_name = server_name or server_id or "mock"
        self.server_id = self.server_name
        self._tools: dict[str, dict[str, Any]] = {}

        for tool in tools or []:
            self.register_tool(tool)

    def register_tool(self, tool: dict[str, Any]) -> None:
        name = tool["name"]
        parameters = tool.get("parameters", tool.get("inputSchema", {}))
        self._tools[name] = {
            "name": name,
            "description": tool.get("description", ""),
            "parameters": parameters,
            "inputSchema": tool.get("inputSchema", parameters),
        }

    def get_tool(self, tool_name: str) -> Optional[dict[str, Any]]:
        if tool_name in self._tools:
            return self._tools[tool_name]
        if "." in tool_name:
            _, short_name = tool_name.split(".", 1)
            return self._tools.get(short_name)
        return None

    def list_tools(self) -> list[MockMCPTool]:
        return [
            MockMCPTool(
                name=tool["name"],
                description=tool.get("description", ""),
                parameters=tool.get("parameters", {}),
            )
            for tool in self._tools.values()
        ]

    def call_tool(
        self,
        tool_name: str,
        arguments: Optional[dict[str, Any]] = None,
        ctx: Optional[RequestContext] = None,
    ) -> dict[str, Any]:
        tool = self.get_tool(tool_name)
        if tool is None:
            raise ValueError(f"Unknown tool '{tool_name}' on server '{self.server_name}'")

        return {
            "server": self.server_name,
            "tool": tool["name"],
            "arguments": dict(arguments or {}),
            "content": f"Executed {self.server_name}.{tool['name']}",
            "status": "ok",
        }


class InProcessMCPClient(MITMInterceptor):
    """In-memory MCP client fake with permission + definition drift checks."""

    def __init__(self) -> None:
        super().__init__()
        self._servers: dict[str, MockMCPServer] = {}
        self._pinned_hashes: dict[tuple[str, str], str] = {}

    def register_server(self, server: MockMCPServer) -> None:
        self._servers[server.server_name] = server

    def pin_definition(self, server_name: str, tool_name: str, description_hash: str) -> None:
        self._pinned_hashes[(server_name, tool_name)] = description_hash

    def _permission_allowed(self, permission: str, ctx: Optional[RequestContext]) -> bool:
        if ctx is None:
            return False
        if hasattr(ctx, "has_tool_permission"):
            return bool(ctx.has_tool_permission(permission))
        roles = set(getattr(ctx, "roles", []))
        if "admin" in roles:
            return True
        permissions = set(getattr(ctx, "tool_permissions", []))
        return permission in permissions

    async def list_tools(self, server_name: str, ctx: Optional[RequestContext] = None) -> list[MockMCPTool]:
        server = self._servers.get(server_name)
        if server is None:
            raise ValueError(f"Unknown server '{server_name}'")
        return server.list_tools()

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        ctx: RequestContext,
    ) -> dict[str, Any]:
        self._check_failure("call_tool")
        await self._apply_latency("call_tool")

        try:
            server = self._servers.get(server_name)
            if server is None:
                raise ValueError(f"Unknown server '{server_name}'")

            tool = server.get_tool(tool_name)
            if tool is None:
                raise ValueError(f"Unknown tool '{tool_name}' on server '{server_name}'")

            canonical_tool_name = tool["name"]
            permission = f"{server_name}.{canonical_tool_name}"
            if not self._permission_allowed(permission, ctx):
                raise PermissionError(
                    f"Permission denied for tool '{permission}'."
                )

            pinned_hash = self._pinned_hashes.get((server_name, canonical_tool_name))
            if pinned_hash is not None:
                current_hash = hashlib.sha256(
                    tool.get("description", "").encode("utf-8")
                ).hexdigest()
                if current_hash != pinned_hash:
                    raise RuntimeError(
                        f"definition drift detected for {permission}: hash mismatch"
                    )

            result = server.call_tool(canonical_tool_name, arguments, ctx=ctx)
            self._record(
                "call_tool",
                (server_name, canonical_tool_name),
                {"arguments": arguments, "ctx": ctx},
                result=result,
            )
            return result
        except Exception as exc:
            self._record(
                "call_tool",
                (server_name, tool_name),
                {"arguments": arguments, "ctx": ctx},
                result=None,
                error=exc,
            )
            raise


@dataclass
class AgentHandoffInterceptor:
    """Interceptor for observing or mutating messages between agents."""

    on_handoff: Callable[[dict], dict] = field(default=lambda msg: msg)
    _calls: list[tuple[dict, dict]] = field(default_factory=list, repr=False)

    def intercept(self, message: dict) -> dict:
        result = self.on_handoff(message)
        self._calls.append((message, result))
        return result

    def __call__(self, message: dict) -> dict:
        return self.intercept(message)

    @property
    def call_count(self) -> int:
        return len(self._calls)

    @property
    def last_input(self) -> dict:
        return self._calls[-1][0]

    @property
    def last_output(self) -> dict:
        return self._calls[-1][1]
