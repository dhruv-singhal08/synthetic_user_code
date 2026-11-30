"""The product's session APIs for node evaluation and RCA (D266): one GET per session.

``eval_url`` returns the node trace (evaluation contract v1.0); ``raw_url`` the full raw log.
Both are plain GETs with ``{session_id}`` filled in (headers optional, no auth by default). A
failure is a ``NodeTraceError`` with the reason; the caller records it per question.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from urllib.parse import quote

from synthetic_user.adapters.http_common import HttpRequest, HttpResult, host
from synthetic_user.adapters.http_json import urllib_transport
from synthetic_user.core.exceptions import ProductAdapterError
from synthetic_user.core.trace import record_node_api
from synthetic_user.models.node_eval import NodeTrace, TraceApi

Transport = Callable[[HttpRequest], Awaitable[HttpResult]]
# Characters of an error body quoted in the reason.
MAX_ERROR_BODY_CHARS = 300
# Characters of a raw session log shown in run.log (the RCA call's condensed log is logged too).
RAW_PREVIEW_CHARS = 3_000


class NodeTraceError(ProductAdapterError):
    """A node trace / raw log could not be fetched or read."""


class NodeTraceClient:
    def __init__(self, api: TraceApi, transport: Transport | None = None) -> None:
        self._api = api
        self._transport = transport or urllib_transport

    @property
    def has_raw_log(self) -> bool:
        return self._api.raw_url is not None

    async def node_trace(self, session_id: str) -> NodeTrace:
        body = await self._get(self._api.eval_url, session_id, preview=False)
        try:
            trace = NodeTrace.model_validate(json.loads(body))
        except ValueError as exc:  # JSON or schema error
            raise NodeTraceError(
                f"node trace of session {session_id} is not readable: {exc}"
            ) from exc
        if trace.status != "complete":
            raise NodeTraceError(f"node trace of session {session_id} is {trace.status!r}")
        return trace

    async def raw_log(self, session_id: str) -> str:
        if self._api.raw_url is None:
            raise NodeTraceError("the node information has no trace_api.raw_url")
        return await self._get(self._api.raw_url, session_id, preview=True)

    async def _get(self, template: str, session_id: str, *, preview: bool) -> str:
        """GET with ``{session_id}`` filled; every call is a NODE API block in run.log (header
        names only; a raw log is shown as its size and first characters: the condensed log the
        RCA call used is in its LLM CALL block)."""
        url = template.replace("{session_id}", quote(session_id, safe=""))
        request = HttpRequest(
            method="GET",
            url=url,
            headers={"accept": "application/json", **self._api.headers},
            body=None,
            timeout=self._api.timeout_seconds,
            ssl_verify=self._api.ssl_verify,
        )
        names = sorted(self._api.headers)
        try:
            result = await self._transport(request)
        except (ProductAdapterError, TimeoutError) as exc:
            record_node_api(url=url, header_names=names, status=None, body=None, error=str(exc))
            raise NodeTraceError(f"GET {host(url)} failed: {exc}") from exc
        text = result.body.decode("utf-8", errors="replace")
        shown = (
            f"{len(text):,} characters; first {RAW_PREVIEW_CHARS:,}:\n{text[:RAW_PREVIEW_CHARS]}"
            if preview and len(text) > RAW_PREVIEW_CHARS
            else text
        )
        record_node_api(url=url, header_names=names, status=result.status, body=shown, error=None)
        if result.status != 200:
            raise NodeTraceError(
                f"GET {host(url)} returned HTTP {result.status}: {text[:MAX_ERROR_BODY_CHARS]}"
            )
        return text
