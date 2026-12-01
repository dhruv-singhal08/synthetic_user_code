"""The product's session APIs for node evaluation and RCA (D266, D273).

Node traces (evaluation contract v1.0) come in batches when the contract has ``batch``: ONE POST
of ``{**body, session_ids_field: [ids]}`` returns ``{results_field: [trace, ...]}``, each trace
found by its own ``session_id``; else one GET of ``eval_url`` per session. ``raw_url`` returns a
session's full raw log (RCA). ``{session_id}`` is filled in; headers optional, no auth by default:
a header value refers to the environment (``${VAR}``) and a credential header (Authorization,
*token*, *key*, ...) must, so no secret is ever written in the contract stored with the run; the
resolved values are scrubbed from every error and log line (D274).
A timeout, connection error or HTTP 408 / 429 / 5xx is retried (``retries``, waiting
``wait_seconds`` x attempt; D271), and so is a session whose trace is not complete (e.g. status
"error" or "running") or is missing from a batch response (D277). A failure is a
``NodeTraceError`` (or, for one session of a batch, its reason, quoting the trace's own messages
and its failed node runs); the caller records it per question (never as a judged question).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from urllib.parse import quote

from synthetic_user.adapters.http_common import (
    HttpRequest,
    HttpResult,
    host,
    is_credential_header,
    resolve_headers,
    scrub_text,
)
from synthetic_user.adapters.http_json import urllib_transport
from synthetic_user.core.exceptions import ConfigError, ProductAdapterError
from synthetic_user.core.trace import record_node_api
from synthetic_user.models.node_eval import NodeTrace, TraceApi

Transport = Callable[[HttpRequest], Awaitable[HttpResult]]
# Characters of an error body quoted in the reason.
MAX_ERROR_BODY_CHARS = 300
# Characters of a raw session log shown in run.log (the RCA call's condensed log is logged too).
RAW_PREVIEW_CHARS = 3_000
_RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
# Trace contract fields that are not the trace's own message (the rest of its scalar top-level
# fields are quoted when it is not complete).
_CONTRACT_FIELDS = frozenset({"contract_version", "session_id", "status", "current_date"})


class NodeTraceError(ProductAdapterError):
    """A node trace / raw log could not be fetched or read."""


class IncompleteTraceError(NodeTraceError):
    """The trace is not complete, or a batch response lacks the session: asked for again."""


def literal_credentials(headers: Mapping[str, str]) -> list[str]:
    """Credential headers whose value is written in the contract instead of ``${VAR}``."""
    return [
        name for name, value in headers.items() if is_credential_header(name) and "${" not in value
    ]


class NodeTraceClient:
    def __init__(
        self,
        api: TraceApi,
        transport: Transport | None = None,
        *,
        retries: int = 0,
        wait_seconds: float = 0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        literal = literal_credentials(api.headers)
        if literal:
            raise ConfigError(
                f"node API header(s) {', '.join(literal)} hold a literal value: write "
                "${ENV_VAR} and set that environment variable (no secret in the contract)"
            )
        resolved = resolve_headers(api.headers, env or {})
        self._api = api
        self._headers = resolved.values
        self._secrets = resolved.secrets
        self._transport = transport or urllib_transport
        self._retries = retries
        self._wait_seconds = wait_seconds

    @property
    def has_raw_log(self) -> bool:
        return self._api.raw_url is not None

    @property
    def batch_size(self) -> int:
        """Sessions per node-trace call (1 without a batch API)."""
        return self._api.batch.max_sessions if self._api.batch is not None else 1

    async def node_trace(self, session_id: str) -> NodeTrace:
        """One session's node trace (eval_url, else a batch of one)."""
        if self._api.eval_url is None:
            result = (await self.node_traces([session_id]))[session_id]
            if isinstance(result, str):
                raise NodeTraceError(result)
            return result
        url = self._api.eval_url.replace("{session_id}", quote(session_id, safe=""))
        text = await self._call("GET", url, None, preview=False)
        try:
            document = json.loads(text)
        except ValueError as exc:
            raise NodeTraceError(f"node trace of session {session_id} is not JSON: {exc}") from exc
        return _parse(document, session_id)

    async def node_traces(self, session_ids: Sequence[str]) -> dict[str, NodeTrace | str]:
        """session id -> its trace, or why it is unavailable. A session whose trace is not
        complete or is missing from a batch response is asked for again, up to ``retries``
        times, waiting ``wait_seconds`` x attempt (D277). One POST per attempt with a batch API
        (raises ``NodeTraceError`` when the first call fails as a whole), else one GET per
        session."""
        out: dict[str, NodeTrace | str] = {}
        pending = list(dict.fromkeys(session_ids))
        attempt = 0
        while pending:
            attempt += 1
            try:
                fetched = await self._fetch_traces(pending)
            except NodeTraceError as exc:
                if attempt == 1:
                    raise
                fetched = dict.fromkeys(pending, exc)
            again = [s for s in pending if isinstance(fetched[s], IncompleteTraceError)]
            last = attempt > self._retries or not again
            for session_id in pending:
                found = fetched[session_id]
                if isinstance(found, NodeTrace):
                    out[session_id] = found
                elif last or session_id not in again:
                    asked = f" (asked {attempt} times)" if attempt > 1 else ""
                    out[session_id] = self._scrub(f"{found}{asked}")
            if last:
                break
            await asyncio.sleep(self._wait_seconds * attempt)
            pending = again
        return out

    async def _fetch_traces(
        self, session_ids: Sequence[str]
    ) -> dict[str, NodeTrace | NodeTraceError]:
        """One attempt: session id -> its trace or the error."""
        batch = self._api.batch
        if batch is None:
            out: dict[str, NodeTrace | NodeTraceError] = {}
            for session_id in session_ids:
                try:
                    out[session_id] = await self.node_trace(session_id)
                except NodeTraceError as exc:
                    out[session_id] = exc
            return out
        body = json.dumps({**batch.body, batch.session_ids_field: list(session_ids)}).encode()
        text = await self._call("POST", batch.url, body, preview=True)
        try:
            items = json.loads(text)[batch.results_field]
        except (ValueError, KeyError, TypeError) as exc:
            raise NodeTraceError(
                f"batch response has no {batch.results_field!r} list: {exc}"
            ) from exc
        if not isinstance(items, list):
            raise NodeTraceError(f"batch response {batch.results_field!r} is not a list")
        found = {
            item["session_id"]: item
            for item in items
            if isinstance(item, dict) and isinstance(item.get("session_id"), str)
        }
        result: dict[str, NodeTrace | NodeTraceError] = {}
        for session_id in session_ids:
            if session_id not in found:
                result[session_id] = IncompleteTraceError(
                    f"session {session_id} is not in the batch response"
                )
                continue
            try:
                result[session_id] = _parse(found[session_id], session_id)
            except NodeTraceError as exc:
                result[session_id] = exc
        return result

    async def raw_log(self, session_id: str) -> str:
        if self._api.raw_url is None:
            raise NodeTraceError("the node API contract has no raw_url")
        url = self._api.raw_url.replace("{session_id}", quote(session_id, safe=""))
        return await self._call("GET", url, None, preview=True)

    async def _call(self, method: str, url: str, body: bytes | None, *, preview: bool) -> str:
        """One call, retried when transient; every attempt is a NODE API block in run.log (header
        names only; a long response is shown as its size and first characters: the traces each
        question was judged on are in its NODE EVALUATION TRACE / LLM CALL blocks)."""
        headers = {"accept": "application/json", **self._headers}
        if body is not None:
            headers["content-type"] = "application/json"
        request = HttpRequest(
            method=method,
            url=url,
            headers=headers,
            body=body,
            timeout=self._api.timeout_seconds,
            ssl_verify=self._api.ssl_verify,
        )
        names = sorted(self._api.headers)
        sent = body.decode("utf-8") if body is not None else None
        attempt = 0
        while True:
            attempt += 1
            last = attempt > self._retries
            try:
                result = await self._transport(request)
            except (ProductAdapterError, TimeoutError) as exc:
                record_node_api(
                    method=method,
                    url=url,
                    header_names=names,
                    request=sent,
                    status=None,
                    body=None,
                    error=self._scrub(f"{exc} (attempt {attempt})"),
                )
                if last:
                    raise NodeTraceError(
                        self._scrub(
                            f"{method} {host(url)} failed after {attempt} attempt(s): {exc}"
                        )
                    ) from exc
                await asyncio.sleep(self._wait_seconds * attempt)
                continue
            if result.status in _RETRY_STATUS and not last:
                record_node_api(
                    method=method,
                    url=url,
                    header_names=names,
                    request=sent,
                    status=result.status,
                    body=None,
                    error=f"HTTP {result.status} (attempt {attempt}); retrying",
                )
                await asyncio.sleep(self._wait_seconds * attempt)
                continue
            break
        text = result.body.decode("utf-8", errors="replace")
        shown = (
            f"{len(text):,} characters; first {RAW_PREVIEW_CHARS:,}:\n{text[:RAW_PREVIEW_CHARS]}"
            if preview and len(text) > RAW_PREVIEW_CHARS
            else text
        )
        record_node_api(
            method=method,
            url=url,
            header_names=names,
            request=sent,
            status=result.status,
            body=self._scrub(shown),
            error=None,
        )
        if result.status != 200:
            raise NodeTraceError(
                self._scrub(
                    f"{method} {host(url)} returned HTTP {result.status}: "
                    f"{text[:MAX_ERROR_BODY_CHARS]}"
                )
            )
        return text

    def _scrub(self, text: str) -> str:
        return scrub_text(text, self._secrets)


def _parse(document: object, session_id: str) -> NodeTrace:
    try:
        trace = NodeTrace.model_validate(document)
    except ValueError as exc:  # schema error
        raise NodeTraceError(f"node trace of session {session_id} is not readable: {exc}") from exc
    if trace.status != "complete":
        raise IncompleteTraceError(_incomplete(document, trace, session_id))
    return trace


def _incomplete(document: object, trace: NodeTrace, session_id: str) -> str:
    """Why a trace is not complete, in the trace's own words: its scalar top-level fields other
    than the contract's (whatever the API reports, e.g. an error message) and the node runs that
    report an error."""
    parts = [f"node trace of session {session_id} has status {trace.status!r}"]
    if isinstance(document, dict):
        said = {
            key: value
            for key, value in document.items()
            if key not in _CONTRACT_FIELDS
            and isinstance(value, str | int | float | bool)
            and value != ""
        }
        if said:
            parts.append(f"the trace says {json.dumps(said)[:MAX_ERROR_BODY_CHARS]}")
    failed = [
        f"{r.key} ({r.error or r.status})"
        for r in trace.node_runs
        if r.status == "error" or r.error
    ]
    runs = f"{len(trace.node_runs)} node run(s) recorded"
    if failed:
        runs += f", with an error: {', '.join(failed)}"[:MAX_ERROR_BODY_CHARS]
    parts.append(runs)
    return "; ".join(parts)
