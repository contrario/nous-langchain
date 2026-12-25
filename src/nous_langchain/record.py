"""A LangChain callback handler that fills core's TraceRecorder.

It observes; it changes no run. Each chat model call that passes
through LangChain's callback manager becomes one llm_call of the graph
node that made it (the langgraph_node metadata), with the provider's
token counts and, as tick, the soul's own call ordinal. A call whose
model resolves, through the pricing table, to another canonical model
than the node's declared mind is recorded as soul "<node>@<canonical>",
which no declaration holds. An attempt that errors is an llm_call with
0 tokens; any charge for it is not seen. A model call inside a graph
invoked from a tool or a node function (its langgraph_checkpoint_ns
holds "|") is refused, not booked on the outer node. Each execution of
a tool call becomes a tool_call labelled with the tool's name, under the
soul and tick of the model call whose output asked for it, so a retried
call counts once per execution; a tool the declaration's events do not
name is refused, the empty list included. Usage is checked by an
allow-list: only cache_read among the input details and only reasoning
among the output details may be positive. No prompt, completion, tool
argument or tool output is recorded.

finalize() returns core's TraceEnvelope unsigned, with the trust triple
witnessed_run, realized, unattested. This module holds no key; the
envelope is signed elsewhere. A call made outside LangChain's callback
manager is not seen.

Every refusal is a RecorderRefused with a code:
  60 Python below 3.11            61 the declaration is refused
  62 a declared mind the pricing table does not resolve
  63 the subject binding is ill-formed, names another pricing table, or
     gives a source_sha256 that is not the sha256 of emit's .nous
  64 the recorder faulted         65 a model not identified or resolved,
                                     or called inside a nested graph
  66 usage_metadata missing or malformed
  67 a usage detail v1 does not price: any positive input detail but
     cache_read, any positive output detail but reasoning (cache
     writes, cache TTL breakdowns, service tiers, audio)
  68 a model call open at finalize, or ended without a start
  69 a tool call outside the declared events, or one no recorded model
     output asked for
  70 no run was seen: the recorder was not in the run's callbacks
  71 a second run on one recorder; a resume of the first run on its
     thread is not one
  72 from_manifest: the manifest cannot be read, its signature does not
     verify, or core's verdict in it is not that the bound holds
  73 a core module imported here is not the file nous-lang installed
60 to 63, 72 and 73 are raised at construction. 65 to 69 and 71 are
marked during the run and raised by finalize, the first one marked; 64,
an open call (68) and 70 are found by finalize.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import sys
import threading
from typing import TYPE_CHECKING, Any, NoReturn

from langchain_core.callbacks import BaseCallbackHandler
from pricing import PricingTable
from trace_recorder import TraceRecorder, TraceRecorderError

from nous_langchain import emit as _emit

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID

    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult
    from trace_recorder import TraceEnvelope

NO_NODE = "<no node>"
_UNSUPPORTED = object()
ALLOW_IN = frozenset({"cache_read"})
ALLOW_OUT = frozenset({"reasoning"})
CORE_MODULES = ("pricing", "trace_recorder")
# core's word, in a manifest, for a bound its Z3 leg found to hold
VERDICT = "proven"


class RecorderRefused(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__("REFUSE %d %s" % (code, reason))
        self.code = code
        self.reason = reason


def _refuse(code: int, reason: str) -> NoReturn:
    raise RecorderRefused(code, reason)


def _model_name(meta: dict[str, Any], params: Any
                ) -> tuple[str | None, str]:
    names = []
    v = meta.get("ls_model_name")
    if isinstance(v, str) and v:
        names.append(v)
    if isinstance(params, dict):
        for k in ("model", "model_name"):
            v = params.get(k)
            if isinstance(v, str) and v:
                names.append(v)
    if not names:
        return None, "a model call names no model"
    if len(set(names)) != 1:
        return None, "a model call names %d different models" % len(
            set(names))
    return names[0], ""


def _origin(name: str) -> str:
    """The file of a module, without running one not yet imported."""
    mod = sys.modules.get(name)
    if mod is not None:
        return getattr(mod, "__file__", None) or ""
    spec = importlib.util.find_spec(name)
    return (spec.origin if spec else None) or ""


def _check_core(names: tuple[str, ...] = CORE_MODULES) -> None:
    """73 unless each module is the file nous-lang installed: an
    application's own pricing.py comes first on sys.path. An editable
    install or a source checkout lists no such file: not checked."""
    try:
        dist = importlib.metadata.distribution("nous-lang")
    except importlib.metadata.PackageNotFoundError:
        return
    listed = {str(f) for f in dist.files or ()}
    for name in names:
        if name + ".py" not in listed:
            continue
        want = os.path.realpath(str(dist.locate_file(name + ".py")))
        got = os.path.realpath(_origin(name))
        if got != want:
            _refuse(73, "module %s is %s, not the one nous-lang installed"
                    % (name, got))


def _resumes(inputs: Any) -> bool:
    """What LangGraph is invoked with to go on from a checkpoint: None,
    or a langgraph.types.Command that resumes, known by its type's name
    so that this module does not import langgraph."""
    if inputs is None:
        return True
    t = type(inputs)
    return ((t.__module__, t.__name__) == ("langgraph.types", "Command")
            and getattr(inputs, "resume", None) is not None)


class NousRecorder(BaseCallbackHandler):
    """Pass it in one run's callbacks, and in those of its resumes; call
    finalize() once, after the run."""

    raise_error = False
    run_inline = False

    def __init__(self, declaration: bytes, pricing: PricingTable, *,
                 nous_version: str, source_sha256: str,
                 smt_spec_sha256: str, pricing_sha256: str,
                 clock: Callable[[], str] | None = None) -> None:
        if sys.version_info < (3, 11):
            _refuse(60, "Python %d.%d; 3.11 or later is required"
                    % tuple(sys.version_info[:2]))
        _check_core()
        try:
            doc = _emit.check(declaration)
        except _emit.EmitRefused as e:
            _refuse(61, "the declaration is refused: %s" % e)
        if not isinstance(pricing, PricingTable):
            _refuse(63, "pricing must be core's PricingTable")
        try:
            core = TraceRecorder(
                nous_version, doc["world"]["name"], source_sha256,
                smt_spec_sha256, pricing_sha256, clock,
                evidence_kind="witnessed_run", cost_binding="realized",
                provider_token_integrity="unattested")
        except TraceRecorderError as e:
            _refuse(63, str(e))
        if pricing.sha256() != pricing_sha256:
            _refuse(63, "the pricing table is not the one pricing_sha256 "
                        "names")
        minds: dict[str, str] = {}
        for s in doc["souls"]:
            try:
                minds[s["name"]] = pricing.resolve(s["mind"])[0]
            except KeyError:
                _refuse(62, "declared mind %r of %r does not resolve"
                        % (s["mind"], s["name"]))
        source = hashlib.sha256(
            _emit.emit_bytes(declaration).encode("ascii")).hexdigest()
        if source_sha256 != source:
            _refuse(63, "source_sha256 is not the sha256 of the .nous "
                        "emit writes for this declaration")
        self._pricing = pricing
        self._minds = minds
        self._events = frozenset(doc["events"])
        self._core = core
        self._lock = threading.Lock()
        self._open: dict[UUID, Any] = {}
        self._ticks: dict[str, int] = {}
        self._asks: dict[str, tuple[str, int]] = {}
        self._marks: list[tuple[int, str]] = []
        self._fault: str | None = None
        self._runs: set[UUID] = set()
        self._top = False
        self._thread: Any = None

    @classmethod
    def from_manifest(cls, declaration: bytes, pricing: PricingTable,
                      manifest: str, *,
                      clock: Callable[[], str] | None = None
                      ) -> NousRecorder:
        """A recorder bound to the manifest nous verify wrote for this
        declaration's .nous: its text, whose digests are taken from it.
        The signature is checked against the key the manifest carries,
        which names no party."""
        _check_core(CORE_MODULES + ("manifest",))
        from manifest import parse_manifest_json, verify_manifest_signature
        try:
            m, signature, key = parse_manifest_json(manifest)
            intact = verify_manifest_signature(m, signature, key)
        except Exception as e:
            _refuse(72, "the manifest cannot be read (%s)"
                    % type(e).__name__)
        if not intact:
            _refuse(72, "the manifest's signature does not verify")
        if m.verdict != VERDICT:
            _refuse(72, "the manifest's verdict is %r" % m.verdict)
        return cls(declaration, pricing, nous_version=m.nous_version,
                   source_sha256=m.source_sha256,
                   smt_spec_sha256=m.smt_spec_sha256,
                   pricing_sha256=m.pricing_sha256, clock=clock)

    @property
    def event_count(self) -> int:
        count: int = self._core.event_count
        return count

    @property
    def marks(self) -> tuple[tuple[int, str], ...]:
        with self._lock:
            return tuple(self._marks)

    def _guard(self, name: str, fn: Callable[..., None], *args: Any
               ) -> None:
        try:
            with self._lock:
                fn(*args)
        except Exception as e:
            with self._lock:
                if self._fault is None:
                    self._fault = "%s in %s" % (type(e).__name__, name)

    def _mark(self, code: int, reason: str) -> None:
        self._marks.append((code, reason))

    def on_chain_start(self, serialized: dict[str, Any], inputs: Any, *,
                       run_id: UUID, parent_run_id: UUID | None = None,
                       tags: list[str] | None = None,
                       metadata: dict[str, Any] | None = None,
                       **kwargs: Any) -> None:
        self._guard("on_chain_start", self._on_run, run_id, parent_run_id,
                    inputs, metadata)

    def on_retriever_start(self, serialized: dict[str, Any], query: str, *,
                           run_id: UUID, parent_run_id: UUID | None = None,
                           tags: list[str] | None = None,
                           metadata: dict[str, Any] | None = None,
                           **kwargs: Any) -> None:
        self._guard("on_retriever_start", self._runs.add, run_id)

    def on_chat_model_start(self, serialized: dict[str, Any],
                            messages: list[list[BaseMessage]], *,
                            run_id: UUID, parent_run_id: UUID | None = None,
                            tags: list[str] | None = None,
                            metadata: dict[str, Any] | None = None,
                            **kwargs: Any) -> None:
        self._guard("on_chat_model_start", self._on_start, run_id,
                    metadata, kwargs.get("invocation_params"))

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *,
                     run_id: UUID, parent_run_id: UUID | None = None,
                     tags: list[str] | None = None,
                     metadata: dict[str, Any] | None = None,
                     **kwargs: Any) -> None:
        self._guard("on_llm_start", self._on_completion_start, run_id)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID,
                   parent_run_id: UUID | None = None,
                   **kwargs: Any) -> None:
        self._guard("on_llm_end", self._on_end, run_id, response)

    def on_llm_error(self, error: BaseException, *, run_id: UUID,
                     parent_run_id: UUID | None = None,
                     **kwargs: Any) -> None:
        self._guard("on_llm_error", self._on_error, run_id)

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, *,
                      run_id: UUID, parent_run_id: UUID | None = None,
                      tags: list[str] | None = None,
                      metadata: dict[str, Any] | None = None,
                      inputs: dict[str, Any] | None = None,
                      **kwargs: Any) -> None:
        self._guard("on_tool_start", self._on_tool, run_id, serialized,
                    kwargs.get("tool_call_id"))

    def _on_run(self, run_id: UUID, parent: UUID | None, inputs: Any,
                metadata: Any) -> None:
        nested = parent is not None and parent in self._runs
        self._runs.add(run_id)
        if nested:
            return
        meta = metadata if isinstance(metadata, dict) else {}
        thread = meta.get("thread_id")
        if not self._top:
            self._top = True
            self._thread = thread
        elif (thread is None or thread != self._thread
                or not _resumes(inputs)):
            self._mark(71, "a second run on one recorder; make a new one "
                           "for each run")

    def _on_start(self, run_id: UUID, metadata: Any, params: Any) -> None:
        if run_id in self._open:
            self._mark(68, "a model call started twice")
        self._open[run_id] = _UNSUPPORTED
        meta = metadata if isinstance(metadata, dict) else {}
        node = meta.get("langgraph_node", NO_NODE)
        if not isinstance(node, str) or not node:
            self._mark(65, "langgraph_node is not a non-empty string")
            return
        ns = meta.get("langgraph_checkpoint_ns")
        if isinstance(ns, str) and "|" in ns:
            self._mark(65, "a model call inside a nested graph (node %r)"
                       % node)
            return
        name, why = _model_name(meta, params)
        if name is None:
            self._mark(65, "%s (node %r)" % (why, node))
            return
        try:
            canonical = self._pricing.resolve(name)[0]
        except KeyError:
            self._mark(65, "model %r of node %r does not resolve in the "
                           "pricing table" % (name, node))
            return
        declared = self._minds.get(node)
        soul = (node if declared is None or declared == canonical
                else "%s@%s" % (node, canonical))
        tick = self._ticks.get(soul, 0)
        self._ticks[soul] = tick + 1
        self._open[run_id] = (soul, tick)

    def _on_completion_start(self, run_id: UUID) -> None:
        self._mark(65, "a completion-model call is outside v1")
        self._open[run_id] = _UNSUPPORTED

    def _take(self, run_id: UUID) -> tuple[str, int] | None:
        if run_id not in self._open:
            self._mark(68, "a model call ended without a start")
            return None
        entry = self._open.pop(run_id)
        return None if entry is _UNSUPPORTED else entry

    def _on_end(self, run_id: UUID, response: Any) -> None:
        entry = self._take(run_id)
        if entry is None:
            return
        soul, tick = entry
        gens = getattr(response, "generations", None)
        if not (isinstance(gens, list) and len(gens) == 1
                and isinstance(gens[0], list) and len(gens[0]) == 1):
            self._mark(66, "a model call of %r returned other than one "
                           "generation" % soul)
            return
        msg = getattr(gens[0][0], "message", None)
        for tc in getattr(msg, "tool_calls", None) or []:
            tid = tc.get("id") if isinstance(tc, dict) else None
            if isinstance(tid, str) and tid:
                if tid in self._asks:
                    self._mark(69, "a tool_call id was asked for twice")
                self._asks[tid] = (soul, tick)
        usage = getattr(msg, "usage_metadata", None)
        if not isinstance(usage, dict):
            self._mark(66, "a model call of %r has no usage_metadata"
                       % soul)
            return
        tin, tout = usage.get("input_tokens"), usage.get("output_tokens")
        if (type(tin) is not int or type(tout) is not int
                or tin < 0 or tout < 0):
            self._mark(66, "a model call of %r has token counts that are "
                           "not non-negative ints" % soul)
            return
        for field, allow in (("input_token_details", ALLOW_IN),
                             ("output_token_details", ALLOW_OUT)):
            details = usage.get(field)
            if details is None:
                continue
            if not isinstance(details, dict):
                self._mark(66, "a model call of %r has a malformed %s"
                           % (soul, field))
                return
            for key in sorted(details):
                v = details[key]
                if type(v) is not int or v < 0:
                    self._mark(66, "a model call of %r has a malformed "
                                   "%s %r" % (soul, field, key))
                    return
                if v > 0 and key not in allow:
                    self._mark(67, "a model call of %r has %s %r = %d; v1 "
                                   "does not price it" % (soul, field, key,
                                                          v))
                    return
        self._core.record_llm_call(soul, tick, tin, tout)

    def _on_error(self, run_id: UUID) -> None:
        entry = self._take(run_id)
        if entry is not None:
            soul, tick = entry
            self._core.record_llm_call(soul, tick, 0, 0)

    def _on_tool(self, run_id: UUID, serialized: Any,
                 tool_call_id: Any) -> None:
        self._runs.add(run_id)
        name = (serialized.get("name") if isinstance(serialized, dict)
                else None)
        if not isinstance(name, str) or not name:
            self._mark(69, "a tool call without a name")
            return
        if name not in self._events:
            self._mark(69, "a call of tool %r outside the declared events "
                           "%s" % (name, sorted(self._events)))
            return
        ask = (self._asks.get(tool_call_id)
               if isinstance(tool_call_id, str) else None)
        if ask is None:
            self._mark(69, "a call of tool %r that no recorded model "
                           "output asked for" % name)
            return
        soul, tick = ask
        self._core.record_tool_call(soul, tick, "0", action=name)

    def finalize(self) -> TraceEnvelope:
        """The unsigned TraceEnvelope, or RecorderRefused."""
        with self._lock:
            if self._fault is not None:
                _refuse(64, "the recorder faulted (%s); its record is "
                            "incomplete" % self._fault)
            if self._marks:
                _refuse(*self._marks[0])
            if self._open:
                _refuse(68, "%d model call(s) still open"
                        % len(self._open))
            if not self._top and not self._core.event_count:
                _refuse(70, "no run was seen; pass the recorder in the "
                            "run's callbacks")
            return self._core.finalize()
