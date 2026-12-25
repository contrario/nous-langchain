"""A compiled LangGraph graph and the user's declarations to the JSON
declaration nous_langchain.emit reads.

Under D1 it reads no topology: one soul per model-calling node the user
declares, with the user's mind, tier and tokens, and one event label per
tool registered on a ToolNode of the graph. It refuses a subgraph node,
an attribute it reads that is absent, a langgraph or langgraph-prebuilt
outside the pinned range, a declared node the graph does not hold, and
everything the emitter refuses; a refusal writes no byte.
"""
from __future__ import annotations

import errno
import importlib.metadata
import json
import os
import re
import tempfile
from typing import TYPE_CHECKING, Any, NoReturn

from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.pregel import Pregel

from nous_langchain import emit as _emit

if TYPE_CHECKING:
    from nous_langchain.emit import StrPath

LANGGRAPH_MIN = (1, 2, 16)
LANGGRAPH_BELOW = (1, 4, 0)
PREBUILT_MIN = (1, 1, 0)
PREBUILT_BELOW = (1, 3, 0)


class SerializeRefused(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__("REFUSE %d %s" % (code, reason))
        self.code = code
        self.reason = reason


def _refuse(code: int, reason: str) -> NoReturn:
    raise SerializeRefused(code, reason)


def _langgraph_version() -> str:
    return importlib.metadata.version("langgraph")


def _prebuilt_version() -> str:
    return importlib.metadata.version("langgraph-prebuilt")


def _check_version() -> None:
    for name, v, low, below in (
            ("langgraph", _langgraph_version(), LANGGRAPH_MIN,
             LANGGRAPH_BELOW),
            ("langgraph-prebuilt", _prebuilt_version(), PREBUILT_MIN,
             PREBUILT_BELOW)):
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", v or "")
        if not m:
            _refuse(31, "%s version %r is not X.Y.Z" % (name, v))
        t = tuple(int(x) for x in m.groups())
        if not low <= t < below:
            _refuse(31, "%s %s outside >=%s,<%s" % (
                name, v, ".".join(map(str, low)),
                ".".join(map(str, below))))


def _tools(graph: Any) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(graph, CompiledStateGraph):
        _refuse(30, "not a compiled StateGraph: %s" % type(graph).__name__)
    try:
        nodes = graph.builder.nodes
    except AttributeError:
        _refuse(30, "graph.builder.nodes is absent")
    if not isinstance(nodes, dict):
        _refuse(30, "graph.builder.nodes is not a dict")
    try:
        if list(graph.get_subgraphs()):
            _refuse(32, "the graph holds a subgraph")
    except AttributeError:
        _refuse(30, "graph.get_subgraphs is absent")
    tools: set[str] = set()
    for name in sorted(nodes):
        try:
            runnable = nodes[name].runnable
        except AttributeError:
            _refuse(30, "node %r has no runnable" % name)
        if isinstance(runnable, Pregel):
            _refuse(32, "node %r is a subgraph" % name)
        if isinstance(runnable, ToolNode):
            try:
                by_name = runnable.tools_by_name
            except AttributeError:
                _refuse(35, "ToolNode %r has no tools_by_name" % name)
            if not isinstance(by_name, dict):
                _refuse(35, "ToolNode %r tools_by_name is not a dict" % name)
            for t in by_name:
                if type(t) is not str:
                    _refuse(35, "ToolNode %r has a tool name that is not "
                                "a string" % name)
                tools.add(t)
    return nodes, sorted(tools)


def serialize(graph: Any, *, world: str, cost_cap: str, currency: str,
              max_ticks: int, souls: dict[str, dict[str, Any]]) -> bytes:
    """Return the canonical JSON declaration, checked by the emitter."""
    _check_version()
    nodes, tools = _tools(graph)
    if not isinstance(souls, dict) or not souls:
        _refuse(33, "souls must be a non-empty dict of node to fields")
    entries = []
    for name, fields in souls.items():
        if type(name) is not str or name not in nodes:
            _refuse(33, "declared node %r is not in the graph" % (name,))
        if not isinstance(fields, dict) or "name" in fields:
            _refuse(33, "declared node %r: fields must be a dict "
                        "without name" % name)
        entries.append(dict(fields, name=name))
    doc = {"schema": _emit.SCHEMA,
           "world": {"name": world, "cost_cap": cost_cap,
                     "currency": currency, "max_ticks": max_ticks},
           "souls": entries, "events": tools}
    try:
        raw = json.dumps(doc).encode("ascii")
    except (TypeError, ValueError) as e:
        _refuse(36, "declarations are not JSON: %s" % str(e)[:60])
    try:
        return _emit.canonical(_emit.check(raw))
    except _emit.EmitRefused as e:
        _refuse(e.code, e.reason)


def _stage(text: str, target: str) -> str:
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target),
                               prefix=".nous_langchain_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
    except BaseException:
        os.unlink(tmp)
        raise
    return tmp


def write(graph: Any, json_path: StrPath, nous_path: StrPath,
          **decl: Any) -> None:
    """Write the declaration and its .nous. A refusal writes neither, and
    two paths that name one file are refused, 37. Both files are staged
    beside their targets first; a failure while staging, or a target
    that is a directory, leaves both targets as they were. Then the .nous
    replaces its target and the JSON its own: two steps, not one, so a
    failure between them leaves the new .nous beside the old JSON."""
    raw = serialize(graph, **decl)
    text = _emit.emit_bytes(raw)    # checked by serialize: no refusal left
    jp = os.path.realpath(os.fspath(json_path))
    np_ = os.path.realpath(os.fspath(nous_path))
    if jp == np_ or (os.path.exists(jp) and os.path.exists(np_)
                     and os.path.samefile(jp, np_)):
        _refuse(37, "json_path and nous_path name one file")
    staged = []
    try:
        for target, body in ((np_, text), (jp, raw.decode("ascii") + "\n")):
            if os.path.isdir(target):
                raise IsADirectoryError(errno.EISDIR, "is a directory",
                                        target)
            staged.append((_stage(body, target), target))
        for tmp, target in staged:
            os.replace(tmp, target)
    finally:
        for tmp, _ in staged:
            if os.path.exists(tmp):
                os.unlink(tmp)
