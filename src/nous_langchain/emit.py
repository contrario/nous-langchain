"""JSON declaration to .nous text. Standard library only.

The input is the declaration nous_langchain.serialize writes, or any
document of the same schema. Every check refuses over guess: a name is
never escaped or renamed, a missing field is never filled, and a refusal
writes no byte. The output is a declaration for the cost obligation and
for conformance; it has souls and no nervous_system, and NOUS is never
asked to run it.

  python3 -I -m nous_langchain.emit IN.json OUT.nous
  exit 0 written, 2 refused, 64 usage. An input it cannot read (25) or
  an output path it cannot write (26) is refused; nothing is written
  unless it exits 0.

What it accepts, core reads back unchanged: a model id part that starts
with 0 and another digit is refused, as core's INT drops the zero, and a
cost_cap core's float would read as another number is refused.
"""
from __future__ import annotations

import decimal
import hashlib
import json
import os
import re
import sys
import tempfile
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    StrPath = str | os.PathLike[str]

SCHEMA = "nous-langchain/decl/1"
MAX_BYTES = 65536
MAX_NAME = 64
MAX_SOULS = 64
MAX_EVENTS = 256
MAX_TOKENS = 10_000_000
MAX_TICKS = 1_000_000

HEADER = (
    "# EMITTED BY nous_langchain.emit FROM A DECLARATION (%s).\n"
    "# A DECLARATION FOR THE COST OBLIGATION AND FOR CONFORMANCE.\n"
    "# It is never run by NOUS: it holds souls and no nervous_system,\n"
    "# so NOUS would run them independently. Each heal block is empty:\n"
    "# core's validator requires the block (S003); no recovery is declared.\n"
    % SCHEMA
)

# The ASCII word literals of core's grammar (nous.lark), as get_grammar()
# returns it at the pinned core. tests/test_reserved.py holds the equality.
RESERVED = frozenset((
    "DNA", "EUR", "USD", "_", "abort_cycle", "action",
    "adaptive_recovery", "alert", "antibody_lifespan", "arousal",
    "assert", "at_most", "auto_evolve", "auto_learn", "before", "block",
    "body_template", "bond_with", "broadcast", "buffer_size",
    "cache_ttl", "capture", "clone_tier", "confidence", "consciousness",
    "constitutional", "cooldown", "cost_cap", "cycle", "decay_rate",
    "delegate", "deploy", "description", "dna", "dream_mind",
    "dream_system", "else", "emotions", "enabled", "endpoint",
    "energy_per_cycle", "events", "evolution", "evolve_together",
    "exporter", "fallback", "false", "fatigue", "fatigue_per_cycle",
    "fatigue_tier", "fitness", "for", "fsync", "gap_tracking", "gated",
    "goal_threshold", "goals", "guard", "headers", "heal", "heartbeat",
    "hibernate", "hibernate_threshold", "http_get", "http_post", "if",
    "immune_system", "import", "in", "inject_as", "inject_message",
    "input", "instinct", "intervene", "introspection_depth", "kind",
    "lattice", "law", "leads_to", "let", "listen", "log_only", "lower",
    "match", "max_cache", "max_clones", "max_energy", "max_ticks",
    "memory", "message", "metabolism", "method", "min_clones", "mind",
    "mitosis", "mode", "mutate", "nervous_system", "never_after",
    "noesis", "none", "now", "nsp", "null", "on", "oracle_threshold",
    "output", "path", "per", "perception", "policy", "raise",
    "recovery_idle_sec", "recovery_rate", "reflect_every", "remember",
    "replay", "resonate", "retire_cooldown", "retire_trigger", "retry",
    "returns", "rollback_if", "sample_rate", "schedule", "seed_base",
    "self", "self_model", "sense", "senses", "setup",
    "share_with_clones", "shared_memory", "shell", "signal", "silence",
    "sleep", "soul", "speak", "speculation_depth", "store", "strategy",
    "survive_if", "symbiosis", "sync_interval", "system", "telemetry",
    "test", "then", "timeout", "timezone", "tokens", "topology",
    "trace_llm", "trace_senses", "trigger", "trigger_idle_sec", "true",
    "until", "user", "valence", "verify", "wake", "wake_all", "weight",
    "window", "with", "world",
))

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TIER = re.compile(r"Tier[0-3][A-B]?|Groq|Together|Fireworks|Cerebras")
_PART = re.compile(r"[0-9]+[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*"
                   r"|[0-9]+")
_COST = re.compile(r"[0-9]{1,12}(\.[0-9]{1,12})?")
_ZERO = re.compile(r"0[0-9]")

_TOP = ("events", "schema", "souls", "world")
_WORLD = ("cost_cap", "currency", "max_ticks", "name")
_SOUL = ("input", "mind", "name", "output", "tier")


class EmitRefused(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__("REFUSE %d %s" % (code, reason))
        self.code = code
        self.reason = reason


def _refuse(code: int, reason: str) -> NoReturn:
    raise EmitRefused(code, reason)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            _refuse(13, "duplicate key %r" % k)
        out[k] = v
    return out


def _no_constant(name: str) -> NoReturn:
    _refuse(12, "non-finite number %s" % name)


def _keys(obj: Any, want: tuple[str, ...], where: str) -> None:
    if not isinstance(obj, dict):
        _refuse(16, "%s is not an object" % where)
    got = tuple(sorted(obj))
    if got != want:
        _refuse(15, "%s keys %s, want %s" % (where, list(got), list(want)))


def _int(v: object, lo: int, hi: int, where: str) -> int:
    if type(v) is not int or not lo <= v <= hi:
        _refuse(16, "%s must be an int in [%d, %d]" % (where, lo, hi))
    return v


def _str(v: object, where: str) -> str:
    if type(v) is not str:
        _refuse(16, "%s must be a string" % where)
    return v


def _name(v: object, where: str) -> str:
    v = _str(v, where)
    if len(v) > MAX_NAME or not _WORD.fullmatch(v):
        _refuse(17, "%s %r is not an ASCII identifier" % (where, v))
    if v in RESERVED or _TIER.fullmatch(v):
        _refuse(18, "%s %r is a word of the grammar" % (where, v))
    return v


def _model(v: object, where: str) -> str:
    v = _str(v, where)
    parts = v.split("-")
    if len(v) > MAX_NAME or not _WORD.fullmatch(parts[0]):
        _refuse(19, "%s %r is not a model name" % (where, v))
    for p in parts:
        if not _PART.fullmatch(p) or p in RESERVED:
            _refuse(19, "%s %r is not a model name" % (where, v))
        if _ZERO.match(p):
            _refuse(19, "%s %r has a part with a leading zero, which "
                        "core reads without it" % (where, v))
    return v


def check(doc_bytes: bytes) -> dict[str, Any]:
    """Return the declaration, normalized and sorted, or refuse."""
    if not isinstance(doc_bytes, (bytes, bytearray)):
        _refuse(10, "input must be bytes")
    if len(doc_bytes) > MAX_BYTES:
        _refuse(10, "input over %d bytes" % MAX_BYTES)
    if any(b > 127 for b in doc_bytes):
        _refuse(11, "input is not ASCII")
    try:
        doc = json.loads(bytes(doc_bytes).decode("ascii"),
                         object_pairs_hook=_pairs,
                         parse_constant=_no_constant)
    except EmitRefused:
        raise
    except (ValueError, RecursionError) as e:
        _refuse(12, "not JSON: %s" % str(e)[:60])
    _keys(doc, _TOP, "declaration")
    if doc["schema"] != SCHEMA:
        _refuse(14, "schema %r, want %r" % (doc["schema"], SCHEMA))
    w = doc["world"]
    _keys(w, _WORLD, "world")
    world: dict[str, Any] = {
        "name": _name(w["name"], "world name"),
        "cost_cap": _str(w["cost_cap"], "cost_cap"),
        "currency": _str(w["currency"], "currency"),
        "max_ticks": _int(w["max_ticks"], 1, MAX_TICKS, "max_ticks"),
    }
    if not _COST.fullmatch(world["cost_cap"]):
        _refuse(21, "cost_cap %r is not a decimal" % world["cost_cap"])
    if "." in world["cost_cap"]:
        read = str(float(world["cost_cap"]))
        if decimal.Decimal(read) != decimal.Decimal(world["cost_cap"]):
            _refuse(21, "cost_cap %r is read by core as %s" % (
                world["cost_cap"], read))
    if world["currency"] not in ("USD", "EUR"):
        _refuse(21, "currency %r" % world["currency"])
    souls_in = doc["souls"]
    if (not isinstance(souls_in, list)
            or not 1 <= len(souls_in) <= MAX_SOULS):
        _refuse(24, "souls must be a list of 1 to %d" % MAX_SOULS)
    souls: list[dict[str, Any]] = []
    for i, s in enumerate(souls_in):
        where = "soul %d" % i
        _keys(s, _SOUL, where)
        souls.append({
            "name": _name(s["name"], where + " name"),
            "mind": _model(s["mind"], where + " mind"),
            "tier": _str(s["tier"], where + " tier"),
            "input": _int(s["input"], 1, MAX_TOKENS, where + " input"),
            "output": _int(s["output"], 1, MAX_TOKENS, where + " output")})
        if not _TIER.fullmatch(souls[-1]["tier"]):
            _refuse(20, "%s tier %r" % (where, souls[-1]["tier"]))
    ev_in = doc["events"]
    if not isinstance(ev_in, list) or len(ev_in) > MAX_EVENTS:
        _refuse(24, "events must be a list of at most %d" % MAX_EVENTS)
    events = [_name(e, "event") for e in ev_in]
    names = [world["name"]] + [s["name"] for s in souls] + events
    if len(set(names)) != len(names):
        _refuse(23, "names must be distinct")
    return {"schema": SCHEMA, "world": world,
            "souls": sorted(souls, key=lambda s: s["name"]),
            "events": sorted(events)}


def canonical(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def emit_bytes(doc_bytes: bytes) -> str:
    doc = check(doc_bytes)
    w = doc["world"]
    out = [HEADER + "# decl sha256 %s" % hashlib.sha256(
               canonical(doc)).hexdigest(), "",
           "world %s {" % w["name"],
           "    cost_cap: %s %s" % (w["cost_cap"], w["currency"]),
           "    max_ticks: %d" % w["max_ticks"]]
    if doc["events"]:
        out += ["", "    events { %s }" % ", ".join(doc["events"])]
    out.append("}")
    for s in doc["souls"]:
        out += ["", "soul %s {" % s["name"],
                "    mind: %s @ %s" % (s["mind"], s["tier"]),
                "    tokens: input=%d output=%d" % (s["input"], s["output"]),
                "    heal {", "    }", "}"]
    return "\n".join(out) + "\n"


def write_text(text: str, out_path: StrPath) -> None:
    out_path = os.fspath(out_path)
    d = os.path.dirname(os.path.abspath(out_path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".nous_langchain_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write(doc_bytes: bytes, out_path: StrPath) -> str:
    text = emit_bytes(doc_bytes)
    write_text(text, out_path)
    return text


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: python3 -I -m nous_langchain.emit IN OUT\n")
        return 64
    try:
        with open(argv[0], "rb") as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError as e:
        sys.stderr.write("REFUSE 25 cannot read %s: %s\nNOTHING_WRITTEN\n"
                         % (argv[0], e.strerror or type(e).__name__))
        return 2
    try:
        text = write(raw, argv[1])
    except EmitRefused as e:
        sys.stderr.write("%s\nNOTHING_WRITTEN\n" % e)
        return 2
    except OSError as e:
        sys.stderr.write("REFUSE 26 cannot write %s: %s\nNOTHING_WRITTEN\n"
                         % (argv[1], e.strerror or type(e).__name__))
        return 2
    sys.stdout.write("WROTE %s %s\n" % (
        argv[1], hashlib.sha256(text.encode("ascii")).hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
