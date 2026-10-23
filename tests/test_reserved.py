"""PR: the emitter's reserved set is exactly core's grammar's ASCII word
literals; each is refused as a name; emitted names parse back unchanged."""
import json
import re

import pytest

from nous_langchain import emit as E

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _grammar_words():
    from grammar_data import get_grammar
    lits = set(re.findall(r'"([^"\\]+)"', get_grammar()))
    return {w for w in lits if w.isascii() and WORD.fullmatch(w)}


def test_reserved_equals_the_grammar_literals():
    words = _grammar_words()
    assert len(words) > 100
    assert set(E.RESERVED) == words


def _doc(soul_names, events):
    return json.dumps({
        "schema": E.SCHEMA,
        "world": {"name": "W", "cost_cap": "0.50", "currency": "USD",
                  "max_ticks": 8},
        "souls": [{"name": n, "mind": "claude-haiku-4-5", "tier": "Tier1",
                   "input": 100, "output": 10} for n in soul_names],
        "events": events}).encode()


@pytest.mark.parametrize("word", sorted(_grammar_words()))
def test_every_reserved_word_refused(word):
    with pytest.raises(E.EmitRefused):
        E.emit_bytes(_doc([word], []))


def test_round_trip_names():
    from parser import parse_nous
    souls = ["model", "Router", "Agent_1", "x", "Writer2"]
    events = ["get_weather", "search_docs", "lookup_v2"]
    prog = parse_nous(E.emit_bytes(_doc(souls, events)))
    assert sorted(s.name for s in prog.souls) == sorted(souls)
    assert list(prog.world.events) == sorted(events)
    assert prog.world.name == "W"
