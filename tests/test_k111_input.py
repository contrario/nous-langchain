"""K1.11 (K4.3 moved by the 00:27Z ruling): the emitter's strict input."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nous_langchain import emit as E

SRC = Path(__file__).resolve().parent.parent / "src"


def _d():
    return {"schema": E.SCHEMA,
            "world": {"name": "AgentLoop", "cost_cap": "0.50",
                      "currency": "USD", "max_ticks": 8},
            "souls": [{"name": "model", "mind": "claude-haiku-4-5",
                       "tier": "Tier1", "input": 4000, "output": 800}],
            "events": ["get_weather", "search_docs"]}


def _b(d):
    return json.dumps(d).encode()


def _refused(raw):
    with pytest.raises(E.EmitRefused):
        E.emit_bytes(raw)


def test_clean_doc_emits():
    assert E.emit_bytes(_b(_d())).startswith(E.HEADER)


def test_over_the_size_cap():
    d = _d()
    d["events"] = ["e%05d" % i for i in range(9000)]
    raw = _b(d)
    assert len(raw) > E.MAX_BYTES
    _refused(raw)


DUP = {
    "top": ('{"schema": ', '{"schema": "%s", "schema": ' % E.SCHEMA),
    "world": ('"world": {"name": "AgentLoop"',
              '"world": {"name": "AgentLoop", "name": "AgentLoop"'),
    "soul": ('"souls": [{"name": "model"',
             '"souls": [{"name": "model", "name": "model"'),
}


@pytest.mark.parametrize("where", sorted(DUP))
def test_duplicate_key_at_every_depth(where):
    old, new = DUP[where]
    text = json.dumps(_d())
    assert text.count(old) == 1
    with pytest.raises(E.EmitRefused) as e:
        E.emit_bytes(text.replace(old, new).encode("ascii"))
    assert e.value.code == 13


ESCAPED = {
    "cost_arabic": ("world", "cost_cap", "\u0661.\u0665", 21),
    "cost_fullwidth": ("world", "cost_cap", "\uff10.\uff15", 21),
    "mind_arabic": ("soul", "mind", "gpt-\u0665", 19),
    "mind_fullwidth": ("soul", "mind", "gpt-\uff15", 19),
}


def _set(d, where, key, value):
    {"top": d, "world": d["world"], "soul": d["souls"][0],
     "events": d["events"]}[where][key] = value
    return d


@pytest.mark.parametrize("case", sorted(ESCAPED))
def test_an_escaped_non_ascii_digit(case):
    where, key, value, code = ESCAPED[case]
    raw = _b(_set(_d(), where, key, value))
    assert raw.isascii()
    with pytest.raises(E.EmitRefused) as e:
        E.emit_bytes(raw)
    assert e.value.code == code


FIELDS = [("top", "schema"), ("world", "name"), ("world", "cost_cap"),
          ("world", "currency"), ("soul", "name"), ("soul", "mind"),
          ("soul", "tier"), ("events", 0)]
CHARS = ["\u0661", "\uff15", "\u00e9"]


@pytest.mark.parametrize("char", CHARS, ids=["u0661", "uff15", "u00e9"])
@pytest.mark.parametrize("field", FIELDS,
                         ids=["%s.%s" % f for f in FIELDS])
def test_every_string_field_refuses_an_escaped_non_ascii_char(field, char):
    d = _d()
    where, key = field
    node = {"top": d, "world": d["world"], "soul": d["souls"][0],
            "events": d["events"]}[where]
    node[key] = node[key] + char
    raw = _b(d)
    assert raw.isascii()
    _refused(raw)


def test_cli_refuses_an_escaped_digit_rc_2(tmp_path):
    bad = tmp_path / "in.json"
    bad.write_bytes(_b(_set(_d(), "world", "cost_cap", "\u0661.\u0665")))
    out = tmp_path / "out.nous"
    p = subprocess.run([sys.executable, "-I", "-c",
                        "import sys; sys.path.insert(0, %r); "
                        "from nous_langchain.emit import main; "
                        "sys.exit(main(sys.argv[1:]))" % str(SRC),
                        str(bad), str(out)], capture_output=True, text=True)
    assert p.returncode == 2, p.stderr
    assert not out.exists()
    assert "REFUSE 21" in p.stderr and "NOTHING_WRITTEN" in p.stderr
    assert sorted(x.name for x in tmp_path.iterdir()) == ["in.json"]


def test_no_unicode_class_in_the_patterns():
    import re
    bad = [n for n, v in sorted(vars(E).items())
           if isinstance(v, re.Pattern) and not v.flags & re.ASCII
           and re.search(r"\\[dDwWsSbB]", v.pattern)]
    assert bad == []


@pytest.mark.parametrize("where", ["top", "world", "soul"])
def test_extra_key(where):
    d = _d()
    {"top": d, "world": d["world"], "soul": d["souls"][0]}[where]["x"] = 1
    _refused(_b(d))


@pytest.mark.parametrize("where,key", [("top", "events"), ("top", "souls"),
                                       ("world", "max_ticks"),
                                       ("world", "currency")])
def test_missing_key(where, key):
    d = _d()
    del {"top": d, "world": d["world"]}[where][key]
    _refused(_b(d))


def test_non_ascii_bytes():
    _refused(_b(_d()).replace(b'"AgentLoop"', '"Agent\u03bbLoop"'.encode()))


def test_wrong_schema():
    d = _d()
    d["schema"] = "nous-langchain/decl/2"
    _refused(_b(d))


def test_not_json():
    _refused(b"{world AgentLoop}")


def test_duplicate_soul_names():
    d = _d()
    d["souls"].append(dict(d["souls"][0]))
    _refused(_b(d))


def test_event_named_as_a_soul():
    d = _d()
    d["events"].append("model")
    _refused(_b(d))


def test_bad_currency():
    d = _d()
    d["world"]["currency"] = "GBP"
    _refused(_b(d))


def test_no_souls():
    d = _d()
    d["souls"] = []
    _refused(_b(d))


def test_write_on_refusal_writes_nothing(tmp_path):
    d = _d()
    d["x"] = 1
    with pytest.raises(E.EmitRefused):
        E.write(_b(d), tmp_path / "out.nous")
    assert list(tmp_path.iterdir()) == []


def test_cli_refusal_rc_and_no_file(tmp_path):
    bad = tmp_path / "in.json"
    d = _d()
    d["world"]["x"] = 1
    bad.write_bytes(_b(d))
    out = tmp_path / "out.nous"
    p = subprocess.run([sys.executable, "-I", "-c",
                        "import sys; sys.path.insert(0, %r); "
                        "from nous_langchain.emit import main; "
                        "sys.exit(main(sys.argv[1:]))" % str(SRC),
                        str(bad), str(out)], capture_output=True, text=True)
    assert p.returncode == 2
    assert not out.exists()
    assert "REFUSE" in p.stderr


def test_cli_success_writes_the_file(tmp_path):
    good = tmp_path / "in.json"
    good.write_bytes(_b(_d()))
    out = tmp_path / "out.nous"
    p = subprocess.run([sys.executable, "-I", "-c",
                        "import sys; sys.path.insert(0, %r); "
                        "from nous_langchain.emit import main; "
                        "sys.exit(main(sys.argv[1:]))" % str(SRC),
                        str(good), str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert out.read_text().startswith(E.HEADER)
