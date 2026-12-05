"""S509 gate SB: the recorder refuses, 63, a source_sha256 that is not the
sha256 of the .nous emit writes for its declaration (AUDIT F16). Core's
conformance refuses such a trace later, at the binding check; this moves
the refusal to before the run."""
import hashlib

import pytest

from conftest import TODAY
from nous_langchain import emit
from nous_langchain.record import NousRecorder, RecorderRefused

DECL = (b'{"events":[],"schema":"' + emit.SCHEMA.encode() +
        b'","souls":[{"input":1000,"mind":"claude-haiku-4-5","name":"model",'
        b'"output":200,"tier":"Tier1"}],"world":{"cost_cap":"0.50",'
        b'"currency":"USD","max_ticks":4,"name":"W"}}')


def build(pricing, source):
    from parser import parse_nous
    from smt_emit import emit_smt
    text = emit.emit_bytes(DECL)
    spec = emit_smt(parse_nous(text), pricing, source_text=text,
                    today=TODAY)
    return spec, NousRecorder(DECL, pricing, nous_version="t",
                              source_sha256=source(spec),
                              smt_spec_sha256=spec.sha256(),
                              pricing_sha256=pricing.sha256())


def test_b01_a_wrong_source_refuses_63(pricing):
    with pytest.raises(RecorderRefused) as e:
        build(pricing, lambda s: hashlib.sha256(b"other").hexdigest())
    assert e.value.code == 63 and "source_sha256" in str(e.value)


def test_b02_an_upper_case_copy_refuses_63(pricing):
    with pytest.raises(RecorderRefused) as e:
        build(pricing, lambda s: s.source_sha256.upper())
    assert e.value.code == 63


def test_b03_the_sha_of_the_emitted_nous_constructs(pricing):
    spec, rec = build(pricing, lambda s: s.source_sha256)
    assert spec.source_sha256 == hashlib.sha256(
        emit.emit_bytes(DECL).encode("ascii")).hexdigest()


def test_b04_a_sha_off_in_its_last_character_refuses_63(pricing):
    def near(s):
        last = "0" if s.source_sha256[-1] != "0" else "1"
        return s.source_sha256[:-1] + last
    with pytest.raises(RecorderRefused) as e:
        build(pricing, near)
    assert e.value.code == 63
