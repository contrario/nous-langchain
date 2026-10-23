"""K4.1, the half G2 builds: the recorder finalizes unsigned and the
package holds no key-loading path. The signing half (a nous command in
a separate process) is G4's; core has none at the pinned commit."""
import inspect
from pathlib import Path

from conftest import decl_a
from g2_support import Fake, agent, ai, invoke, recorder
from nous_langchain.serialize import serialize

PKG = Path(__file__).resolve().parent.parent / "src" / "nous_langchain"
NAMES = ("Ed25519PrivateKey", "load_pem_private_key",
         "load_der_private_key", "load_ssh_private_key", "sign_trace",
         "private_key", "private_bytes")


def test_no_key_names_in_the_package():
    for f in sorted(PKG.glob("*.py")):
        text = f.read_text()
        assert [n for n in NAMES if n in text] == [], f.name


def test_finalize_takes_no_key():
    from nous_langchain.record import NousRecorder
    assert list(inspect.signature(NousRecorder.finalize).parameters) == [
        "self"]


def test_the_envelope_is_unsigned_and_witnessed(pricing):
    g = agent(Fake(model="claude-haiku-4-5", script=[ai()]))
    rec = recorder(serialize(g, **decl_a()), pricing)
    invoke(g, rec)
    env = rec.finalize()
    assert env.signature is None
    assert (env.evidence_kind, env.cost_binding,
            env.provider_token_integrity) == (
        "witnessed_run", "realized", "unattested")
