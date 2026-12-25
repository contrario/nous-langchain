"""The seal's custody, K4.1 as ruled at 08:57Z: tools/nlc_seal.py stores
no private key on disk; a key made in memory for one run is permitted.
Read: its imports and names. Run: the files a seal leaves behind."""
import ast
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import decl_b
from g2_support import Fake, ai, chain, recorder
from nous_langchain.serialize import serialize

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
SEAL = TOOLS / "nlc_seal.py"
BANNED = ("load_pem_private_key", "load_der_private_key",
          "load_ssh_private_key", "private_bytes", "PrivateFormat",
          "BestAvailableEncryption", "NoEncryption",
          "load_or_create_keypair", "default_key_path")


def _tree(path=SEAL):
    return ast.parse(path.read_text())


def _imported(path):
    got = set()
    for n in ast.walk(_tree(path)):
        if isinstance(n, ast.Import):
            got |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            got.add(n.module.split(".")[0])
    return got


def test_tools_holds_the_seal_and_one_reader_without_keys():
    assert sorted(p.name for p in TOOLS.iterdir()
                  if p.name != "__pycache__") == ["check_dist.py",
                                                  "nlc_seal.py"]
    assert _imported(TOOLS / "check_dist.py") == {
        "__future__", "hashlib", "packaging", "pathlib", "subprocess",
        "sys", "tarfile", "tomllib", "zipfile"}


def test_imports_are_the_stdlib_core_and_cryptography():
    got = _imported(SEAL)
    assert {"nous_trace", "cryptography"} <= got
    assert got <= set(sys.stdlib_module_names) | {"nous_trace",
                                                  "cryptography"}


def test_no_name_that_stores_or_loads_a_key():
    text = SEAL.read_text()
    assert [b for b in BANNED if b in text] == []


def test_the_private_key_is_only_generated():
    tree = _tree()
    parent = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parent[c] = p
    uses = [n for n in ast.walk(tree)
            if isinstance(n, ast.Name) and n.id == "Ed25519PrivateKey"]
    assert uses
    for n in uses:
        att = parent.get(n)
        assert isinstance(att, ast.Attribute) and att.attr == "generate"
        assert isinstance(parent.get(att), ast.Call)


def _holds_private_key_for(data, pub):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey as K,
    )
    for i in range(len(data) - 31):
        if K.from_private_bytes(data[i:i + 32]).public_key() \
                .public_bytes_raw() == pub:
            return True
    return False


def test_a_seal_leaves_in_and_out_and_no_key(pricing, tmp_path):
    work, home = tmp_path / "w", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    models = {"Router": Fake(model="gpt-5-mini", script=[ai()]),
              "Researcher": Fake(model="deepseek-flash", script=[ai()]),
              "Writer": Fake(model="claude-haiku-4-5", script=[ai()])}
    g = chain(models)
    rec = recorder(serialize(g, **decl_b()), pricing)
    g.invoke({"n": 0}, {"callbacks": [rec]})
    env = rec.finalize()
    (work / "in.json").write_text(json.dumps(env.persisted_dict()))
    r = subprocess.run([sys.executable, "-I", str(SEAL), "in.json",
                        "out.json"], cwd=work, capture_output=True,
                       text=True, env={"PATH": os.environ.get("PATH", ""),
                                       "HOME": str(home)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(os.listdir(work)) == ["in.json", "out.json"]
    assert list(home.iterdir()) == []
    pub = base64.b64decode(json.loads((work / "out.json").read_text())
                           ["signature"]["public_key_b64"])
    for f in work.iterdir():
        data = f.read_bytes()
        assert b"PRIVATE KEY" not in data
        assert not _holds_private_key_for(data, pub)
