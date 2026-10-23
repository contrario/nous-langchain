#!/usr/bin/env python3
"""nlc_seal: seal a recorded, unsigned NOUS trace for core's conformance.

  python3 -I nlc_seal.py IN.json OUT.json

Run in a venv of core's wheel; it imports core's nous_trace and the
standard library, and no LangChain package. It reads IN, a TraceEnvelope
with no signature, seals its canonical body with a key generated for
this run, as core's own runner seals the traces it emits, and writes
OUT, which must not exist, in core's persisted form
(TraceEnvelope.persisted_dict, as core's runner writes it). The key is
never written. The seal evidences
that the bytes are unchanged since sealing, against the key the trace
carries; it names no party.
Exit 0 sealed, 2 refused (nothing written), 64 usage.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

MAX_BYTES = 16 * 1024 * 1024


def refuse(msg: str) -> int:
    print("REFUSE %s" % msg)
    print("NOTHING_WRITTEN")
    return 2


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: nlc_seal.py IN.json OUT.json")
        return 64
    src, dst = argv[1], argv[2]
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
    )
    from nous_trace import TraceEnvelope, sign_trace, verify_trace_signature
    if os.path.lexists(dst):
        return refuse("OUT exists")
    try:
        with open(src, "rb") as f:
            raw = f.read(MAX_BYTES + 1)
    except OSError as e:
        return refuse("IN unreadable: %s" % type(e).__name__)
    if len(raw) > MAX_BYTES:
        return refuse("IN over %d bytes" % MAX_BYTES)
    try:
        env = TraceEnvelope(**json.loads(raw.decode("utf-8")))
    except Exception as e:
        return refuse("IN is not a TraceEnvelope: %s" % type(e).__name__)
    if env.signature is not None:
        return refuse("IN is already sealed")
    body = env.canonical_body_bytes()
    sealed = sign_trace(env, Ed25519PrivateKey.generate())
    if (sealed.canonical_body_bytes() != body
            or not verify_trace_signature(sealed)):
        return refuse("the seal did not verify")
    doc = sealed.persisted_dict()
    flat = json.dumps({k: v for k, v in doc.items() if k != "signature"},
                      sort_keys=True, separators=(",", ":"))
    if flat.encode("utf-8") != body:
        return refuse("the persisted form does not carry the sealed body")
    data = json.dumps(doc, indent=2, ensure_ascii=False).encode("utf-8")
    d = os.path.dirname(os.path.abspath(dst))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".nlc_seal_")
    try:
        os.write(fd, data)
        os.fsync(fd)
        os.fchmod(fd, 0o644)
    finally:
        os.close(fd)
    try:
        os.link(tmp, dst)
    except FileExistsError:
        os.unlink(tmp)
        return refuse("OUT appeared while sealing")
    os.unlink(tmp)
    print("BODY_SHA256 %s" % hashlib.sha256(body).hexdigest())
    print("EVENTS %d" % len(sealed.events))
    print("SEAL_PUBLIC_KEY %s" % sealed.signature.public_key_b64)
    print("WROTE %s %s" % (dst, hashlib.sha256(data).hexdigest()))
    lc = sorted(m for m in sys.modules
                if m.split(".")[0] in ("langchain", "langgraph",
                                        "langchain_core"))
    print("LANGCHAIN_MODULES %d" % len(lc))
    print("SEALED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
