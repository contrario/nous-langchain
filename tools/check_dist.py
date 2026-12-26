"""Compare a directory's wheel and sdist with a commit of this repository.

    python3 -I tools/check_dist.py DIST_DIR [COMMIT]

Run it in a checkout; COMMIT is HEAD by default. DIST_DIR holds one wheel
and one sdist, from a build or downloaded from PyPI. Every file tracked at
the commit is in the sdist with the same bytes, and beside them only
PKG-INFO; the wheel holds src/'s files with the same bytes, and beside
them only its .dist-info; both carry one metadata, which names the
commit's name and version. It reads the archives and extracts nothing.
Digests are printed, not compared: compression is the builder's zlib's.
Exit 0 the same, 2 a difference, 64 usage. Needs packaging.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

from packaging.metadata import Metadata


class Differs(Exception):
    pass


def _git(*args: str) -> bytes:
    p = subprocess.run(["git", *args], capture_output=True)
    if p.returncode != 0:
        raise Differs("git %s: %s" % (args[0], p.stderr.decode().strip()))
    return p.stdout


def resolve(name: str) -> str:
    """The id of the commit a name stands for, through an annotated tag."""
    p = subprocess.run(["git", "rev-parse", "--verify", "--quiet",
                        name + "^{commit}"], capture_output=True, text=True)
    if p.returncode != 0:
        raise Differs("%r is no commit here" % name)
    return p.stdout.strip()


def tracked(commit: str) -> dict[str, bytes]:
    out = {}
    for row in _git("ls-tree", "-r", "-z", commit).split(b"\0"):
        if row:
            meta, name = row.split(b"\t", 1)
            mode, kind, blob = meta.decode().split()
            if kind != "blob" or mode == "120000":
                raise Differs("%s is no plain file" % name.decode())
            out[name.decode()] = _git("cat-file", "blob", blob)
    return out


def _once(names: list[str], what: str) -> None:
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise Differs("%s holds %s twice" % (what, twice))


def sdist_files(path: Path) -> dict[str, bytes]:
    out, top = {}, path.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(path) as t:
        members = t.getmembers()
        _once([m.name for m in members], path.name)
        for m in members:
            if m.isdir():
                continue
            f = t.extractfile(m) if m.isreg() else None
            if f is None or not m.name.startswith(top):
                raise Differs("%s holds %s" % (path.name, m.name))
            out[m.name.removeprefix(top)] = f.read()
    return out


def wheel_files(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        _once(z.namelist(), path.name)
        return {n: z.read(n) for n in z.namelist()}


def _same(what: str, got: dict[str, bytes], want: dict[str, bytes]) -> None:
    for label, names in (
            ("lacks", want.keys() - got.keys()),
            ("adds", got.keys() - want.keys()),
            ("changes", {n for n in want.keys() & got.keys()
                         if want[n] != got[n]})):
        if names:
            raise Differs("%s %s %s" % (what, label, sorted(names)))


def check(dist: Path, commit: str) -> list[str]:
    files = sorted(dist.iterdir())
    wheels = [f for f in files if f.name.endswith(".whl")]
    sdists = [f for f in files if f.name.endswith(".tar.gz")]
    if len(files) != 2 or len(wheels) != 1 or len(sdists) != 1:
        raise Differs("%s holds %s, not one wheel and one sdist"
                      % (dist, [f.name for f in files]))
    commit = resolve(commit)
    tree = tracked(commit)
    project = tomllib.loads(tree["pyproject.toml"].decode())["project"]
    sdist = sdist_files(sdists[0])
    info = sdist.pop("PKG-INFO", b"")
    _same(sdists[0].name, sdist, tree)
    wheel = wheel_files(wheels[0])
    side = "%s-%s.dist-info/" % (project["name"].replace("-", "_"),
                                 project["version"])
    extra = {n: wheel.pop(n) for n in list(wheel) if n.startswith(side)}
    _same(wheels[0].name, wheel,
          {n.removeprefix("src/"): b for n, b in tree.items()
           if n.startswith("src/")})
    want = {side + n for n in ("METADATA", "WHEEL", "RECORD",
                               "licenses/LICENSE")}
    if set(extra) != want:
        raise Differs("%s holds %s" % (wheels[0].name, sorted(extra)))
    if extra[side + "licenses/LICENSE"] != tree["LICENSE"]:
        raise Differs("the wheel's LICENSE is not the commit's")
    if extra[side + "METADATA"] != info:
        raise Differs("METADATA and PKG-INFO are not the same")
    meta = Metadata.from_email(info, validate=True)
    if (meta.name, str(meta.version)) != (project["name"],
                                          project["version"]):
        raise Differs("the metadata names %s %s" % (meta.name,
                                                    meta.version))
    if (meta.description or "").strip() != (
            tree["README.md"].decode().strip()):
        raise Differs("the description is not the commit's README.md")
    return ["%s  %s" % (hashlib.sha256(f.read_bytes()).hexdigest(), f.name)
            for f in files] + ["SAME as %s: %d files in the sdist, %d in the "
                               "wheel" % (commit, len(tree), len(wheel))]


def main(argv: list[str]) -> int:
    if len(argv) not in (1, 2):
        print("usage: check_dist.py DIST_DIR [COMMIT]", file=sys.stderr)
        return 64
    try:
        print("\n".join(check(Path(argv[0]), (argv + ["HEAD"])[1])))
    except Exception as e:
        print("DIFFERS %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
