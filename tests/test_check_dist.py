"""tools/check_dist.py: a wheel and an sdist hold one commit's files. The
archives are made here from a small repository, then edited one way each."""
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "check_dist.py"
SIDE = "p_q-1.0.dist-info/"
META = ("Metadata-Version: 2.4\nName: p-q\nVersion: 1.0\n"
        "Description-Content-Type: text/markdown\n\n# p\n")
TREE = {"pyproject.toml": '[project]\nname = "p-q"\nversion = "1.0"\n',
        "README.md": "# p\n", "LICENSE": "MIT\n", ".github/x.yml": "a: 1\n",
        "src/p_q/__init__.py": "X = 1\n", "tests/test_a.py": "\n"}


def _git(cwd, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", *args], cwd=cwd, env=env,
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    for name, text in TREE.items():
        f = r / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "x")
    return r


def _sdist():
    return {"p_q-1.0/" + n: t for n, t in {**TREE, "PKG-INFO": META}.items()}


def _wheel():
    return {"p_q/__init__.py": "X = 1\n", SIDE + "METADATA": META,
            SIDE + "WHEEL": "w", SIDE + "RECORD": "r",
            SIDE + "licenses/LICENSE": "MIT\n"}


def _write(tmp_path, sdist, wheel, more=()):
    d = tmp_path / "dist"
    d.mkdir()
    with tarfile.open(d / "p_q-1.0.tar.gz", "w:gz") as t:
        for n, text in list(sdist.items()) + [
                x for k, *x in more if k == "sdist"]:
            i = tarfile.TarInfo(n)
            if text is None:
                i.type, i.linkname = tarfile.SYMTYPE, "/etc/passwd"
                t.addfile(i)
                continue
            i.size = len(text.encode())
            t.addfile(i, io.BytesIO(text.encode()))
    with zipfile.ZipFile(d / "p_q-1.0-py3-none-any.whl", "w") as z:
        for n, text in wheel.items():
            z.writestr(n, text)
    return d


def _run(repo, *args):
    p = subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)],
                       cwd=repo, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def test_c01_the_commits_own_files_pass(repo, tmp_path):
    rc, out = _run(repo, _write(tmp_path, _sdist(), _wheel()))
    assert rc == 0, out
    assert "SAME as " in out and "6 files in the sdist, 1 in the wheel" in out


@pytest.mark.parametrize("part,name,text,word", [
    ("sdist", "p_q-1.0/src/p_q/__init__.py", "X = 2\n", "changes"),
    ("sdist", "p_q-1.0/.github/x.yml", None, "lacks"),
    ("sdist", "p_q-1.0/setup.cfg", "x", "adds"),
    ("sdist", "other/x", "x", "holds"),
    ("wheel", "p_q/__init__.py", "X = 2\n", "changes"),
    ("wheel", "p_q/__init__.py", None, "lacks"),
    ("wheel", "p_q/more.py", "x", "adds"),
    ("wheel", "more.pth", "import os", "adds"),
    ("wheel", SIDE + "entry_points.txt", "x", "holds"),
    ("wheel", SIDE + "licenses/LICENSE", "x", "LICENSE"),
    ("wheel", SIDE + "METADATA", META + "x", "METADATA and PKG-INFO")])
def test_c02_one_edit_is_named(repo, tmp_path, part, name, text, word):
    parts = {"sdist": _sdist(), "wheel": _wheel()}
    if text is None:
        del parts[part][name]
    else:
        parts[part][name] = text
    rc, out = _run(repo, _write(tmp_path, parts["sdist"], parts["wheel"]))
    assert rc == 2 and "DIFFERS" in out and word in out, out


@pytest.mark.parametrize("old,new", [
    ("Version: 1.0", "Version: 1.1"), ("Name: p-q", "Name: p-r"),
    ("# p", "# other"), ("Metadata-Version: 2.4\n", "")])
def test_c03_the_metadata_is_the_commits(repo, tmp_path, old, new):
    s, w = _sdist(), _wheel()
    s["p_q-1.0/PKG-INFO"] = w[SIDE + "METADATA"] = META.replace(old, new)
    assert _run(repo, _write(tmp_path, s, w))[0] == 2


def test_c04_a_member_twice_or_a_link_is_refused(repo, tmp_path):
    name = "p_q-1.0/README.md"
    d = _write(tmp_path, _sdist(), _wheel(), [("sdist", name, "# p\n")])
    rc, out = _run(repo, d)
    assert rc == 2 and "twice" in out


def test_c05_a_link_is_refused(repo, tmp_path):
    s = _sdist()
    s["p_q-1.0/README.md"] = None
    rc, out = _run(repo, _write(tmp_path, s, _wheel()))
    assert rc == 2 and "README.md" in out


def test_c06_what_is_compared_is_the_commit_not_the_work_tree(repo,
                                                              tmp_path):
    (repo / "README.md").write_text("# edited\n")
    d = _write(tmp_path, _sdist(), _wheel())
    assert _run(repo, d)[0] == 0
    _git(repo, "commit", "-qam", "y")
    assert _run(repo, d)[0] == 2
    assert _run(repo, d, "HEAD~1")[0] == 0


def test_c08_a_tag_is_named_by_its_commit(repo, tmp_path):
    _git(repo, "tag", "-a", "v1.0", "-m", "x")
    d = _write(tmp_path, _sdist(), _wheel())

    def rev(name):
        return subprocess.run(["git", "rev-parse", name], cwd=repo,
                              capture_output=True, text=True).stdout.strip()
    assert rev("v1.0") != rev("HEAD")
    rc, out = _run(repo, d, "v1.0")
    assert rc == 0 and "SAME as %s:" % rev("HEAD") in out, out


@pytest.mark.parametrize("name", ["nowhere", "--all", "HEAD^{tree}", ""])
def test_c09_what_is_no_commit_is_refused(repo, tmp_path, name):
    rc, out = _run(repo, _write(tmp_path, _sdist(), _wheel()), name)
    assert rc == 2 and "is no commit here" in out, out


def test_c07_usage_and_a_third_file(repo, tmp_path):
    assert _run(repo)[0] == 64
    d = _write(tmp_path, _sdist(), _wheel())
    (d / "x").write_text("x")
    assert _run(repo, d)[0] == 2
