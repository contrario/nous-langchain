"""S509 gate WR: serialize.write stages both files beside their targets
and replaces the targets only when both are staged; it refuses, 37, two
paths that name one file (AUDIT F15)."""
import os

import pytest

from conftest import decl_a, make_agent
from nous_langchain import emit as E
from nous_langchain import serialize as S

OLD_JSON = b'{"old": "json"}\n'
OLD_NOUS = b"# old nous\n"


def graph():
    return make_agent(("search_docs",))


def no_temps(d):
    return [p.name for p in d.iterdir() if p.name.startswith(".")] == []


def test_w01_equal_paths_refuse_37(tmp_path):
    p = tmp_path / "d.out"
    with pytest.raises(S.SerializeRefused) as e:
        S.write(graph(), p, p, **decl_a())
    assert e.value.code == 37
    assert list(tmp_path.iterdir()) == []


def test_w02_one_file_spelt_two_ways_refuses_37(tmp_path):
    (tmp_path / "sub").mkdir()
    with pytest.raises(S.SerializeRefused) as e:
        S.write(graph(), tmp_path / "d.out",
                tmp_path / "sub" / ".." / "d.out", **decl_a())
    assert e.value.code == 37
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sub"]


def test_w03_a_symlink_to_the_json_refuses_37(tmp_path):
    j = tmp_path / "d.json"
    j.write_bytes(OLD_JSON)
    n = tmp_path / "d.nous"
    os.symlink(j, n)
    with pytest.raises(S.SerializeRefused) as e:
        S.write(graph(), j, n, **decl_a())
    assert e.value.code == 37
    assert j.read_bytes() == OLD_JSON and n.is_symlink()


def test_w04_nous_dir_missing_keeps_the_old_json(tmp_path):
    j = tmp_path / "d.json"
    j.write_bytes(OLD_JSON)
    with pytest.raises(OSError):
        S.write(graph(), j, tmp_path / "no" / "d.nous", **decl_a())
    assert j.read_bytes() == OLD_JSON
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.json"]


def test_w05_nous_a_directory_keeps_the_old_json(tmp_path):
    j = tmp_path / "d.json"
    j.write_bytes(OLD_JSON)
    (tmp_path / "d.nous").mkdir()
    with pytest.raises(OSError):
        S.write(graph(), j, tmp_path / "d.nous", **decl_a())
    assert j.read_bytes() == OLD_JSON
    assert list((tmp_path / "d.nous").iterdir()) == []
    assert no_temps(tmp_path)


def test_w06_a_clean_write_writes_both(tmp_path):
    j, n = tmp_path / "d.json", tmp_path / "d.nous"
    S.write(graph(), j, n, **decl_a())
    raw = S.serialize(graph(), **decl_a())
    assert j.read_bytes() == raw + b"\n"
    assert n.read_text() == E.emit_bytes(raw)
    assert oct(j.stat().st_mode & 0o777) == oct(n.stat().st_mode & 0o777) \
        == "0o644"
    assert no_temps(tmp_path)


def test_w07_json_dir_missing_keeps_the_old_nous(tmp_path):
    n = tmp_path / "d.nous"
    n.write_bytes(OLD_NOUS)
    with pytest.raises(OSError):
        S.write(graph(), tmp_path / "no" / "d.json", n, **decl_a())
    assert n.read_bytes() == OLD_NOUS
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d.nous"]


def test_w08_a_hard_link_to_the_json_refuses_37(tmp_path):
    j = tmp_path / "d.json"
    j.write_bytes(OLD_JSON)
    n = tmp_path / "d.nous"
    os.link(j, n)
    with pytest.raises(S.SerializeRefused) as e:
        S.write(graph(), j, n, **decl_a())
    assert e.value.code == 37
    assert j.read_bytes() == OLD_JSON


def test_w09_a_linked_directory_same_name_refuses_37(tmp_path):
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / "alias")
    with pytest.raises(S.SerializeRefused) as e:
        S.write(graph(), tmp_path / "real" / "d.out",
                tmp_path / "alias" / "d.out", **decl_a())
    assert e.value.code == 37
    assert list((tmp_path / "real").iterdir()) == []


def test_w10_json_a_directory_keeps_the_old_nous(tmp_path):
    n = tmp_path / "d.nous"
    n.write_bytes(OLD_NOUS)
    (tmp_path / "d.json").mkdir()
    with pytest.raises(OSError):
        S.write(graph(), tmp_path / "d.json", n, **decl_a())
    assert n.read_bytes() == OLD_NOUS
    assert list((tmp_path / "d.json").iterdir()) == []
    assert no_temps(tmp_path)
