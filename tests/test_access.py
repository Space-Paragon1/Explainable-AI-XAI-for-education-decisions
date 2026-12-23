"""
test_access.py — Keys, roles and limits.
"""

import json

import pytest

from xai_ed.access import OPEN_ACCESS, AccessError, KeyRing, RateLimiter


@pytest.fixture
def ring(tmp_path):
    return KeyRing(tmp_path / "keys.json")


def test_a_key_is_never_stored(ring):
    key = ring.add("ada", "advisor")
    assert key not in ring.path.read_text() and "ada" in ring.path.read_text()
    assert ring.path.stat().st_mode & 0o077 == 0  # nobody else can read the file
    assert (ring.caller(key).name, ring.caller(key).role) == ("ada", "advisor")
    for wrong in (None, "", key[:-1], key + "x", "xai_"):
        assert ring.caller(wrong) is None
    ring.revoke("ada")
    assert ring.caller(key) is None


def test_without_a_key_file_everything_is_open_but_a_missing_one_locks(tmp_path):
    assert KeyRing(None).caller(None) is OPEN_ACCESS
    lost = KeyRing(tmp_path / "lost.json")
    assert lost.required and lost.caller("anything") is None


def test_students_have_one_student_and_nobody_else_does(ring):
    with pytest.raises(AccessError, match="needs a student ID"):
        ring.add("sam", "student")
    with pytest.raises(AccessError, match="needs a student ID"):
        ring.add("ada", "advisor", student_id="S1")
    me = ring.caller(ring.add("sam", "student", "S1"))
    assert me.may_see("S1") and not me.may_see("S2")
    assert ring.names() == [{"name": "sam", "role": "student", "student_id": "S1"}]


def test_mistakes_are_named(ring, tmp_path):
    ring.add("ada", "advisor")
    with pytest.raises(AccessError, match="already"):
        ring.add("ada", "equity")
    with pytest.raises(AccessError, match="Unknown role"):
        ring.add("bob", "root")
    with pytest.raises(AccessError, match="no key"):
        ring.revoke("bob")
    with pytest.raises(AccessError, match="XAI_ED_API_KEYS_FILE"):
        KeyRing(None).add("ada", "advisor")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(AccessError, match="not a valid key file"):
        KeyRing(tmp_path / "bad.json").names()
    assert len(json.loads(ring.path.read_text())) == 1


def test_the_limit_is_per_caller_and_forgets_after_a_minute():
    limit = RateLimiter(3)
    assert [limit.wait("a", t) for t in (0, 1, 2)] == [0, 0, 0]
    assert limit.wait("a", 10) == 50
    assert limit.wait("b", 10) == 0
    assert limit.wait("a", 60.5) == 0
    assert RateLimiter(0).wait("a", 0) == 0
