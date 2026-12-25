import sqlite3

import pytest

import store as store_module
from rpet_iv import public_data, report
from store import Refused, Store

GOOD = "correct horse"


@pytest.fixture
def world(tmp_path):
    s = Store(tmp_path / "t.db")
    s.create_first_admin("boss", GOOD)
    boss = s.sign_in("boss", GOOD)
    for name in ("asha", "ravi"):
        s.add_user(boss, name, GOOD, "user")
    return s, boss, s.sign_in("asha", GOOD), s.sign_in("ravi", GOOD)


def save(s, who, title="R"):
    return s.save_report(who, title, {"a": 1}, "<p>", b"%PDF", "f.csv", b"secret")


def test_a_user_cannot_see_open_or_delete_another_users_report(world):
    s, boss, asha, ravi = world
    rid = save(s, asha)
    assert s.reports(ravi) == []
    for action in (s.report, s.delete_report):
        with pytest.raises(Refused) as other:
            action(ravi, rid)
        with pytest.raises(Refused) as missing:
            action(ravi, 999)
        assert str(other.value) == str(missing.value)       # ids cannot be probed
    assert s.report(asha, rid)["file"] == b"secret"
    assert [r["owner"] for r in s.reports(boss)] == ["asha"]


def test_admin_opening_a_users_report_is_recorded(world):
    s, boss, asha, ravi = world
    s.report(boss, save(s, asha, "Line 4"))
    assert any(a["who"] == "boss" and "another user's" in a["action"] for a in s.activity(boss))
    assert {a["who"] for a in s.activity(ravi)} == {"ravi"}


def test_only_an_admin_can_manage(world):
    s, boss, asha, _ = world
    for call in (lambda: s.users(asha), lambda: s.add_user(asha, "x", GOOD, "admin"),
                 lambda: s.change_user(asha, asha.id, role="admin"), lambda: s.save_settings(asha, guests=False)):
        with pytest.raises(Refused):
            call()
    with pytest.raises(Refused):
        s.reports(None)
    s.save_settings(boss, guests=False)
    assert s.settings()["guests"] is False


def test_blocking_or_changing_a_user_ends_their_session(world):
    s, boss, asha, _ = world
    s.change_user(boss, asha.id, active=False)
    assert s.still_valid(asha) is None
    with pytest.raises(Refused):
        s.reports(asha)
    with pytest.raises(Refused):
        s.sign_in("asha", GOOD)


def test_the_last_admin_cannot_be_removed(world):
    s, boss, *_ = world
    for change in (dict(role="user"), dict(active=False)):
        with pytest.raises(Refused):
            s.change_user(boss, boss.id, **change)
    with pytest.raises(Refused):
        s.create_first_admin("second", GOOD)


def test_passwords_are_hashed_and_wrong_tries_lock(world, monkeypatch):
    s, *_ = world
    stored = [r[0] for r in sqlite3.connect(s.path).execute("SELECT password FROM users")]
    assert not any(GOOD in p for p in stored) and len(set(stored)) == 3
    for _ in range(store_module.MAX_TRIES):
        with pytest.raises(Refused):
            s.sign_in("asha", "wrong")
    with pytest.raises(Refused, match="Too many"):
        s.sign_in("asha", GOOD)
    later = store_module.time.time() + store_module.LOCK_SECONDS + 1
    monkeypatch.setattr(store_module.time, "time", lambda: later)
    assert s.sign_in("asha", GOOD).name == "asha"


def test_changing_own_password_needs_the_old_one(world):
    s, _, asha, _ = world
    with pytest.raises(Refused):
        s.change_own_password(asha, "wrong", "another password")
    fresh = s.change_own_password(asha, GOOD, "another password")
    assert s.still_valid(asha) is None and s.still_valid(fresh)


def test_pdf_and_web_page_say_the_same_and_compare_is_honest():
    from io import BytesIO

    from pypdf import PdfReader
    df = public_data.moulding()
    cols = [c for c in df if c != "part_weight"]
    r = report.analyse(df, "part_weight", cols, low=5.3, batches=True)
    blocks = report.build(r)
    text = " ".join("".join(p.extract_text() for p in PdfReader(BytesIO(report.to_pdf(blocks))).pages).split())
    assert report.headline(r) in text and report.headline(r) in report.to_html(blocks)
    a = report.summary(r)
    b = report.summary(report.analyse(df, "part_weight", cols, low=5.5, batches=True))
    assert "different limits" in report.compare(a, b)[0]
    assert "stayed at 13.8%" in report.compare(a, a)[0]
    assert "about as steady" in report.compare(a, a)[2]
    assert "cannot be compared" in report.compare(a, b | {"quality": "other"})[0]
