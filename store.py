"""Users, saved reports, settings and the activity history, kept in one SQLite file.

Every rule about who may see what lives here, not in the pages. A page that forgets to hide a
button still cannot open someone else's report, because the store refuses.
"""
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

MIN_PASSWORD = 10
MAX_TRIES, LOCK_SECONDS = 5, 300
DEFAULTS = {"advisor_margin": 0.009, "warning_level": 1.6, "guests": True}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
  role TEXT NOT NULL CHECK(role IN ('admin','user')), password TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
  version INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS tries(name TEXT PRIMARY KEY COLLATE NOCASE, failed INTEGER NOT NULL, locked_until REAL NOT NULL);
CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY, owner INTEGER NOT NULL REFERENCES users(id), title TEXT NOT NULL,
  created TEXT NOT NULL, summary TEXT NOT NULL, html TEXT NOT NULL, pdf BLOB NOT NULL, file_name TEXT, file BLOB);
CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY, at TEXT NOT NULL, who TEXT NOT NULL, action TEXT NOT NULL,
  detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class Refused(Exception):
    """The person may not do this. The message is safe to show them."""


@dataclass(frozen=True)
class User:
    id: int
    name: str
    role: str
    active: bool
    version: int        # goes up when the password, role or access changes, which ends old sessions

    @property
    def is_admin(self):
        return self.role == "admin"


def _hash(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${digest.hex()}"


def _matches(password, stored):
    return hmac.compare_digest(_hash(password, bytes.fromhex(stored.split("$")[0])), stored)


NOBODY = _hash(secrets.token_hex(16))       # checked for unknown names, so they take as long as known ones


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("RPET_DB") or Path(__file__).parent / "data" / "app.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _open(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _log(db, who, action, detail=""):
        db.execute("INSERT INTO activity(at, who, action, detail) VALUES(?,?,?,?)", (_now(), who, action, str(detail)[:300]))

    @staticmethod
    def _user(row):
        return row and User(row["id"], row["name"], row["role"], bool(row["active"]), row["version"])

    def _check(self, db, actor, admin=False):
        """Look the person up again: their role or access may have changed since the page loaded."""
        row = db.execute("SELECT * FROM users WHERE id=?", (actor.id,)).fetchone() if actor else None
        user = self._user(row)
        if not user or not user.active or user.version != actor.version:
            raise Refused("Please sign in again.")
        if admin and not user.is_admin:
            raise Refused("Only an admin can do this.")
        return user

    # ---- accounts

    def needs_setup(self):
        with self._open() as db:
            return db.execute("SELECT 1 FROM users").fetchone() is None

    @staticmethod
    def _validate(name, password):
        if not name or len(name) > 40 or not all(c.isalnum() or c in "._-@" for c in name):
            raise Refused("Use 1 to 40 letters, numbers or . _ - @ in the name.")
        if len(password) < MIN_PASSWORD:
            raise Refused(f"The password needs at least {MIN_PASSWORD} characters.")
        if len(password) > 200:
            raise Refused("The password is too long.")

    def create_first_admin(self, name, password):
        self._validate(name, password)
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM users").fetchone():
                raise Refused("An admin already exists.")
            db.execute("INSERT INTO users(name, role, password) VALUES(?, 'admin', ?)", (name, _hash(password)))
            self._log(db, name, "Created the first admin account")

    def sign_in(self, name, password):
        with self._open() as db:
            tries = db.execute("SELECT * FROM tries WHERE name=?", (name[:40],)).fetchone()
            if tries and tries["locked_until"] > time.time():
                problem = f"Too many wrong passwords. Try again in {LOCK_SECONDS // 60} minutes."
                user = None
            else:
                row = db.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
                good = _matches(password[:200], row["password"] if row else NOBODY)
                user = self._user(row) if good and row and row["active"] else None
                problem = "The name or password is wrong."
                if user:
                    db.execute("DELETE FROM tries WHERE name=?", (name,))
                    self._log(db, user.name, "Signed in")
                else:
                    failed = (tries["failed"] if tries else 0) + 1
                    until = time.time() + LOCK_SECONDS if failed >= MAX_TRIES else 0
                    db.execute("INSERT OR REPLACE INTO tries VALUES(?,?,?)", (name[:40], 0 if until else failed, until))
                    self._log(db, name[:40] or "(blank)", "Failed sign-in")
        if not user:            # raised outside the block, so the failed try is saved
            raise Refused(problem)
        return user

    def still_valid(self, actor):
        with self._open() as db:
            try:
                return self._check(db, actor)
            except Refused:
                return None

    def users(self, actor):
        with self._open() as db:
            self._check(db, actor, admin=True)
            return [self._user(r) for r in db.execute("SELECT * FROM users ORDER BY name")]

    def add_user(self, actor, name, password, role):
        self._validate(name, password)
        if role not in ("admin", "user"):
            raise Refused("The role must be admin or user.")
        with self._open() as db:
            me = self._check(db, actor, admin=True)
            try:
                db.execute("INSERT INTO users(name, role, password) VALUES(?,?,?)", (name, role, _hash(password)))
            except sqlite3.IntegrityError:
                raise Refused("That name is already taken.") from None
            self._log(db, me.name, "Added a user", f"{name} ({role})")

    def change_user(self, actor, user_id, role=None, active=None, password=None):
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            me = self._check(db, actor, admin=True)
            target = self._user(db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone())
            if not target:
                raise Refused("That user does not exist.")
            role = role or target.role
            active = target.active if active is None else active
            if role not in ("admin", "user"):
                raise Refused("The role must be admin or user.")
            if target.is_admin and target.active and not (role == "admin" and active):
                if db.execute("SELECT COUNT(*) FROM users WHERE role='admin' AND active=1").fetchone()[0] == 1:
                    raise Refused("This is the only admin, so it must stay an active admin.")
            db.execute("UPDATE users SET role=?, active=?, version=version+1 WHERE id=?", (role, int(active), user_id))
            detail = f"{target.name}: {role}, {'active' if active else 'blocked'}"
            if password:
                self._validate(target.name, password)
                db.execute("UPDATE users SET password=? WHERE id=?", (_hash(password), user_id))
                detail += ", new password"
            self._log(db, me.name, "Changed a user", detail)

    def change_own_password(self, actor, old, new):
        with self._open() as db:
            me = self._check(db, actor)
            if not _matches(old[:200], db.execute("SELECT password FROM users WHERE id=?", (me.id,)).fetchone()[0]):
                raise Refused("The current password is wrong.")
            self._validate(me.name, new)
            db.execute("UPDATE users SET password=?, version=version+1 WHERE id=?", (_hash(new), me.id))
            self._log(db, me.name, "Changed their password")
            return self._user(db.execute("SELECT * FROM users WHERE id=?", (me.id,)).fetchone())

    # ---- reports

    def save_report(self, actor, title, summary, page, pdf, file_name=None, file=None):
        title = title.strip()[:120]
        if not title:
            raise Refused("Give the report a name.")
        with self._open() as db:
            me = self._check(db, actor)
            new = db.execute("INSERT INTO reports(owner, title, created, summary, html, pdf, file_name, file) "
                             "VALUES(?,?,?,?,?,?,?,?)",
                             (me.id, title, _now(), json.dumps(summary), page, pdf, file_name, file)).lastrowid
            self._log(db, me.name, "Saved a report", title)
            return new

    def reports(self, actor):
        """Newest first. An admin gets everyone's, a user only their own."""
        with self._open() as db:
            me = self._check(db, actor)
            rows = db.execute("SELECT r.id, r.title, r.created, r.summary, r.file_name, u.name AS owner FROM reports r "
                              "JOIN users u ON u.id = r.owner WHERE ? OR r.owner = ? ORDER BY r.id DESC",
                              (me.is_admin, me.id)).fetchall()
            return [dict(r) | {"summary": json.loads(r["summary"])} for r in rows]

    def _own_report(self, db, me, report_id):
        row = db.execute("SELECT * FROM reports WHERE id=?", (report_id,)).fetchone()
        # The same answer whether it is missing or someone else's, so ids cannot be probed.
        if not row or not (me.is_admin or row["owner"] == me.id):
            raise Refused("That report does not exist or is not yours.")
        return row

    def report(self, actor, report_id):
        with self._open() as db:
            me = self._check(db, actor)
            row = self._own_report(db, me, report_id)
            if row["owner"] != me.id:
                self._log(db, me.name, "Opened another user's report", row["title"])
            return dict(row) | {"summary": json.loads(row["summary"])}

    def delete_report(self, actor, report_id):
        with self._open() as db:
            me = self._check(db, actor)
            row = self._own_report(db, me, report_id)
            db.execute("DELETE FROM reports WHERE id=?", (report_id,))
            self._log(db, me.name, "Deleted a report", row["title"])

    # ---- history and settings

    def activity(self, actor, limit=500):
        """An admin sees everyone's history, a user only their own."""
        with self._open() as db:
            me = self._check(db, actor)
            return [dict(r) for r in db.execute(
                "SELECT at, who, action, detail FROM activity WHERE ? OR who = ? COLLATE NOCASE ORDER BY id DESC LIMIT ?",
                (me.is_admin, me.name, limit))]

    def settings(self):
        with self._open() as db:
            return DEFAULTS | {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM settings")}

    def save_settings(self, actor, **new):
        if not set(new) <= set(DEFAULTS):
            raise Refused("Unknown setting.")
        old = self.settings()
        with self._open() as db:
            me = self._check(db, actor, admin=True)
            for k, v in new.items():
                if v != old[k]:
                    db.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (k, json.dumps(v)))
                    self._log(db, me.name, "Changed a setting", f"{k}: {old[k]} to {v}")
