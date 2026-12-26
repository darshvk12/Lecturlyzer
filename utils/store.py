"""Storage. Lectures survive restarts, and so does half-finished work.

SQLite by default. With DATABASE_URL set, a Postgres database holds everything instead, recordings included,
for servers whose own disk is wiped when they sleep. The disk is then only a cache.
"""
import json
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS lectures (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, filename TEXT NOT NULL,
  created REAL NOT NULL, status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0,
  error TEXT, duration REAL, peaks TEXT, notes TEXT, cards TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE, name TEXT NOT NULL,
  password TEXT NOT NULL, recovery TEXT NOT NULL, created REAL NOT NULL, prefs TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS courses (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL, name TEXT NOT NULL,
  exam_date TEXT, plan_start TEXT, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bookmarks (
  id TEXT PRIMARY KEY, lecture_id TEXT NOT NULL, at REAL NOT NULL, text TEXT NOT NULL, created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
  user_id TEXT NOT NULL, lecture_id TEXT NOT NULL, card_id TEXT NOT NULL, at REAL NOT NULL, knew INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_by_user ON reviews (user_id, at);
CREATE TABLE IF NOT EXISTS chunks (
  lecture_id TEXT NOT NULL, idx INTEGER NOT NULL, words TEXT NOT NULL,
  PRIMARY KEY (lecture_id, idx)
);
"""
# Columns added after the first release, so older databases upgrade in place.
LATER = {"user_id": "TEXT", "course_id": "TEXT", "stale": "INTEGER NOT NULL DEFAULT 0", "position": "REAL NOT NULL DEFAULT 0",
         "opened": "REAL"}
JSON_FIELDS = ("peaks", "notes", "cards")
POSTGRES = """
CREATE TABLE IF NOT EXISTS files (
  lecture_id TEXT NOT NULL, kind TEXT NOT NULL, data BYTEA NOT NULL, PRIMARY KEY (lecture_id, kind)
);
CREATE UNIQUE INDEX IF NOT EXISTS users_by_email ON users (lower(email));
"""
FIELDS = {"title", "filename", "status", "progress", "error", "duration", *LATER, *JSON_FIELDS}


class PostgresConnection:
    """Lets the rest of this file be written once, in SQLite's dialect."""

    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, params=()):
        if sql == "BEGIN IMMEDIATE":  # one writer at a time, until this transaction ends
            sql = "SELECT pg_advisory_xact_lock(7301)"
        return self.connection.execute(sql.replace("?", "%s"), params)


class Store:
    def __init__(self, data_dir, database_url=None):
        self.pool = None
        self.audio_dir = os.path.join(data_dir, "audio")
        self.cache_dir = os.path.join(data_dir, "cache")
        os.makedirs(self.audio_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.path = os.path.join(data_dir, "lecturyzer.db")
        if database_url:
            self._open_postgres(database_url)
            return
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            have = {r["name"] for r in db.execute("PRAGMA table_info(lectures)")}
            for name, kind in LATER.items():
                if name not in have:
                    db.execute(f"ALTER TABLE lectures ADD COLUMN {name} {kind}")
            db.execute("CREATE INDEX IF NOT EXISTS lectures_by_user ON lectures (user_id, created)")

    def _open_postgres(self, url):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        # Free databases sleep and drop idle connections, so each one is checked before use.
        self.pool = ConnectionPool(url, min_size=0, max_size=6, max_idle=120, timeout=40, open=True,
                                   check=ConnectionPool.check_connection,
                                   kwargs={"row_factory": dict_row, "prepare_threshold": None})
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            schema = SCHEMA.replace(" REAL", " DOUBLE PRECISION").replace(" COLLATE NOCASE", "") + POSTGRES
            for statement in filter(str.strip, schema.split(";")):
                db.execute(statement)
            for name, kind in LATER.items():
                db.execute(f"ALTER TABLE lectures ADD COLUMN IF NOT EXISTS {name} {kind.replace('REAL', 'DOUBLE PRECISION')}")
            db.execute("CREATE INDEX IF NOT EXISTS lectures_by_user ON lectures (user_id, created)")

    @contextmanager
    def _db(self):
        if self.pool:
            with self.pool.connection() as connection:
                yield PostgresConnection(connection)
            return
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _load(row):
        item = dict(row)
        for field in JSON_FIELDS:
            if item.get(field):
                item[field] = json.loads(item[field])
        return item

    def new_id(self):
        return uuid.uuid4().hex

    def audio_path(self, lecture):
        return os.path.join(self.audio_dir, lecture["filename"])

    def cache_path(self, lecture_id, kind):
        return os.path.join(self.cache_dir, f"{lecture_id}.{kind}")

    def keep(self, lecture_id, kind, path):
        """Save a file with the database when the disk can't be relied on. kind: audio, spec or npy."""
        if self.pool and os.path.exists(path):
            with open(path, "rb") as f:
                data = f.read()
            with self._db() as db:
                db.execute("INSERT INTO files VALUES (?,?,?) ON CONFLICT (lecture_id, kind) DO UPDATE SET data=excluded.data",
                           (lecture_id, kind, data))

    def bring_back(self, lecture_id, kind, path):
        """Whether the file is on disk, fetching it from the database first if it was lost."""
        if self.pool and not os.path.exists(path):
            with self._db() as db:
                row = db.execute("SELECT data FROM files WHERE lecture_id=? AND kind=?", (lecture_id, kind)).fetchone()
            if row:
                part = f"{path}.{uuid.uuid4().hex}"
                with open(part, "wb") as f:
                    f.write(row["data"])
                os.replace(part, path)
        return os.path.exists(path)

    def forget_file(self, lecture_id, kind):
        if self.pool:
            with self._db() as db:
                db.execute("DELETE FROM files WHERE lecture_id=? AND kind=?", (lecture_id, kind))

    def count_lectures(self, user_id=None):
        with self._db() as db:
            where, params = ("WHERE user_id=?", (user_id,)) if user_id else ("", ())
            return db.execute(f"SELECT COUNT(*) AS n FROM lectures {where}", params).fetchone()["n"]

    def count_users(self, since):
        with self._db() as db:
            return db.execute("SELECT COUNT(*) AS n FROM users WHERE created>=?", (since,)).fetchone()["n"]

    def create(self, lecture_id, title, filename, user_id=None, course_id=None):
        with self._db() as db:
            db.execute(
                "INSERT INTO lectures (id, title, filename, created, status, user_id, course_id) VALUES (?,?,?,?,'queued',?,?)",
                (lecture_id, title, filename, time.time(), user_id, course_id),
            )

    def get(self, lecture_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM lectures WHERE id=?", (lecture_id,)).fetchone()
        return self._load(row) if row else None

    def list(self, user_id):
        with self._db() as db:
            rows = db.execute("SELECT * FROM lectures WHERE user_id=? ORDER BY created DESC", (user_id,)).fetchall()
        return [self._load(r) for r in rows]

    def update(self, lecture_id, **values):
        """Returns False when the lecture no longer exists."""
        assert values and set(values) <= FIELDS
        params = [json.dumps(v) if k in JSON_FIELDS else v for k, v in values.items()]
        with self._db() as db:
            sql = f"UPDATE lectures SET {', '.join(k + '=?' for k in values)} WHERE id=?"
            return db.execute(sql, (*params, lecture_id)).rowcount > 0

    def set_card(self, lecture_id, card_id, state):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT cards FROM lectures WHERE id=?", (lecture_id,)).fetchone()
            cards = json.loads(row["cards"])
            cards[card_id] = state
            db.execute("UPDATE lectures SET cards=? WHERE id=?", (json.dumps(cards), lecture_id))

    def delete(self, lecture_id):
        with self._db() as db:
            if self.pool:
                db.execute("DELETE FROM files WHERE lecture_id=?", (lecture_id,))
            db.execute("DELETE FROM chunks WHERE lecture_id=?", (lecture_id,))
            db.execute("DELETE FROM bookmarks WHERE lecture_id=?", (lecture_id,))
            db.execute("DELETE FROM reviews WHERE lecture_id=?", (lecture_id,))
            db.execute("DELETE FROM lectures WHERE id=?", (lecture_id,))
        for kind in ("spec", "npy"):
            try:
                os.remove(self.cache_path(lecture_id, kind))
            except OSError:
                pass

    def next_queued(self):
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM lectures WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
        return self._load(row) if row else None

    def requeue_interrupted(self):
        with self._db() as db:
            db.execute("UPDATE lectures SET status='queued' "
                       "WHERE status IN ('preparing','transcribing','analyzing')")

    def add_chunk(self, lecture_id, idx, words):
        with self._db() as db:
            db.execute("INSERT INTO chunks VALUES (?,?,?) ON CONFLICT (lecture_id, idx) DO UPDATE SET words=excluded.words", (lecture_id, idx, json.dumps(words)))

    def chunks(self, lecture_id, after=-1):
        with self._db() as db:
            rows = db.execute("SELECT idx, words FROM chunks WHERE lecture_id=? AND idx>? ORDER BY idx",
                              (lecture_id, after)).fetchall()
        return [(r["idx"], json.loads(r["words"])) for r in rows]

    # --- people ---------------------------------------------------------

    def add_user(self, email, name, password, recovery):
        """Create an account. The first one takes over lectures made before accounts existed."""
        user_id = self.new_id()
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            first = not db.execute("SELECT 1 FROM users LIMIT 1").fetchone()
            db.execute("INSERT INTO users (id, email, name, password, recovery, created) VALUES (?,?,?,?,?,?)",
                       (user_id, email, name, password, recovery, time.time()))
            if first:
                db.execute("UPDATE lectures SET user_id=? WHERE user_id IS NULL", (user_id,))
        return user_id

    def _user(self, where, value):
        with self._db() as db:
            row = db.execute(f"SELECT * FROM users WHERE {where}=?", (value,)).fetchone()
        return dict(row) | {"prefs": json.loads(row["prefs"])} if row else None

    def user(self, user_id):
        return self._user("id", user_id)

    def user_by_email(self, email):
        return self._user("lower(email)", email.lower())

    def update_user(self, user_id, **values):
        assert values and set(values) <= {"email", "name", "password", "recovery", "prefs"}
        params = [json.dumps(v) if k == "prefs" else v for k, v in values.items()]
        with self._db() as db:
            db.execute(f"UPDATE users SET {', '.join(k + '=?' for k in values)} WHERE id=?", (*params, user_id))

    def delete_user(self, user_id):
        with self._db() as db:
            for table in ("courses", "reviews"):
                db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM users WHERE id=?", (user_id,))

    # --- courses --------------------------------------------------------

    def courses(self, user_id):
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM courses WHERE user_id=? ORDER BY lower(name)", (user_id,))]

    def add_course(self, user_id, name):
        course_id = self.new_id()
        with self._db() as db:
            db.execute("INSERT INTO courses (id, user_id, name, created) VALUES (?,?,?,?)", (course_id, user_id, name, time.time()))
        return course_id

    def update_course(self, course_id, **values):
        assert values and set(values) <= {"name", "exam_date", "plan_start"}
        with self._db() as db:
            db.execute(f"UPDATE courses SET {', '.join(k + '=?' for k in values)} WHERE id=?", (*values.values(), course_id))

    def delete_course(self, course_id):
        with self._db() as db:
            db.execute("UPDATE lectures SET course_id=NULL WHERE course_id=?", (course_id,))
            db.execute("DELETE FROM courses WHERE id=?", (course_id,))

    # --- bookmarks and review history -----------------------------------

    def bookmarks(self, lecture_id):
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT id, at, text FROM bookmarks WHERE lecture_id=? ORDER BY at", (lecture_id,))]

    def add_bookmark(self, lecture_id, at, text):
        bookmark_id = self.new_id()
        with self._db() as db:
            db.execute("INSERT INTO bookmarks VALUES (?,?,?,?,?)", (bookmark_id, lecture_id, at, text, time.time()))
        return bookmark_id

    def delete_bookmark(self, lecture_id, bookmark_id):
        with self._db() as db:
            return db.execute("DELETE FROM bookmarks WHERE lecture_id=? AND id=?", (lecture_id, bookmark_id)).rowcount > 0

    def log_review(self, user_id, lecture_id, card_id, knew):
        with self._db() as db:
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?)", (user_id, lecture_id, card_id, time.time(), int(knew)))

    def reviews(self, user_id, since=0):
        with self._db() as db:
            return [dict(r) for r in db.execute(
                "SELECT lecture_id, card_id, at, knew FROM reviews WHERE user_id=? AND at>=? ORDER BY at", (user_id, since))]
