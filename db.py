"""SQLite persistence layer for conversations, messages, memories, tasks, and settings."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_SETTINGS: dict[str, str] = {
    "user_name": "Friend",
    "assistant_name": "Aria",
    "language_mode": "auto",
    "model_name": "gemini-3.5-flash-lite",
    "custom_instructions": "",
    "gemini_api_key": "",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def mask_api_key(key: str) -> str:
    """Return a masked representation of an API key without exposing secrets."""
    cleaned = key.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class Database:
    """Lightweight SQLite wrapper with explicit connection management."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create tables if they do not already exist."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    input_type TEXT NOT NULL DEFAULT 'text',
                    image_filename TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv_created
                ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_conversation_id TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    due_at TEXT,
                    priority TEXT NOT NULL DEFAULT 'medium',
                    status TEXT NOT NULL DEFAULT 'pending',
                    notified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                UPDATE settings
                SET value = 'gemini-3.5-flash-lite'
                WHERE key = 'model_name' AND value IN ('gemini-2.5-flash', 'gemini-2.5-pro')
                """
            )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _raw_settings(self) -> dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        merged = dict(DEFAULT_SETTINGS)
        for row in rows:
            merged[row["key"]] = row["value"]
        return merged

    def get_effective_api_key(self, env_api_key: str) -> str:
        """Return DB-stored API key if set, otherwise fallback to environment key."""
        raw = self._raw_settings()
        return raw.get("gemini_api_key", "").strip() or env_api_key.strip()

    def get_public_settings(self, env_api_key: str, default_model: str) -> dict[str, Any]:
        """Return settings safe to expose to the frontend (API key is masked)."""
        raw = self._raw_settings()
        db_key = raw.get("gemini_api_key", "").strip()
        effective_key = db_key or env_api_key.strip()
        return {
            "user_name": raw.get("user_name") or DEFAULT_SETTINGS["user_name"],
            "assistant_name": raw.get("assistant_name") or DEFAULT_SETTINGS["assistant_name"],
            "language_mode": raw.get("language_mode") or "auto",
            "model_name": raw.get("model_name") or default_model,
            "custom_instructions": raw.get("custom_instructions", ""),
            "has_api_key": bool(effective_key),
            "api_key_source": "custom" if db_key else ("env" if env_api_key.strip() else "none"),
            "masked_api_key": mask_api_key(effective_key),
        }

    def update_settings(self, updates: dict[str, Any]) -> None:
        """Persist non-null setting entries into SQLite."""
        pairs: list[tuple[str, str]] = []
        if updates.get("clear_api_key"):
            pairs.append(("gemini_api_key", ""))
        elif updates.get("gemini_api_key") is not None:
            key_val = str(updates["gemini_api_key"]).strip()
            if key_val:
                pairs.append(("gemini_api_key", key_val))

        for field in ("user_name", "assistant_name", "language_mode", "model_name", "custom_instructions"):
            val = updates.get(field)
            if val is not None:
                pairs.append((field, str(val).strip()))

        if not pairs:
            return

        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                pairs,
            )

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    def list_conversations(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def create_conversation(self, title: str = "New Chat") -> dict[str, Any]:
        conv_id = str(uuid.uuid4())
        now = utc_now_iso()
        clean_title = (title or "New Chat").strip()[:120] or "New Chat"
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (conv_id, clean_title, now, now),
            )
        return {"id": conv_id, "title": clean_title, "created_at": now, "updated_at": now}

    def update_conversation_title(self, conversation_id: str, title: str) -> Optional[dict[str, Any]]:
        now = utc_now_iso()
        clean_title = title.strip()[:120]
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, now, conversation_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_conversation(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cur.rowcount > 0

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, input_type, image_filename, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        input_type: str = "text",
        image_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        msg_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, input_type, image_filename, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, role, content, input_type, image_filename, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "input_type": input_type,
            "image_filename": image_filename,
            "created_at": now,
        }

    # ------------------------------------------------------------------
    # Long-Term Memories
    # ------------------------------------------------------------------
    def list_memories(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, content, source_conversation_id, created_at
                FROM memories
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def add_memory(
        self,
        content: str,
        category: str = "fact",
        source_conversation_id: Optional[str] = None,
    ) -> dict[str, Any]:
        clean = content.strip()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT id, category, content, source_conversation_id, created_at FROM memories WHERE LOWER(content) = LOWER(?)",
                (clean,),
            ).fetchone()
            if existing:
                return dict(existing)

            mem_id = str(uuid.uuid4())
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO memories (id, category, content, source_conversation_id, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (mem_id, category, clean, source_conversation_id, now),
            )
        return {
            "id": mem_id,
            "category": category,
            "content": clean,
            "source_conversation_id": source_conversation_id,
            "created_at": now,
        }

    def delete_memory(self, memory_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0

    def forget_memory_by_query(self, query: str) -> int:
        """Delete memories whose content matches the query substring (case-insensitive)."""
        clean = query.strip()
        if not clean:
            return 0
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM memories WHERE LOWER(content) LIKE ?",
                (f"%{clean.lower()}%",),
            )
        return cur.rowcount

    # ------------------------------------------------------------------
    # Tasks & Reminders
    # ------------------------------------------------------------------
    def list_tasks(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if status in ("pending", "completed"):
                rows = conn.execute(
                    """
                    SELECT id, title, due_at, priority, status, notified, created_at, completed_at
                    FROM tasks
                    WHERE status = ?
                    ORDER BY CASE WHEN due_at IS NULL THEN 1 ELSE 0 END, due_at ASC, created_at DESC
                    """,
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, title, due_at, priority, status, notified, created_at, completed_at
                    FROM tasks
                    ORDER BY CASE WHEN status = 'pending' THEN 0 ELSE 1 END,
                             CASE WHEN due_at IS NULL THEN 1 ELSE 0 END,
                             due_at ASC,
                             created_at DESC
                    """
                ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["notified"] = bool(item["notified"])
            results.append(item)
        return results

    def create_task(
        self,
        title: str,
        due_at: Optional[str] = None,
        priority: str = "medium",
    ) -> dict[str, Any]:
        task_id = str(uuid.uuid4())
        now = utc_now_iso()
        clean_title = title.strip()[:250]
        clean_priority = priority if priority in ("low", "medium", "high") else "medium"
        clean_due = due_at.strip() if due_at else None
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (id, title, due_at, priority, status, notified, created_at, completed_at)
                VALUES (?, ?, ?, ?, 'pending', 0, ?, NULL)
                """,
                (task_id, clean_title, clean_due, clean_priority, now),
            )
        return {
            "id": task_id,
            "title": clean_title,
            "due_at": clean_due,
            "priority": clean_priority,
            "status": "pending",
            "notified": False,
            "created_at": now,
            "completed_at": None,
        }

    def update_task(self, task_id: str, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None

            title = updates.get("title")
            due_at = updates.get("due_at") if "due_at" in updates else row["due_at"]
            priority = updates.get("priority") or row["priority"]
            status = updates.get("status") or row["status"]
            notified = (
                int(bool(updates["notified"]))
                if updates.get("notified") is not None
                else row["notified"]
            )
            completed_at = row["completed_at"]
            if status == "completed" and row["status"] != "completed":
                completed_at = utc_now_iso()
            elif status == "pending":
                completed_at = None

            conn.execute(
                """
                UPDATE tasks
                SET title = ?, due_at = ?, priority = ?, status = ?, notified = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    (title.strip() if title else row["title"]),
                    due_at,
                    priority,
                    status,
                    notified,
                    completed_at,
                    task_id,
                ),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        result = dict(updated)
        result["notified"] = bool(result["notified"])
        return result

    def complete_task_by_query(self, query: str) -> Optional[dict[str, Any]]:
        clean = query.strip()
        if not clean:
            return None
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM tasks
                WHERE status = 'pending' AND (id = ? OR LOWER(title) LIKE ?)
                ORDER BY created_at DESC LIMIT 1
                """,
                (clean, f"%{clean.lower()}%"),
            ).fetchone()
        if not row:
            return None
        return self.update_task(row["id"], {"status": "completed"})

    def delete_task(self, task_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cur.rowcount > 0
