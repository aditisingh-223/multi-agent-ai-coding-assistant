import asyncio
import json
import os
import re
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from database.config import DATABASE_URL
from database.model import Chat
from graph import build_workflow

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8000"))

workflow = build_workflow()

# Use NullPool so each asyncio.run() call inside a request thread gets a clean connection
# and never hits "Event loop is closed" / "attached to a different loop" errors.
_engine = create_async_engine(DATABASE_URL, echo=False, poolclass=NullPool)
_SessionLocal = sessionmaker(_engine, class_=AsyncSession, expire_on_commit=False)


async def _db_save_chat(question: str, answer: str) -> str:
    async with _SessionLocal() as db:
        chat = Chat(question=question, answer=answer)
        db.add(chat)
        await db.commit()
        await db.refresh(chat)
        return str(chat.id)


async def _db_list_chats(limit: int = 50) -> list[dict]:
    async with _SessionLocal() as db:
        stmt = select(Chat).order_by(desc(Chat.created_at)).limit(limit)
        rows = (await db.execute(stmt)).scalars().all()
        return [
            {
                "id": str(row.id),
                "question": row.question,
                "answer": row.answer,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in rows
        ]


async def _db_delete_chat(chat_id: str) -> bool:
    try:
        uid = uuid.UUID(chat_id)
    except ValueError:
        return False
    async with _SessionLocal() as db:
        result = await db.execute(delete(Chat).where(Chat.id == uid))
        await db.commit()
        return (result.rowcount or 0) > 0


def _strip_code_fences(text: str) -> str:
    if not text:
        return ""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_+-]*\n?", "", stripped)
        stripped = re.sub(r"\n?```$", "", stripped)
    return stripped.strip()


def _looks_like_python_code(text: str) -> bool:
    if not text:
        return False
    clean = _strip_code_fences(text)
    return bool(re.search(r"^\s*(def |class |import |from \w+ import )", clean, re.MULTILINE))


def _format_response(result: dict, user_input: str, thread_id: str, elapsed_ms: int) -> dict:
    mode = result.get("mode") or "Chat"
    if mode == "Chat":
        answer = result.get("chat_response") or result.get("planning") or ""
    elif mode == "Problem":
        answer = result.get("Synthesizer") or result.get("code") or ""
    else:
        answer = result.get("Synthesizer") or result.get("planning") or "Unable to process your request."

    clean_code = _strip_code_fences(answer) if mode == "Problem" or _looks_like_python_code(answer) else ""
    is_code = bool(clean_code) and _looks_like_python_code(clean_code)

    subtasks = {
        "agent1": (result.get("agent1") or "").strip(),
        "agent2": (result.get("agent2") or "").strip(),
        "agent3": (result.get("agent3") or "").strip(),
        "agent4": (result.get("agent4") or "").strip(),
    }
    subsolutions = {
        "agent1": (result.get("agent1_response") or "").strip(),
        "agent2": (result.get("agent2_response") or "").strip(),
        "agent3": (result.get("agent3_response") or "").strip(),
        "agent4": (result.get("agent4_response") or "").strip(),
    }

    return {
        "thread_id": thread_id,
        "question": user_input,
        "question_summary": result.get("question") or "",
        "mode": mode,
        "answer": answer,
        "code": clean_code if is_code else "",
        "is_code": is_code,
        "status": result.get("status") or "ok",
        "output": result.get("output") or "",
        "error": result.get("error") or "",
        "param": result.get("param") if isinstance(result.get("param"), list) else [],
        "planning": result.get("planning") or "",
        "subtasks": subtasks,
        "subsolutions": subsolutions,
        "elapsed_ms": elapsed_ms,
    }


class AppHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        print(f"[web] {self.address_string()} - {format % args}")

    def _send_json(self, payload: dict | list, status_code: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            self._send_json({"error": "File not found"}, 404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            return

        if parsed.path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if parsed.path == "/api/history":
            try:
                items = asyncio.run(_db_list_chats(limit=50))
                self._send_json({"items": items})
            except Exception as exc:
                self._send_json({"items": [], "db_warning": str(exc)}, 200)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/history/"):
            chat_id = parsed.path.removeprefix("/api/history/").strip("/")
            try:
                deleted = asyncio.run(_db_delete_chat(chat_id))
                if not deleted:
                    self._send_json({"error": "Chat not found"}, 404)
                    return
                self._send_json({"deleted": True, "id": chat_id})
            except Exception as exc:
                self._send_json({"error": str(exc)}, 500)
            return

        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/chat":
            self._send_json({"error": "Not found"}, 404)
            return

        try:
            body = self._read_json()
        except Exception:
            self._send_json({"error": "Invalid JSON body"}, 400)
            return

        user_input = (body.get("message") or "").strip()
        if not user_input:
            self._send_json({"error": "Message cannot be empty"}, 400)
            return

        thread_id = (body.get("thread_id") or "").strip() or f"web-{uuid.uuid4().hex[:12]}"
        config = {"configurable": {"thread_id": thread_id}}
        state = {
            "messages": [{"role": "user", "content": user_input}],
            "status": "ok",
            "max_try": 3,
            "trying": 0,
        }

        started = time.perf_counter()
        try:
            result = workflow.invoke(state, config=config)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, 500)
            return
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        payload = _format_response(result, user_input, thread_id, elapsed_ms)

        if payload["answer"]:
            try:
                payload["id"] = asyncio.run(_db_save_chat(user_input, payload["answer"]))
            except Exception as exc:
                payload["db_warning"] = f"Could not save to PostgreSQL: {exc}"

        self._send_json(payload)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"\nMulti-Agent Coder UI is running at: http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web UI...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
