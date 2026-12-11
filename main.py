"""FastAPI application entrypoint and route definitions."""

from __future__ import annotations

import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import AppConfig, get_config
from .db import Database
from .gemini_service import GeminiService
from .models import (
    ChatStreamRequest,
    ConversationCreate,
    ConversationUpdate,
    MemoryCreate,
    SettingsUpdate,
    TaskCreate,
    TaskUpdate,
)

ALLOWED_IMAGE_TYPES: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

# Ensure Android/Termux serves PWA assets with proper MIME types
mimetypes.add_type("application/manifest+json", ".webmanifest")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("image/png", ".png")


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    config: Optional[AppConfig] = None,
    gemini_service: Optional[GeminiService] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config or get_config()
    db = Database(cfg.db_path)
    gemini = gemini_service or GeminiService()

    app = FastAPI(title="Personal AI Assistant API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose state for test inspection if needed
    app.state.config = cfg
    app.state.db = db
    app.state.gemini = gemini

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        settings = db.get_public_settings(cfg.env_gemini_api_key, cfg.default_model)
        return {
            "status": "ok",
            "has_api_key": settings["has_api_key"],
            "model_name": settings["model_name"],
        }

    @app.get("/api/models")
    def list_models() -> dict[str, list[str]]:
        fallback = [
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-4-neon",
            "gemini-4-carbon",
        ]
        api_key = db.get_effective_api_key(cfg.env_gemini_api_key)
        if not api_key:
            return {"models": fallback}
        try:
            live_models = gemini.list_available_models(api_key)
            return {"models": live_models or fallback}
        except Exception:
            return {"models": fallback}

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        return db.get_public_settings(cfg.env_gemini_api_key, cfg.default_model)

    @app.put("/api/settings")
    def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
        db.update_settings(payload.model_dump(exclude_none=True))
        return db.get_public_settings(cfg.env_gemini_api_key, cfg.default_model)

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    @app.get("/api/conversations")
    def list_conversations() -> list[dict[str, Any]]:
        return db.list_conversations()

    @app.post("/api/conversations")
    def create_conversation(payload: ConversationCreate) -> dict[str, Any]:
        return db.create_conversation(title=payload.title or "New Chat")

    @app.patch("/api/conversations/{conversation_id}")
    def rename_conversation(conversation_id: str, payload: ConversationUpdate) -> dict[str, Any]:
        updated = db.update_conversation_title(conversation_id, payload.title)
        if not updated:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return updated

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str) -> dict[str, bool]:
        if not db.delete_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True}

    @app.get("/api/conversations/{conversation_id}/messages")
    def get_messages(conversation_id: str) -> list[dict[str, Any]]:
        if not db.get_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return db.list_messages(conversation_id)

    # ------------------------------------------------------------------
    # Image Uploads
    # ------------------------------------------------------------------
    @app.post("/api/uploads/image")
    async def upload_image(file: UploadFile = File(...)) -> dict[str, str]:
        content_type = (file.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload PNG, JPEG, or WEBP.",
            )

        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")
        if len(data) > cfg.max_upload_bytes:
            raise HTTPException(status_code=400, detail="Image exceeds 10 MB limit.")

        filename = f"{uuid.uuid4().hex}{ALLOWED_IMAGE_TYPES[content_type]}"
        dest = cfg.uploads_dir / filename
        dest.write_bytes(data)
        return {
            "filename": filename,
            "mime_type": content_type,
            "url": f"/api/uploads/{filename}",
        }

    @app.get("/api/uploads/{filename}")
    def get_uploaded_image(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if safe_name != filename:
            raise HTTPException(status_code=400, detail="Invalid filename.")
        file_path = (cfg.uploads_dir / safe_name).resolve()
        if not str(file_path).startswith(str(cfg.uploads_dir.resolve())) or not file_path.exists():
            raise HTTPException(status_code=404, detail="Image not found.")
        mime_type, _ = mimetypes.guess_type(str(file_path))
        return FileResponse(file_path, media_type=mime_type or "application/octet-stream")

    # ------------------------------------------------------------------
    # Chat Streaming (with Memory, Tasks Tool Calling & Vision)
    # ------------------------------------------------------------------
    @app.post("/api/chat/stream")
    def chat_stream(payload: ChatStreamRequest) -> StreamingResponse:
        user_text = payload.message.strip()
        if not user_text and not payload.image_filename:
            raise HTTPException(status_code=400, detail="Message or image attachment is required.")

        api_key = db.get_effective_api_key(cfg.env_gemini_api_key)
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key is not configured. Open Settings to add your API key.",
            )

        image_path: Optional[Path] = None
        image_mime: Optional[str] = None
        if payload.image_filename:
            safe_name = Path(payload.image_filename).name
            candidate = cfg.uploads_dir / safe_name
            if not candidate.exists():
                raise HTTPException(status_code=404, detail="Attached image not found.")
            image_path = candidate
            guessed_mime, _ = mimetypes.guess_type(str(candidate))
            image_mime = guessed_mime or "image/jpeg"

        conv = (
            db.get_conversation(payload.conversation_id)
            if payload.conversation_id
            else None
        )
        if not conv:
            auto_title = (user_text[:45] + "...") if len(user_text) > 45 else (user_text or "Image Analysis")
            conv = db.create_conversation(title=auto_title)
        elif conv["title"] == "New Chat" and user_text:
            auto_title = (user_text[:45] + "...") if len(user_text) > 45 else user_text
            conv = db.update_conversation_title(conv["id"], auto_title) or conv

        conv_id = conv["id"]
        history = db.list_messages(conv_id)
        user_msg = db.add_message(
            conversation_id=conv_id,
            role="user",
            content=user_text or "[Image attached]",
            input_type=payload.input_type,
            image_filename=payload.image_filename,
        )

        settings = db.get_public_settings(cfg.env_gemini_api_key, cfg.default_model)
        model_name = settings["model_name"]

        def event_generator() -> Iterator[str]:
            yield _sse_event("meta", {"conversation": conv, "user_message": user_msg})
            chunks: list[str] = []
            try:
                for event in gemini.stream_chat_with_tools(
                    api_key=api_key,
                    model_name=model_name,
                    db=db,
                    conversation_id=conv_id,
                    history=history,
                    user_message=user_text,
                    settings=settings,
                    input_type=payload.input_type,
                    image_path=image_path,
                    image_mime=image_mime,
                ):
                    if event["type"] == "token":
                        chunks.append(event["token"])
                        yield _sse_event("token", {"token": event["token"]})
                    elif event["type"] == "tool_action":
                        yield _sse_event(
                            "tool_action",
                            {"action": event["action"], "result": event["result"]},
                        )

                full_reply = "".join(chunks).strip()
                if not full_reply:
                    full_reply = "Done."
                assistant_msg = db.add_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=full_reply,
                    input_type="text",
                )
                yield _sse_event("done", {"assistant_message": assistant_msg})
            except Exception as exc:
                yield _sse_event("error", {"detail": str(exc)})

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Voice Transcription
    # ------------------------------------------------------------------
    @app.post("/api/voice/transcribe")
    async def transcribe_voice(file: UploadFile = File(...)) -> dict[str, str]:
        api_key = db.get_effective_api_key(cfg.env_gemini_api_key)
        if not api_key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key is not configured. Open Settings to add your API key.",
            )

        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Audio recording is empty.")
        if len(audio_bytes) > 15 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Audio file exceeds 15 MB limit.")

        mime_type = (file.content_type or "audio/webm").split(";")[0].strip()
        settings = db.get_public_settings(cfg.env_gemini_api_key, cfg.default_model)

        try:
            transcript = gemini.transcribe_audio(
                api_key=api_key,
                model_name=settings["model_name"],
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                language_mode=settings["language_mode"],
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Voice transcription failed: {exc}") from exc

        return {"transcript": transcript}

    # ------------------------------------------------------------------
    # Long-Term Memories
    # ------------------------------------------------------------------
    @app.get("/api/memories")
    def list_memories() -> list[dict[str, Any]]:
        return db.list_memories()

    @app.post("/api/memories")
    def create_memory(payload: MemoryCreate) -> dict[str, Any]:
        return db.add_memory(
            content=payload.content,
            category=payload.category,
            source_conversation_id=payload.source_conversation_id,
        )

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: str) -> dict[str, bool]:
        if not db.delete_memory(memory_id):
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Tasks & Reminders
    # ------------------------------------------------------------------
    @app.get("/api/tasks")
    def list_tasks(status: Optional[str] = None) -> list[dict[str, Any]]:
        return db.list_tasks(status=status)

    @app.post("/api/tasks")
    def create_task(payload: TaskCreate) -> dict[str, Any]:
        return db.create_task(
            title=payload.title,
            due_at=payload.due_at,
            priority=payload.priority,
        )

    @app.patch("/api/tasks/{task_id}")
    def update_task(task_id: str, payload: TaskUpdate) -> dict[str, Any]:
        updated = db.update_task(task_id, payload.model_dump(exclude_unset=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Task not found")
        return updated

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: str) -> dict[str, bool]:
        if not db.delete_task(task_id):
            raise HTTPException(status_code=404, detail="Task not found")
        return {"deleted": True}

    # Serve built frontend automatically when available (production single-server mode)
    dist_dir = cfg.base_dir.parent / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


app = create_app()
