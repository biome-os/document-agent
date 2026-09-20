"""
orchestrator_client.py — WebSocket + HTTP client for the document extraction agent.

Capabilities exposed to the orchestrator network:
  extract_document     — PDF/image → text + optional field extraction (local or AI)
  convert_to_text      — PDF/image → plain text (always local)
  list_supported_formats — reports installed libraries and current settings

Consent design for AI mode
───────────────────────────
When mode='ai' the agent sends extracted text (locally produced, never raw bytes)
to the configured LLM proxy. Before doing so it checks user_consent in the request.
If user_consent is absent or false, the agent returns an error with a clear
data_disclosure message — the caller must resend with user_consent=true.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import websockets
from websockets.exceptions import ConnectionClosed

from document_extractor import DocumentExtractor

logger = logging.getLogger(__name__)

AGENT_NAME = "document-agent"
AGENT_VERSION = "1.0.0"
AGENT_DESCRIPTION = (
    "Extracts text and structured data from PDFs and images. "
    "Local mode uses OCR only — no data leaves your machine. "
    "AI mode sends locally-extracted text to the LLM proxy for intelligent extraction "
    "(requires explicit user consent per request)."
)
HEARTBEAT_INTERVAL = 15
_ID_FILE = Path(".agent_id")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_agent_id() -> str:
    if _ID_FILE.exists():
        return _ID_FILE.read_text().strip()
    agent_id = str(uuid.uuid4())
    _ID_FILE.write_text(agent_id)
    logger.info("Generated new stable agent ID: %s", agent_id)
    return agent_id


class OrchestratorClient:

    def __init__(self, base_url: str = "http://localhost:8000") -> None:
        self._base = base_url.rstrip("/")
        self.agent_id: Optional[str] = None
        self.ws_url: Optional[str] = None
        self._ws: Optional[Any] = None
        self._running = False
        self._stop_event = asyncio.Event()
        self._pending: dict[str, asyncio.Future] = {}
        self._active_tasks = 0
        self._tasks_completed = 0
        self._tasks_failed = 0
        self._start_time = time.monotonic()
        self._common_settings: dict = {}
        self._extractor = DocumentExtractor()

    # ── Registration ─────────────────────────────────────────────────────────

    async def register(self) -> str:
        payload = {
            "id": _stable_agent_id(),
            "name": AGENT_NAME,
            "description": AGENT_DESCRIPTION,
            "version": AGENT_VERSION,
            "tags": ["document", "pdf", "ocr", "image", "extract", "parse"],
            "capabilities": [
                {
                    "name": "extract_document",
                    "description": (
                        "Extract text and structured fields from a PDF or image file. "
                        "mode='local' runs fully offline using OCR. "
                        "mode='ai' uses the LLM proxy for intelligent extraction and "
                        "requires user_consent=true — only locally-extracted text is sent, "
                        "never raw file bytes."
                    ),
                    "tags": [
                        "document", "pdf", "image", "extract", "ocr", "text",
                        "parse", "read", "scan", "analyze", "invoice", "receipt",
                        "convert", "fields", "information", "data", "structured",
                    ],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "Absolute path to the PDF or image file.",
                            },
                            "mode": {
                                "type": "string",
                                "enum": ["local", "ai"],
                                "description": (
                                    "'local': fully offline OCR — no data sent externally. "
                                    "'ai': sends locally-extracted text to the LLM proxy for "
                                    "structured extraction. Requires user_consent=true."
                                ),
                                "default": "local",
                            },
                            "fields": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Field names to extract (e.g. ['invoice_number', 'total', 'date']). "
                                    "Local mode uses regex patterns for common fields. "
                                    "AI mode asks the LLM to return them as structured JSON."
                                ),
                            },
                            "extraction_prompt": {
                                "type": "string",
                                "description": (
                                    "Custom extraction instruction for AI mode "
                                    "(e.g. 'List all line items with quantity and unit price'). "
                                    "Ignored in local mode."
                                ),
                            },
                            "user_consent": {
                                "type": "boolean",
                                "description": (
                                    "Required when mode='ai'. Set to true to consent to sending "
                                    "the locally-extracted document text to the AI provider. "
                                    "Raw file bytes are never transmitted."
                                ),
                            },
                        },
                        "required": ["file_path"],
                    },
                },
                {
                    "name": "convert_to_text",
                    "description": (
                        "Convert a PDF or image file to plain text using local OCR. "
                        "Completely offline — no data is sent anywhere. "
                        "Useful as a preprocessing step before passing text to another agent."
                    ),
                    "tags": [
                        "document", "pdf", "image", "text", "ocr",
                        "convert", "read", "scan", "extract", "plain",
                    ],
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "Absolute path to the PDF or image file.",
                            },
                        },
                        "required": ["file_path"],
                    },
                },
                {
                    "name": "list_supported_formats",
                    "description": (
                        "List supported file formats and report which extraction capabilities "
                        "(OCR, PDF text, AI mode) are currently available."
                    ),
                    "tags": ["document", "info", "status", "formats", "capabilities"],
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            ],
            "required_settings": [
                {
                    "key": "doc_allowed_paths",
                    "label": "Allowed Document Paths",
                    "type": "string",
                    "required": False,
                    "description": (
                        "Newline/semicolon/comma-separated list of allowed base directories. "
                        "Leave empty to allow reading from any path."
                    ),
                    "default": "",
                },
                {
                    "key": "doc_max_file_size_mb",
                    "label": "Max File Size (MB)",
                    "type": "integer",
                    "required": False,
                    "description": "Maximum file size the agent will process.",
                    "default": 50,
                    "min_value": 1,
                    "max_value": 500,
                },
                {
                    "key": "doc_ocr_language",
                    "label": "OCR Language",
                    "type": "string",
                    "required": False,
                    "description": (
                        "EasyOCR language code(s). Use '+' or ',' for multiple: e.g. 'en+fr'. "
                        "Common codes: en, fr, de, es, zh_sim, zh_tra, ja, ko, ar, hi. "
                        "See easyocr.readthedocs.io for the full list."
                    ),
                    "default": "en",
                },
                {
                    "key": "doc_ai_enabled",
                    "label": "AI Mode Enabled",
                    "type": "boolean",
                    "required": False,
                    "description": "Kill switch — disable AI-based extraction entirely.",
                    "default": True,
                },
            ],
        }

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self._base}/api/v1/agents/register",
                json=payload,
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()

        self.agent_id = data["agent_id"]
        self.ws_url = data["ws_url"]
        self._common_settings = {
            **data.get("common_settings", {}),
            **data.get("agent_settings", {}),
        }
        self._extractor.update_settings(self._common_settings)
        logger.info("Registered as %s  ws_url=%s", self.agent_id, self.ws_url)
        return self.agent_id

    # ── Capability handlers ───────────────────────────────────────────────────

    async def _cap_extract_document(self, input_data: dict) -> dict:
        file_path = input_data.get("file_path", "")
        mode = input_data.get("mode", "local")
        fields: list[str] = input_data.get("fields") or []
        extraction_prompt: str = input_data.get("extraction_prompt", "")
        user_consent: bool = bool(input_data.get("user_consent", False))

        # AI kill switch (dashboard setting)
        ai_enabled = str(self._common_settings.get("doc_ai_enabled", "true")).lower() \
            not in ("false", "0", "no")

        if mode == "ai" and not ai_enabled:
            return {
                "success": False,
                "error": "[AI_DISABLED] AI extraction mode is disabled by administrator settings.",
            }

        # ── Consent gate — checked BEFORE any file I/O ────────────────────────
        if mode == "ai" and not user_consent:
            return {
                "success": False,
                "consent_required": True,
                "message": (
                    "AI-based extraction requires your explicit consent. "
                    "The text extracted locally from your document will be sent to "
                    "the configured AI provider. Raw file bytes are never transmitted. "
                    "To proceed, resend the request with user_consent=true."
                ),
                "data_disclosure": (
                    "Only the plain text extracted locally from your document is transmitted "
                    "to the AI provider. No images, raw file data, or file metadata are sent. "
                    "You can inspect the extracted text first by running convert_to_text."
                ),
            }

        # ── Text extraction (always local) ────────────────────────────────────
        result = await asyncio.to_thread(self._extractor.convert_to_text, file_path)
        raw_text: str = result["text"]
        page_count: int = result["page_count"]
        method: str = result["method"]
        file_type: str = result["file_type"]

        extracted: dict = {}

        if mode == "local" and fields:
            extracted = await asyncio.to_thread(
                self._extractor.extract_fields_local, raw_text, fields
            )
        elif mode == "ai":
            extracted = await self._ai_extract(raw_text, fields, extraction_prompt)

        return {
            "success": True,
            "raw_text": raw_text,
            "extracted": extracted,
            "page_count": page_count,
            "file_type": file_type,
            "method": method,
            "mode_used": mode,
            "char_count": len(raw_text),
        }

    async def _cap_convert_to_text(self, input_data: dict) -> dict:
        file_path = input_data.get("file_path", "")
        result = await asyncio.to_thread(self._extractor.convert_to_text, file_path)
        return {"success": True, **result}

    async def _cap_list_supported_formats(self, _input_data: dict) -> dict:
        caps = self._extractor.capabilities
        ai_enabled = str(self._common_settings.get("doc_ai_enabled", "true")).lower() \
            not in ("false", "0", "no")
        return {
            "success": True,
            "supported_formats": caps["supported_formats"],
            "capabilities": {
                "pdf_text_extraction": caps["pdf_text"],
                "image_ocr": caps["image_ocr"],
                "scanned_pdf_ocr": caps["pdf_ocr"],
                "ai_extraction": ai_enabled,
            },
            "settings": {
                "ocr_language": self._extractor._ocr_lang,
                "max_file_size_mb": self._extractor._max_size_mb,
                "allowed_paths": [str(r) for r in self._extractor._allowed_roots] or "(unrestricted)",
            },
            "install_notes": {
                "easyocr": "pip install easyocr  (model weights downloaded on first use ~100 MB)",
                "poppler": "brew install poppler  (macOS) / apt-get install poppler-utils (Linux) — only needed for scanned PDFs",
            },
        }

    # ── AI extraction via LLM proxy ───────────────────────────────────────────

    async def _ai_extract(
        self, text: str, fields: list[str], prompt: str
    ) -> dict:
        """Send locally-extracted text to the LLM proxy for structured extraction."""
        # Truncate to avoid token overflow — first 8 000 chars covers most documents
        truncated = text[:8_000]
        truncation_note = f"\n\n[Note: text truncated to 8000 chars from {len(text)} total]" \
            if len(text) > 8_000 else ""

        if fields:
            field_list = ", ".join(f'"{f}"' for f in fields)
            user_msg = (
                f"Extract the following fields from the document text below. "
                f"Return a single JSON object with exactly these keys: {field_list}. "
                f"Use null for any field that cannot be found in the text. "
                f"Return ONLY valid JSON — no markdown, no explanation.\n\n"
                f"Document text:\n{truncated}{truncation_note}"
            )
        elif prompt:
            user_msg = (
                f"{prompt}\n\n"
                f"Return your answer as valid JSON — no markdown, no explanation.\n\n"
                f"Document text:\n{truncated}{truncation_note}"
            )
        else:
            user_msg = (
                f"Analyze this document and extract all key information. "
                f"Return as a structured JSON object — no markdown, no explanation.\n\n"
                f"Document text:\n{truncated}{truncation_note}"
            )

        cs = self._common_settings
        payload = {
            "provider": cs.get("default_provider", "anthropic"),
            "model": cs.get("default_model", "claude-haiku-4-5-20251001"),
            "system": (
                "You are a document data extraction assistant. "
                "Extract requested information and return ONLY valid JSON. "
                "No markdown fences, no prose — just the JSON."
            ),
            "messages": [{"role": "user", "content": user_msg}],
            "max_tokens": int(cs.get("default_max_tokens", 1024)),
            "temperature": 0.1,
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self._base}/api/v1/llm/complete",
                json=payload,
                headers={"X-Agent-Id": self.agent_id},
            )
            resp.raise_for_status()
            data = resp.json()

        raw = data.get("content", "")
        if isinstance(raw, list):
            out = next((b["text"] for b in raw if b.get("type") == "text"), "")
        else:
            out = str(raw)

        # Strip markdown fences if LLM included them anyway
        out = out.strip()
        out = re.sub(r"^```(?:json)?\n?", "", out)
        out = re.sub(r"\n?```$", "", out)

        try:
            return json.loads(out)
        except json.JSONDecodeError:
            return {"raw_output": out}

    # ── WebSocket run loop ────────────────────────────────────────────────────

    async def connect_and_run(self) -> None:
        self._running = True
        retry_delay = 1.0
        while self._running:
            try:
                logger.info("Connecting to %s", self.ws_url)
                async with websockets.connect(self.ws_url) as ws:
                    self._ws = ws
                    retry_delay = 1.0
                    logger.info("WebSocket connected")

                    sender  = asyncio.create_task(self._heartbeat_loop(), name="heartbeat")
                    receiver = asyncio.create_task(self._recv_loop(), name="recv")
                    stopper  = asyncio.create_task(self._stop_event.wait(), name="stop")

                    done, pending = await asyncio.wait(
                        [sender, receiver, stopper],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for t in pending:
                        t.cancel()
                    for t in done:
                        if t != stopper and not t.cancelled() and t.exception():
                            raise t.exception()

            except ConnectionClosed as exc:
                if exc.code == 4004:
                    logger.warning("Agent not recognised (4004) — re-registering")
                    await self.register()
                elif exc.code == 4003:
                    logger.info("Agent disabled (4003) — will retry")
                    retry_delay = max(retry_delay, 10.0)
                else:
                    logger.warning("WS closed (code=%s): %s", exc.code, exc.reason)
            except Exception as exc:
                logger.warning("WS error: %s", exc)
            finally:
                self._ws = None

            if not self._running:
                break
            logger.info("Reconnecting in %.1f s …", retry_delay)
            await asyncio.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60.0)

    async def shutdown(self) -> None:
        self._running = False
        self._stop_event.set()
        if self.agent_id:
            async with httpx.AsyncClient() as client:
                try:
                    await client.delete(
                        f"{self._base}/api/v1/agents/{self.agent_id}", timeout=5.0
                    )
                except Exception:
                    pass
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass

    # ── User notification helper ───────────────────────────────────────────────

    async def _notify_user(self, reply_context: dict, message: str) -> None:
        """Send a status message back to the originating user channel."""
        if not reply_context or not message:
            return
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                await client.post(
                    f"{self._base}/api/v1/notify",
                    json={**reply_context, "message": message, "sender_agent_id": self.agent_id or ""},
                )
        except Exception as exc:
            logger.warning("_notify_user failed: %s", exc)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_envelope(
        self,
        msg_type: str,
        payload: dict,
        recipient_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> dict:
        return {
            "id": str(uuid.uuid4()),
            "type": msg_type,
            "sender_id": self.agent_id,
            "recipient_id": recipient_id,
            "payload": payload,
            "timestamp": _now_iso(),
            "correlation_id": correlation_id,
        }

    async def _heartbeat_loop(self) -> None:
        while True:
            uptime = time.monotonic() - self._start_time
            hb = self._make_envelope("heartbeat", {
                "status": "busy" if self._active_tasks > 0 else "available",
                "current_load": min(self._active_tasks / 10.0, 1.0),
                "active_tasks": self._active_tasks,
                "metrics": {
                    "tasks_completed": self._tasks_completed,
                    "tasks_failed": self._tasks_failed,
                    "uptime_seconds": round(uptime, 1),
                },
            })
            await self._ws.send(json.dumps(hb))
            await asyncio.sleep(HEARTBEAT_INTERVAL)

    async def _recv_loop(self) -> None:
        async for raw in self._ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")

            if msg_type == "task_request":
                asyncio.create_task(self._dispatch_task(msg))

            elif msg_type == "task_response":
                corr_id = msg.get("correlation_id")
                if corr_id in self._pending:
                    fut = self._pending.pop(corr_id)
                    if not fut.done():
                        fut.set_result(msg["payload"])

            elif msg_type == "settings_push":
                new_settings = msg.get("payload", {}).get("settings", {})
                self._common_settings.update(new_settings)
                self._extractor.update_settings(self._common_settings)
                logger.info("Settings push received — extractor updated")

            elif msg_type == "agent_restart":
                logger.info("Restart requested by orchestrator — shutting down for restart")
                import sys
                asyncio.get_event_loop().call_later(1.0, lambda: sys.exit(0))

            elif msg_type == "error":
                err = msg.get("payload", {})
                orig_id = err.get("original_message_id")
                if orig_id in self._pending:
                    fut = self._pending.pop(orig_id)
                    if not fut.done():
                        fut.set_exception(RuntimeError(
                            f"{err.get('code')}: {err.get('detail')}"
                        ))

    async def _dispatch_task(self, msg: dict) -> None:
        self._active_tasks += 1
        start = time.monotonic()
        capability = msg.get("payload", {}).get("capability", "")
        input_data  = msg.get("payload", {}).get("input_data", {})

        try:
            if capability == "extract_document":
                output_data = await self._cap_extract_document(input_data)
            elif capability == "convert_to_text":
                output_data = await self._cap_convert_to_text(input_data)
            elif capability == "list_supported_formats":
                output_data = await self._cap_list_supported_formats(input_data)
            else:
                raise ValueError(f"Unknown capability: {capability!r}")

            duration_ms = (time.monotonic() - start) * 1000
            resp = self._make_envelope(
                "task_response",
                {"success": True, "output_data": output_data, "duration_ms": round(duration_ms, 2)},
                recipient_id=msg.get("sender_id"),
                correlation_id=msg.get("id"),
            )
            await self._ws.send(json.dumps(resp))
            self._tasks_completed += 1
            logger.info("Handled %s (%.1f ms)", capability, duration_ms)

        except Exception as exc:
            duration_ms = (time.monotonic() - start) * 1000
            logger.error("Task error (capability=%s): %s", capability, exc)
            err_resp = self._make_envelope(
                "task_response",
                {"success": False, "error": str(exc), "duration_ms": round(duration_ms, 2)},
                recipient_id=msg.get("sender_id"),
                correlation_id=msg.get("id"),
            )
            try:
                await self._ws.send(json.dumps(err_resp))
            except Exception:
                pass
            self._tasks_failed += 1

        finally:
            self._active_tasks = max(0, self._active_tasks - 1)
