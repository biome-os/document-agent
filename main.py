"""
main.py — Entry point for the Document Extraction Agent.

The agent registers two extraction modes:
  local  — fully offline OCR (pdfminer + pytesseract)
  ai     — locally-extracted text sent to LLM proxy (requires user_consent=true per call)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal

from orchestrator_client import OrchestratorClient


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.getLevelName(os.environ.get("LOG_LEVEL", "INFO").upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


async def main(orchestrator_url: str) -> None:
    logger = logging.getLogger("document-agent")
    client = OrchestratorClient(base_url=orchestrator_url)

    logger.info("Registering with orchestrator at %s …", orchestrator_url)
    for attempt in range(1, 6):
        try:
            await client.register()
            break
        except Exception as exc:
            if attempt == 5:
                logger.error("Could not register after 5 attempts: %s", exc)
                return
            wait = 2 ** attempt
            logger.warning("Attempt %d failed (%s) — retrying in %d s", attempt, exc, wait)
            await asyncio.sleep(wait)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _on_signal(*_):
        logger.info("Shutdown signal received")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _on_signal)

    logger.info("Document Agent running. Press Ctrl+C to stop.")

    ws_task   = asyncio.create_task(client.connect_and_run(), name="ws")
    stop_task = asyncio.create_task(stop_event.wait(),        name="stop")

    done, pending = await asyncio.wait(
        [ws_task, stop_task], return_when=asyncio.FIRST_COMPLETED
    )
    for t in pending:
        t.cancel()
        try:
            await t
        except (asyncio.CancelledError, Exception):
            pass

    logger.info("Shutting down …")
    await client.shutdown()
    logger.info("Document Agent stopped cleanly.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Document Extraction Agent")
    parser.add_argument(
        "--orchestrator-url",
        default=os.getenv("ORCHESTRATOR_URL", "http://localhost:8000"),
    )
    args = parser.parse_args()
    _setup_logging()
    asyncio.run(main(args.orchestrator_url))
