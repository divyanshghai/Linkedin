from __future__ import annotations

import os
import random
import threading
import time
from datetime import date
from typing import Any

from anthropic import Anthropic

from database import DraftDatabase

try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover
    sync_playwright = None


class LinkedInAgent:
    def __init__(self, db: DraftDatabase) -> None:
        self.db = db
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.client = Anthropic(api_key=api_key) if api_key else None
        self._thread: threading.Thread | None = None
        self._running = False
        self._paused = True
        self._lock = threading.Lock()
        self._approval_event = threading.Event()
        self._approved_draft_id: int | None = None
        self.config: dict[str, Any] = {
            "freq": 1,
            "topic": "AI automation and growth",
            "audience": "builders and founders",
        }

        pending = self.db.list_drafts(status="pending")
        if pending:
            self._paused = True
            self.db.add_log("INFO", f"Loaded {len(pending)} pending drafts from previous session.")

    def start(self) -> None:
        with self._lock:
            self._running = True
            self._paused = False
            if self._thread and self._thread.is_alive():
                self.db.add_log("INFO", "Agent already running.")
                return
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            self.db.add_log("INFO", "Agent started.")

    def pause(self) -> None:
        with self._lock:
            self._paused = True
            self.db.add_log("INFO", "Agent paused.")

    def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.config.update(payload)
        self.db.set_state("config", self.config)
        self.db.add_log("INFO", f"Config updated: {self.config}")
        return self.config

    def submit_approval(self, draft_id: int) -> None:
        with self._lock:
            self._approved_draft_id = draft_id
            self._paused = False
            self._approval_event.set()
            self.db.add_log("INFO", f"Draft {draft_id} approved; resuming publishing.")

    def is_running(self) -> bool:
        return self._running

    def is_paused(self) -> bool:
        return self._paused

    def _run_loop(self) -> None:
        while self._running:
            if self._paused:
                time.sleep(0.5)
                continue

            if self._daily_count() >= int(self.config.get("freq", 1)):
                self.db.add_log("INFO", "Daily frequency reached. Agent paused for today.")
                self._paused = True
                continue

            draft_text = self._generate_post()
            draft_id = self.db.create_draft(draft_text, status="pending")
            self.db.add_log("INFO", f"Generated draft {draft_id} and queued for approval.")
            self._paused = True
            self._approval_event.clear()

            while self._running:
                self._approval_event.wait(timeout=1.0)
                if not self._running:
                    return
                approved = self._approved_draft_id
                if approved == draft_id:
                    break

            if not self._running:
                return

            ok = self._publish_with_retry(draft_id)
            if ok:
                self._increment_daily_count()
                delay = random.uniform(30, 90)
                self.db.add_log("INFO", f"Sleeping {delay:.1f}s due to rate limit policy.")
                time.sleep(delay)
            else:
                self._paused = True

    def _generate_post(self) -> str:
        prompt = (
            f"Write a concise LinkedIn post for {self.config.get('audience')} about "
            f"{self.config.get('topic')}. Keep it actionable and engaging."
        )
        if not self.client:
            return "Systems beat goals: build one tiny automation and run it daily for 30 days."
        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-0",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(
                block.text for block in response.content if getattr(block, "type", "") == "text"
            ).strip()
            return text or "Today I learned that consistency compounds faster than motivation."
        except Exception as exc:
            self.db.add_log("ERROR", f"Generation failed, using fallback: {exc}")
            return "Systems beat goals: build one tiny automation and run it daily for 30 days."

    def _publish_with_retry(self, draft_id: int) -> bool:
        draft = self.db.get_draft(draft_id)
        if not draft:
            self.db.add_log("ERROR", f"Draft {draft_id} missing before publish.")
            return False

        self.db.update_draft(draft_id, status="publishing", error=None)
        for attempt in range(1, 4):
            try:
                self._publish_to_linkedin(draft["text"])
                self.db.update_draft(draft_id, status="published", published=True, error=None)
                self.db.add_log("INFO", f"Draft {draft_id} published on attempt {attempt}.")
                self._approved_draft_id = None
                return True
            except Exception as exc:
                wait_seconds = 2 ** (attempt - 1)
                self.db.update_draft(draft_id, error=str(exc))
                self.db.add_log(
                    "ERROR",
                    f"Publish failed for draft {draft_id} attempt {attempt}/3: {exc}",
                )
                if attempt < 3:
                    time.sleep(wait_seconds)

        self.db.update_draft(draft_id, status="failed")
        return False

    def _publish_to_linkedin(self, text: str) -> None:
        username = os.getenv("LI_USERNAME", "")
        password = os.getenv("LI_PASSWORD", "")
        if not username or not password or sync_playwright is None:
            self.db.add_log("INFO", "Playwright credentials/runtime unavailable; simulating publish.")
            return

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto("https://www.linkedin.com/login", timeout=60000)
            page.fill("#username", username)
            page.fill("#password", password)
            page.click('button[type="submit"]')
            page.wait_for_timeout(3000)
            page.goto("https://www.linkedin.com/feed/", timeout=60000)
            page.click("button.share-box-feed-entry__trigger")
            page.fill('div[role="textbox"]', text)
            page.click('button.share-actions__primary-action')
            page.wait_for_timeout(2000)
            browser.close()

    def _daily_count(self) -> int:
        today = date.today().isoformat()
        stored = self.db.get_state("daily_post_count", {"date": today, "count": 0})
        if stored.get("date") != today:
            stored = {"date": today, "count": 0}
            self.db.set_state("daily_post_count", stored)
        return int(stored.get("count", 0))

    def _increment_daily_count(self) -> None:
        today = date.today().isoformat()
        stored = self.db.get_state("daily_post_count", {"date": today, "count": 0})
        if stored.get("date") != today:
            stored = {"date": today, "count": 0}
        stored["count"] = int(stored.get("count", 0)) + 1
        self.db.set_state("daily_post_count", stored)
