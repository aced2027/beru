import contextlib
import logging
import re
from typing import Any

from playwright.async_api import (
    Browser,
    BrowserContext,
    Dialog,
    Locator,
    Page,
    Playwright,
    async_playwright,
)

logger = logging.getLogger("agent")

DEFAULT_TIMEOUT = 15000
NAVIGATION_TIMEOUT = 25000


class BrowserManager:
    """Owns the shared Playwright browser instance, tab lifecycles, and locator resolution."""

    def __init__(self) -> None:
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._pages: dict[str, Page] = {}
        self._active_page_id: str | None = None
        self._tab_counter: int = 0

    async def start(self) -> None:
        if self._browser is not None and self._browser.is_connected():
            return
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        self._context = await self._browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        logger.info("Playwright browser and context started")

    async def stop(self) -> None:
        for page in list(self._pages.values()):
            with contextlib.suppress(Exception):
                await page.close()
        self._pages.clear()
        self._active_page_id = None

        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None

        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None

        if self._playwright is not None:
            with contextlib.suppress(Exception):
                await self._playwright.stop()
            self._playwright = None
        logger.info("Playwright browser stopped")

    def is_connected(self) -> bool:
        return self._browser is not None and self._browser.is_connected()

    async def _handle_dialog(self, dialog: Dialog) -> None:
        logger.warning("Auto-dismissing JS dialog %s: %s", dialog.type, dialog.message)
        with contextlib.suppress(Exception):
            await dialog.dismiss()

    async def new_page(self, page_id: str | None = None) -> Page:
        if self._context is None:
            await self.start()
        assert self._context is not None

        self._tab_counter += 1
        resolved_id = page_id if page_id else f"tab_{self._tab_counter}"

        page = await self._context.new_page()
        page.set_default_timeout(DEFAULT_TIMEOUT)
        page.set_default_navigation_timeout(NAVIGATION_TIMEOUT)
        page.on("dialog", self._handle_dialog)

        self._pages[resolved_id] = page
        self._active_page_id = resolved_id
        return page

    async def get_active_page(self) -> Page:
        """Returns the currently active page, or spawns a new one if none open."""
        if (
            self._active_page_id
            and self._active_page_id in self._pages
            and not self._pages[self._active_page_id].is_closed()
        ):
            return self._pages[self._active_page_id]

        # Check for any existing non-closed page
        for pid, pg in list(self._pages.items()):
            if not pg.is_closed():
                self._active_page_id = pid
                return pg

        return await self.new_page()

    async def get_page(self, page_id: str) -> Page | None:
        page = self._pages.get(page_id)
        if page and not page.is_closed():
            return page
        return None

    async def switch_page(self, page_id: str) -> Page:
        if page_id not in self._pages:
            raise ValueError(
                f"Tab '{page_id}' not found. Available tabs: {list(self._pages.keys())}"
            )
        page = self._pages[page_id]
        if page.is_closed():
            self._pages.pop(page_id, None)
            raise ValueError(f"Tab '{page_id}' was closed.")
        self._active_page_id = page_id
        await page.bring_to_front()
        return page

    async def close_page(self, page_id: str | None = None) -> None:
        target_id = page_id or self._active_page_id
        if not target_id:
            return

        page = self._pages.pop(target_id, None)
        if page is not None:
            with contextlib.suppress(Exception):
                await page.close()

        if self._active_page_id == target_id:
            remaining = [
                pid for pid, pg in self._pages.items() if not pg.is_closed()
            ]
            self._active_page_id = remaining[-1] if remaining else None

    async def close_all_pages(self) -> None:
        for page_id in list(self._pages.keys()):
            await self.close_page(page_id)
        self._active_page_id = None

    async def list_pages(self) -> list[dict[str, Any]]:
        results = []
        for pid, pg in list(self._pages.items()):
            if pg.is_closed():
                continue
            title = ""
            with contextlib.suppress(Exception):
                title = await pg.title()
            results.append(
                {
                    "id": pid,
                    "title": title or "Untitled",
                    "url": pg.url,
                    "is_active": (pid == self._active_page_id),
                }
            )
        return results

    @property
    def active_page_id(self) -> str | None:
        return self._active_page_id

    @property
    def page_ids(self) -> list[str]:
        return [
            pid for pid, pg in self._pages.items() if not pg.is_closed()
        ]

    async def find_element(self, page: Page, target: str) -> Locator:
        """Smart element locator supporting roles, text, labels, placeholders, and CSS/XPath."""
        clean = target.strip()

        # If it clearly looks like a selector:
        is_selector = (
            clean.startswith(("#", ".", "//", "xpath=", "css="))
            or "[" in clean
            or ">" in clean
            or clean.startswith("text=")
        )
        if is_selector:
            loc = page.locator(clean)
            if await loc.count() > 0:
                return loc.first

        pattern = re.compile(re.escape(clean), re.IGNORECASE)

        # Try semantic matchers
        candidates: list[Locator] = [
            page.get_by_role("button", name=pattern),
            page.get_by_role("link", name=pattern),
            page.get_by_role("textbox", name=pattern),
            page.get_by_role("combobox", name=pattern),
            page.get_by_role("checkbox", name=pattern),
            page.get_by_label(pattern),
            page.get_by_placeholder(pattern),
            page.get_by_text(pattern),
            page.locator(f"[name='{clean}']"),
            page.locator(f"[name*='{clean}' i]"),
            page.locator(f"[id='{clean}']"),
            page.locator(f"[id*='{clean}' i]"),
            page.locator(f"button:has-text('{clean}')"),
            page.locator(f"a:has-text('{clean}')"),
            page.locator(f"[aria-label*='{clean}' i]"),
            page.locator(f"[title*='{clean}' i]"),
            page.locator(clean),  # standard CSS fallback
        ]

        for candidate in candidates:
            with contextlib.suppress(Exception):
                if await candidate.count() > 0:
                    return candidate.first

        raise ValueError(f"Could not find any element matching '{clean}'.")


browser_manager = BrowserManager()
