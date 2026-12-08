"""Beginner friendly web scraping example using only the Python standard library.

The notebook fetches Wikipedia's Asian countries by area page and inspects its
title and links. This version wraps those tasks in a reusable class and also
extracts HTML tables. Run without arguments for an offline parser example, or
pass a URL to fetch a live page:

    python Web_Scraping_using_Python.py https://en.wikipedia.org/wiki/List_of_Asian_countries_by_area
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass
class ScrapeResult:
    """Structured information extracted from one HTML document."""

    url: str
    title: str = ""
    links: List[Dict[str, str]] = field(default_factory=list)
    tables: List[List[List[str]]] = field(default_factory=list)

    def metrics(self) -> Dict[str, int]:
        """Return useful scrape completeness counts."""
        return {
            "link_count": len(self.links),
            "table_count": len(self.tables),
            "table_row_count": sum(len(table) for table in self.tables),
            "nonempty_table_row_count": sum(
                bool(any(cell.strip() for cell in row))
                for table in self.tables for row in table
            ),
        }


class _PageParser(HTMLParser):
    """Collect title, anchor text/hrefs, and rows from HTML tables."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: List[str] = []
        self.links: List[Dict[str, str]] = []
        self.tables: List[List[List[str]]] = []
        self._in_title = False
        self._anchor_href: Optional[str] = None
        self._anchor_parts: List[str] = []
        self._table: Optional[List[List[str]]] = None
        self._row: Optional[List[str]] = None
        self._cell_parts: Optional[List[str]] = None

    @staticmethod
    def _attrs(attrs: List[tuple]) -> Dict[str, str]:
        return {key: value or "" for key, value in attrs}

    def handle_starttag(self, tag: str, attrs: List[tuple]) -> None:
        tag = tag.lower()
        attributes = self._attrs(attrs)
        if tag == "title":
            self._in_title = True
        elif tag == "a":
            self._anchor_href = attributes.get("href", "")
            self._anchor_parts = []
        elif tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell_parts = []

    def handle_startendtag(self, tag: str, attrs: List[tuple]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
        if self._anchor_href is not None:
            self._anchor_parts.append(text)
        if self._cell_parts is not None:
            self._cell_parts.append(text)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
        elif tag == "a" and self._anchor_href is not None:
            self.links.append({"text": " ".join(self._anchor_parts).strip(), "href": self._anchor_href})
            self._anchor_href = None
            self._anchor_parts = []
        elif tag in ("td", "th") and self._cell_parts is not None:
            if self._row is not None:
                self._row.append(" ".join(self._cell_parts).strip())
            self._cell_parts = None
        elif tag == "tr" and self._row is not None:
            if self._table is not None:
                self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None


class WebScraper:
    """Fetch HTML pages and extract their title, links, and table contents."""

    DEFAULT_URL = "https://en.wikipedia.org/wiki/List_of_Asian_countries_by_area"

    def __init__(self, timeout: float = 15) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout

    def fetch(self, url: str) -> str:
        """Download a page and return decoded HTML, raising useful errors."""
        request = Request(url, headers={"User-Agent": "EducationalWebScraper/1.0 (learning example)"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.read().decode(charset, errors="replace")
        except HTTPError as exc:
            raise RuntimeError(f"The server returned HTTP {exc.code} for {url}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc

    @staticmethod
    def parse(html: str, url: str = "(provided HTML)") -> ScrapeResult:
        """Parse an HTML string without downloading it."""
        parser = _PageParser()
        parser.feed(html)
        parser.close()
        return ScrapeResult(
            url=url,
            title=" ".join(parser.title_parts).strip(),
            links=parser.links,
            tables=parser.tables,
        )

    def scrape(self, url: str) -> ScrapeResult:
        """Fetch a URL and parse its HTML."""
        return self.parse(self.fetch(url), url=url)


OFFLINE_HTML = """<!doctype html>
<html><head><title>Asian countries by area (sample)</title></head>
<body><a href="/wiki/China">China</a>
<table><tr><th>Country</th><th>Area (km2)</th></tr>
<tr><td>China</td><td>9,596,961</td></tr>
<tr><td>India</td><td>3,287,263</td></tr></table></body></html>"""


def display_result(result: ScrapeResult, max_links: int = 5, max_rows: int = 5) -> None:
    """Print a concise human-readable view of the extracted content."""
    print(f"Page title: {result.title or '(not found)'}")
    print(f"URL: {result.url}")
    print("\nScrape metrics:")
    for name, value in result.metrics().items():
        print(f"  {name}: {value}")
    print(f"\nFirst {min(max_links, len(result.links))} links:")
    for link in result.links[:max_links]:
        print(f"  {link['text'] or '(no link text)'} -> {link['href']}")
    print("\nTable preview:")
    rows_shown = 0
    for table_index, table in enumerate(result.tables, start=1):
        print(f"  Table {table_index}:")
        for row in table:
            print("    " + " | ".join(row))
            rows_shown += 1
            if rows_shown >= max_rows:
                return
    if not result.tables:
        print("  No HTML tables found.")


def main(argv: List[str]) -> int:
    """Run live scraping when a URL is supplied; otherwise demonstrate offline."""
    scraper = WebScraper()
    if len(argv) > 1:
        url = argv[1]
        try:
            result = scraper.scrape(url)
        except RuntimeError as exc:
            print(f"Scraping failed: {exc}", file=sys.stderr)
            return 1
    else:
        print("No URL supplied; demonstrating the parser with a local HTML sample.\n")
        result = scraper.parse(OFFLINE_HTML, url="(offline sample)")
        print(f"To scrape the notebook's live page, run: python {argv[0]} {scraper.DEFAULT_URL}\n")
    display_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
