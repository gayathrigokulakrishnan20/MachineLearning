"""Scrape country-area data from the Wikipedia page used in the notebook.

Run online::

    python Web_Scraping_Using_Python.py

Or parse a saved HTML page without a network request::

    python Web_Scraping_Using_Python.py --html saved_page.html

The selected table is written to ``asian_countries_by_area.csv`` beside this
script. The scraper uses only Python's standard library.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_URL = "https://en.wikipedia.org/wiki/List_of_Asian_countries_by_area"


@dataclass
class HtmlTable:
    """A parsed HTML table represented as headers and text rows."""

    headers: list[str]
    rows: list[list[str]]


class _PageTableParser(HTMLParser):
    """Collect top-level HTML tables while ignoring nested table contents."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[HtmlTable] = []
        self.title_parts: list[str] = []
        self._in_title = False
        self._table_depth = 0
        self._table_rows: list[list[tuple[str, str]]] = []
        self._row: Optional[list[tuple[str, str]]] = None
        self._cell_tag: Optional[str] = None
        self._cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        tag = tag.casefold()
        if tag == "title":
            self._in_title = True
        elif tag == "table":
            if self._table_depth == 0:
                self._table_rows = []
            self._table_depth += 1
        elif self._table_depth == 1 and tag == "tr":
            self._row = []
        elif self._table_depth == 1 and tag in {"th", "td"} and self._row is not None:
            self._cell_tag = tag
            self._cell_parts = []
        elif self._table_depth == 1 and tag in {"br", "p", "li"} and self._cell_tag:
            self._cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if tag == "title":
            self._in_title = False
        elif self._table_depth == 1 and tag in {"th", "td"} and self._cell_tag == tag:
            text = re.sub(r"\s+", " ", "".join(self._cell_parts)).strip()
            if self._row is not None:
                self._row.append((tag, text))
            self._cell_tag = None
            self._cell_parts = []
        elif self._table_depth == 1 and tag == "tr" and self._row is not None:
            if self._row:
                self._table_rows.append(self._row)
            self._row = None
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if self._table_depth == 0:
                self.tables.append(self._normalize_table(self._table_rows))

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._table_depth == 1 and self._cell_tag:
            self._cell_parts.append(data)

    @staticmethod
    def _normalize_table(raw_rows: list[list[tuple[str, str]]]) -> HtmlTable:
        if not raw_rows:
            return HtmlTable([], [])
        first_row = raw_rows[0]
        has_header = any(tag == "th" for tag, _ in first_row)
        header = [text for _, text in first_row] if has_header else []
        data_rows = raw_rows[1:] if has_header else raw_rows
        width = max([len(header), *(len(row) for row in data_rows)], default=0)
        if width == 0:
            return HtmlTable([], [])
        if not header:
            header = [f"column_{index + 1}" for index in range(width)]
        header += [f"column_{index + 1}" for index in range(len(header), width)]
        rows = [[text for _, text in row] + [""] * (width - len(row)) for row in data_rows]
        return HtmlTable(header, rows)


class CountryAreaWebScraper:
    """Fetch or read HTML, extract the country-area table, and save it as CSV."""

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 30.0) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.url = url
        self.timeout = timeout
        self.page_title = ""
        self.tables: list[HtmlTable] = []

    def fetch_html(self) -> str:
        """Fetch the URL with a descriptive user agent and a finite timeout."""
        request = Request(self.url, headers={"User-Agent": "DataScienceNotebookExample/1.0 (educational scraper)"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                encoding = response.headers.get_content_charset() or "utf-8"
                return response.read().decode(encoding, errors="replace")
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not fetch {self.url}: {exc}") from exc

    def parse_html(self, html: str) -> list[HtmlTable]:
        """Extract page title and all top-level tables from an HTML string."""
        parser = _PageTableParser()
        parser.feed(html)
        parser.close()
        self.page_title = re.sub(r"\s+", " ", "".join(parser.title_parts)).strip()
        self.tables = [table for table in parser.tables if table.headers and table.rows]
        if not self.tables:
            raise ValueError("No parseable HTML tables were found on the page")
        return self.tables

    def select_country_area_table(self, index: Optional[int] = None) -> HtmlTable:
        """Select a table by index or by country/area column headings."""
        if not self.tables:
            raise RuntimeError("call parse_html() before selecting a table")
        if index is not None:
            if index < 0 or index >= len(self.tables):
                raise IndexError(f"table index {index} is out of range (found {len(self.tables)} tables)")
            return self.tables[index]
        for table in self.tables:
            headings = [re.sub(r"\W+", " ", name).strip().casefold() for name in table.headers]
            if any("country" in name for name in headings) and any("area" in name for name in headings):
                return table
        # Fallback: select the largest table likely to contain the article data.
        return max(self.tables, key=lambda table: len(table.rows) * len(table.headers))

    @staticmethod
    def save_csv(table: HtmlTable, output_path: str | Path) -> Path:
        """Write a parsed table as UTF-8 CSV and return the resulting path."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(table.headers)
            writer.writerows(table.rows)
        return path

    def run(
        self,
        html_path: Optional[str | Path] = None,
        table_index: Optional[int] = None,
        output_path: Optional[str | Path] = None,
    ) -> tuple[HtmlTable, Path]:
        """Scrape, select, and save the country-area table."""
        if html_path:
            source_path = Path(html_path)
            if not source_path.is_file():
                raise FileNotFoundError(f"HTML file not found: {source_path}")
            html = source_path.read_text(encoding="utf-8", errors="replace")
        else:
            html = self.fetch_html()
        self.parse_html(html)
        selected = self.select_country_area_table(table_index)
        output = Path(output_path) if output_path else Path(__file__).with_name("asian_countries_by_area.csv")
        saved_path = self.save_csv(selected, output)
        return selected, saved_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="page URL to scrape")
    parser.add_argument("--html", help="read a local saved HTML file instead of fetching a URL")
    parser.add_argument("--table-index", type=int, help="explicit zero-based table index")
    parser.add_argument("--output", help="CSV output path")
    parser.add_argument("--preview", type=int, default=8, help="number of table rows to print")
    args = parser.parse_args(argv)
    if args.preview < 0:
        parser.error("--preview must be zero or greater")

    scraper = CountryAreaWebScraper(args.url)
    table, output_path = scraper.run(args.html, args.table_index, args.output)
    print(f"Page: {scraper.page_title or args.url}")
    print(f"Tables parsed: {len(scraper.tables)} | Selected dimensions: {len(table.rows)} rows x {len(table.headers)} columns")
    print(f"Headers: {', '.join(table.headers)}")
    for row in table.rows[:args.preview]:
        print(" | ".join(row))
    print(f"CSV saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
