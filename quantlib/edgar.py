"""SEC EDGAR client + 10-K/10-Q section extraction — the Phase B data layer.

Free, point-in-time-clean text data: a filing's ``acceptanceDateTime`` *is* the
moment the information became public, so there is no restatement/vintage problem
that plagues fundamentals. This module fetches and caches filings and pulls the
two narrative sections that carry the change-in-language signal (Item 1A Risk
Factors, Item 7 MD&A), logging extraction failures so *coverage* is itself a
measured data-quality statistic (Gate 1 of the Phase B plan).

SEC fair-access rules: declare a real ``User-Agent`` with contact info, and stay
under 10 requests/second. Both are enforced here.
"""
from __future__ import annotations

import os
import re
import time
import json
import urllib.request
from dataclasses import dataclass

import pandas as pd

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{doc}"


# ----------------------------------------------------------------------------
# Rate-limited client
# ----------------------------------------------------------------------------
class EdgarClient:
    """Minimal rate-limited EDGAR fetcher with an on-disk cache.

    ``user_agent`` must identify you (SEC requirement); read from the
    ``EDGAR_USER_AGENT`` env var if not passed. Every raw document is cached to
    ``cache_dir`` and fetched at most once, ever.
    """

    def __init__(self, cache_dir: str, user_agent: str | None = None,
                 rate_per_sec: float = 8.0, max_retries: int = 4):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        ua = user_agent or os.environ.get("EDGAR_USER_AGENT")
        if not ua:
            raise ValueError(
                "EDGAR requires a User-Agent with contact info. Pass user_agent= "
                "or set EDGAR_USER_AGENT (e.g. 'Name research email@x.com').")
        self.user_agent = ua
        self._min_interval = 1.0 / rate_per_sec
        self._last = 0.0
        self.max_retries = max_retries

    def _throttle(self):
        dt = time.monotonic() - self._last
        if dt < self._min_interval:
            time.sleep(self._min_interval - dt)
        self._last = time.monotonic()

    def _get(self, url: str) -> bytes:
        for attempt in range(self.max_retries):
            self._throttle()
            req = urllib.request.Request(url, headers={
                "User-Agent": self.user_agent, "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                    if r.info().get("Content-Encoding") == "gzip":
                        import gzip
                        data = gzip.decompress(data)
                    return data
            except Exception:  # 429/503/timeout → exponential backoff
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2.0 ** attempt)
        raise RuntimeError("unreachable")

    # --- submissions / filing index --------------------------------------
    def submissions(self, cik: int) -> dict:
        cache = os.path.join(self.cache_dir, f"submissions_{int(cik):010d}.json")
        if os.path.exists(cache):
            with open(cache) as fh:
                return json.load(fh)
        data = self._get(SUBMISSIONS_URL.format(cik=int(cik)))
        obj = json.loads(data)
        with open(cache, "w") as fh:
            json.dump(obj, fh)
        return obj

    @staticmethod
    def _block_to_frame(rec: dict) -> pd.DataFrame:
        n = len(rec["form"])
        return pd.DataFrame({
            "accession": rec["accessionNumber"], "form": rec["form"],
            "filing_date": rec["filingDate"],
            # period of report (fiscal period end) — the key for matching a 10-Q
            # to the *same fiscal quarter* a year earlier (Cohen-Malloy-Nguyen).
            "report_date": rec.get("reportDate", [""] * n),
            "acceptance_ts": rec.get("acceptanceDateTime", rec["filingDate"]),
            "primary_doc": rec["primaryDocument"],
            "primary_desc": rec.get("primaryDocDescription", [""] * n),
        })

    def filing_index(self, cik: int, forms=("10-K", "10-Q")) -> pd.DataFrame:
        """Full filing index for a CIK, filtered to ``forms``.

        Merges the ``recent`` block with the paginated historical overflow files
        (``filings.files``) so the index reaches back to the filer's first
        electronic filing (~2001), not just the last ~1000 filings — essential
        for having a real in-sample window before the 2019 freeze.

        Returns columns: cik, accession, form, filing_date, acceptance_ts,
        primary_doc, primary_desc.
        """
        sub = self.submissions(cik)
        frames = [self._block_to_frame(sub["filings"]["recent"])]
        for f in sub["filings"].get("files", []):
            cache = os.path.join(self.cache_dir, f"overflow_{f['name']}")
            if os.path.exists(cache):
                with open(cache) as fh:
                    blk = json.load(fh)
            else:
                blk = json.loads(self._get(
                    f"https://data.sec.gov/submissions/{f['name']}"))
                with open(cache, "w") as fh:
                    json.dump(blk, fh)
            frames.append(self._block_to_frame(blk))

        df = pd.concat(frames, ignore_index=True)
        df = df[df["form"].isin(forms)].copy()
        df["cik"] = int(cik)
        df["filing_date"] = pd.to_datetime(df["filing_date"])
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
        df["acceptance_ts"] = pd.to_datetime(df["acceptance_ts"])
        return df.drop_duplicates("accession").sort_values(
            "filing_date").reset_index(drop=True)

    # --- documents -------------------------------------------------------
    def document_cache_path(self, cik: int, accession: str,
                            primary_doc: str) -> str:
        """Path this filing's raw document is cached at (fetched or not)."""
        acc_nodash = accession.replace("-", "")
        return os.path.join(self.cache_dir, f"{int(cik):010d}",
                            f"{acc_nodash}_{primary_doc.replace('/', '_')}")

    def document(self, cik: int, accession: str, primary_doc: str) -> str:
        """Fetch (and cache) a filing's primary document; returns decoded text."""
        cache = self.document_cache_path(cik, accession, primary_doc)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        if os.path.exists(cache):
            with open(cache, "rb") as fh:
                return fh.read().decode("utf-8", "ignore")
        url = ARCHIVE_URL.format(cik=int(cik), acc_nodash=accession.replace("-", ""),
                                 doc=primary_doc)
        raw = self._get(url)
        with open(cache, "wb") as fh:
            fh.write(raw)
        return raw.decode("utf-8", "ignore")


# ----------------------------------------------------------------------------
# HTML → text and section extraction
# ----------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_NL_RE = re.compile(r"\n{3,}")


def html_to_text(html: str) -> str:
    """Strip tags/entities to plain text, preserving paragraph breaks."""
    import html as _html
    txt = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    txt = re.sub(r"(?i)</(p|div|tr|br|li|h[1-6])\s*>", "\n", txt)
    txt = _TAG_RE.sub(" ", txt)
    txt = _html.unescape(txt)
    txt = txt.replace("\xa0", " ")
    txt = _WS_RE.sub(" ", txt)
    txt = _NL_RE.sub("\n\n", txt)
    return txt.strip()


# Section boundaries. Each heading appears several times (TOC line, cross-
# references, the real body); the real section is the *longest* slice from a
# heading to the FIRST following end-anchor. End-anchors are ordered/tight and
# differ by form (a 10-Q has no Item 1B/Properties). "item 7" is never an anchor
# for risk factors — it is far too promiscuous.
_START = {
    "risk_factors": r"item\s*1a\.?\s*[\.\-—: \n]*risk\s+factors",
    "mda_10k": r"item\s*7\.?\s*[\.\-—: \n]*management.{0,3}s\s+discussion",
    "mda_10q": r"item\s*2\.?\s*[\.\-—: \n]*management.{0,3}s\s+discussion",
}
_END = {
    "risk_factors_10k": [r"item\s*1b\.?\s*[\.\-—: \n]*unresolved",
                         r"item\s*1b\b", r"item\s*2\.?\s*[\.\-—: \n]*propert"],
    "risk_factors_10q": [r"item\s*3\.?\s*[\.\-—: \n]*(quantitative|default)",
                         r"item\s*2\.?\s*[\.\-—: \n]*unregistered",
                         r"item\s*6\.?\s*[\.\-—: \n]*exhibit"],
    "mda_10k": [r"item\s*7a\.?\s*[\.\-—: \n]*quantitative", r"item\s*7a\b",
                r"item\s*8\.?\s*[\.\-—: \n]*financial"],
    "mda_10q": [r"item\s*3\.?\s*[\.\-—: \n]*quantitative",
                r"item\s*4\.?\s*[\.\-—: \n]*controls", r"item\s*4\b"],
}


def _extract_one(text: str, low: str, start_pat: str, end_pats: list,
                 cap: int = 300_000) -> str | None:
    """Longest *bounded* slice from a heading to its first end-anchor.

    A section we cannot bound (no end-anchor within ``cap``) is treated as a
    failed extraction (``None``) rather than returned as an unbounded blob — an
    honest miss that surfaces in the coverage statistic instead of poisoning the
    downstream text feature with a whole filing's worth of noise.
    """
    starts = [m.start() for m in re.finditer(start_pat, low)]
    if not starts:
        return None
    best = None
    for s in starts:
        ends = [m.start() for p in end_pats
                for m in re.finditer(p, low) if s + 300 < m.start() <= s + cap]
        if not ends:                          # unbounded → not a real hit
            continue
        chunk = text[s:min(ends)].strip()
        if len(chunk) > 500 and (best is None or len(chunk) > len(best)):
            best = chunk
    return best


def extract_sections(text: str, form: str) -> dict:
    """Extract narrative sections from cleaned filing text.

    Returns ``{"risk_factors": str|None, "mda": str|None}``. ``None`` means the
    section could not be located (counted toward the coverage statistic, not
    silently dropped). MD&A is the workhorse for the change-in-language signal;
    10-Q risk factors are often a one-line "no material changes" and may be None.
    """
    low = text.lower()
    is_10k = form.startswith("10-K")
    rf_end = _END["risk_factors_10k"] if is_10k else _END["risk_factors_10q"]
    return {
        "risk_factors": _extract_one(text, low, _START["risk_factors"], rf_end),
        "mda": _extract_one(text, low, _START["mda_10k" if is_10k else "mda_10q"],
                            _END["mda_10k" if is_10k else "mda_10q"]),
    }


@dataclass
class FilingRecord:
    cik: int
    ticker: str
    form: str
    filing_date: pd.Timestamp
    acceptance_ts: pd.Timestamp
    accession: str
    primary_doc: str
    has_risk_factors: bool
    has_mda: bool
    n_chars: int


__all__ = ["EdgarClient", "html_to_text", "extract_sections", "FilingRecord"]
