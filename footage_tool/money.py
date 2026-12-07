"""Showing costs in your currency. Google prices Gemini in US dollars, so everything is
counted in USD internally and converted only for display. The rate is fetched once a day
(European Central Bank rates via frankfurter.app, free, no key) and cached; offline, the
fallback rate in config.toml is used."""
from __future__ import annotations

import json
import time
import urllib.request

from .project import ROOT, load_config, read_json, write_json

SYMBOLS = {"AUD": "A$", "USD": "US$", "NZD": "NZ$", "CAD": "C$", "GBP": "£", "EUR": "€"}
CACHE = ROOT / "projects" / "exchange_rate.json"


def _cfg():
    try:
        return load_config().get("display", {})
    except Exception:
        return {}


def currency() -> str:
    return str(_cfg().get("currency", "AUD")).upper()


def rate(cur: str | None = None) -> float:
    """How many of the display currency one US dollar buys."""
    cur = cur or currency()
    if cur == "USD":
        return 1.0
    cache = read_json(CACHE) or {}
    hit = cache.get(cur)
    if hit and time.time() - hit["at"] < 86400:
        return hit["rate"]
    try:
        with urllib.request.urlopen(
                f"https://api.frankfurter.app/latest?from=USD&to={cur}", timeout=4) as r:
            value = float(json.load(r)["rates"][cur])
        cache[cur] = {"rate": value, "at": time.time()}
        write_json(CACHE, cache)
        return value
    except Exception:
        if hit:                                     # stale but real beats a guess
            return hit["rate"]
        return float(_cfg().get("fallback_rate", 1.45 if cur == "AUD" else 1.0))


def fmt(usd: float, digits: int = 2) -> str:
    """'A$0.42' style, in the chosen display currency."""
    cur = currency()
    return f"{SYMBOLS.get(cur, cur + ' ')}{usd * rate(cur):.{digits}f}"
