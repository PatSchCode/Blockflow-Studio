"""OpenRouter's prices, read live from its public model lists.

OpenRouter publishes what it charges in two lists that need no API key:

- ``GET /api/v1/videos/models``: ``pricing_skus`` per video model, US dollars
  as strings (keys containing ``cents`` are in cents);
- ``GET /api/v1/images/models/{id}/endpoints``: ``pricing`` lines per endpoint
  (``billable``, ``unit`` image | megapixel | token | request, ``cost_usd``,
  optional ``variant`` tier such as ``2k``).

They are turned into a ``price_ledger.Ledger`` holding only the models
BlockFlow offers on OpenRouter, which ``pricing.py`` reads for provider
``openrouter`` (the bundled price ledger covers Kie and PiAPI). Only what can
be added up before a run becomes a price: a per-second rate per resolution
(plus an input-video rate), or a per-image rate (plus a per-reference-image
charge). Anything else (token billing, a minimum charge, a tier that names no
resolution, endpoints that disagree) becomes a note saying why there is no
estimate. Kept in its own file so upstream changes to ``pricing.py`` merge
cleanly.

The list is fetched in the background at most once a day (sooner after a
failure) and kept in memory; only the first estimate waits for it, briefly. Source pages
read 2026-12-17: openrouter.ai/docs/api_reference/videos ("How video is
priced") and the images ``listModelEndpoints`` reference.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from backend.byok import price_ledger
from backend.byok.errors import ProviderError
from backend.byok.http import Transport, UrllibTransport
from backend.byok.spec import IMAGE_MODES, VIDEO_MODES

logger = logging.getLogger(__name__)

PROVIDER = "openrouter"
VIDEO_MODELS_URL = "https://openrouter.ai/api/v1/videos/models"
VIDEO_PRICING_DOC = "https://openrouter.ai/docs/api_reference/videos"
TTL_S = 24 * 3600.0
RETRY_S = 15 * 60.0
TIMEOUT_S = 15.0
MAX_BYTES = 5_000_000
MAX_RATE_USD = 100.0
INPUT_VIDEO_VARIANT = "input_video_seconds"
AUTO_REFRESH = True  # start a background refresh from active() when one is due
FIRST_WAIT_S = 4.0  # how long the first estimate waits for the first list

transport: Transport = UrllibTransport()
clock: Callable[[], float] = time.time

_HEADERS = {"Accept": "application/json", "User-Agent": "BlockFlow price check"}


def image_endpoints_url(model: str) -> str:
    return f"https://openrouter.ai/api/v1/images/models/{quote(model, safe='/')}/endpoints"


def _offered_models() -> tuple[set[str], set[str], dict[str, tuple[str, ...]]]:
    """(video model ids, image model ids, resolutions per model id) BlockFlow offers on OpenRouter."""
    from backend.byok.catalog import CATALOG

    videos: set[str] = set()
    images: set[str] = set()
    resolutions: dict[str, tuple[str, ...]] = {}
    for model in CATALOG:
        offering = model.offering(PROVIDER)
        if offering is None or not offering.offered:
            continue
        for spec in offering.modes:
            if not spec.supported or spec.ids is None:
                continue
            target = videos if spec.mode in VIDEO_MODES else images if spec.mode in IMAGE_MODES else None
            if target is None:
                continue
            target.add(spec.ids.model)
            if spec.resolutions:
                resolutions[spec.ids.model] = tuple(v.lower() for v in spec.resolutions.values)
    return videos, images, resolutions


def _usd(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return amount if math.isfinite(amount) and 0 <= amount <= MAX_RATE_USD else None


def _note(model: str, code: str, message: str, source: str) -> price_ledger.Note:
    return price_ledger.Note(provider=PROVIDER, model=model, code=code, message=message, source=source)


_TOKENS = "OpenRouter bills this model per token, so the cost depends on the output and cannot be estimated up front."
_UNREADABLE = "OpenRouter's price list for this model has a charge BlockFlow cannot add up before the run."


def _video_prices(model: str, skus: Any, resolutions: tuple[str, ...], as_of: str
                  ) -> tuple[list[price_ledger.Entry], price_ledger.Note | None]:
    if not isinstance(skus, Mapping) or not skus:
        return [], _note(model, "no_published_price", _UNREADABLE, VIDEO_MODELS_URL)
    if any(str(k).startswith("video_tokens") for k in skus):
        return [], _note(model, "priced_per_token", _TOKENS, f"{VIDEO_MODELS_URL}; {VIDEO_PRICING_DOC}")
    entries: list[price_ledger.Entry] = []
    for key, raw in skus.items():
        key = str(key)
        for prefix, variant in (("duration_seconds_", None), ("input_video_seconds_", INPUT_VIDEO_VARIANT)):
            if key.startswith(prefix):
                res = key[len(prefix):]
                break
        else:
            # A minimum, a per-image charge, cents...: an amount BlockFlow cannot add up.
            return [], _note(model, "no_published_price", _UNREADABLE, VIDEO_MODELS_URL)
        if res not in resolutions:
            continue  # a tier BlockFlow never asks for (e.g. 4k_hdr)
        amount = _usd(raw)
        if amount is None:
            return [], _note(model, "no_published_price", _UNREADABLE, VIDEO_MODELS_URL)
        entries.append(price_ledger.Entry(provider=PROVIDER, model=model, unit="usd_per_second", amount=amount,
                                          source=VIDEO_MODELS_URL, source_row=f"{model} {key}", as_of=as_of,
                                          resolution=res, variant=variant, usd=amount))
    if not any(e.variant is None for e in entries):
        return [], _note(model, "no_published_price", _UNREADABLE, VIDEO_MODELS_URL)
    return entries, None


def _image_lines(body: Any) -> list[tuple[str, str, str | None, float | None]] | None:
    """The pricing lines of the model's endpoints, when every endpoint lists the same ones."""
    found = body.get("endpoints") if isinstance(body, Mapping) else None
    if not isinstance(found, list) or not found:
        return None
    sets = []
    for endpoint in found:
        pricing = endpoint.get("pricing") if isinstance(endpoint, Mapping) else None
        if not isinstance(pricing, list) or not pricing:
            return None
        lines = []
        for line in pricing:
            if not isinstance(line, Mapping):
                return None
            variant = line.get("variant")
            lines.append((str(line.get("billable") or ""), str(line.get("unit") or ""),
                          str(variant).lower() if variant is not None else None, _usd(line.get("cost_usd"))))
        sets.append(sorted(lines, key=repr))
    return sets[0] if all(s == sets[0] for s in sets) else []


def _image_prices(model: str, body: Any, resolutions: tuple[str, ...], as_of: str
                  ) -> tuple[list[price_ledger.Entry], price_ledger.Note | None]:
    url = image_endpoints_url(model)
    lines = _image_lines(body)
    if lines is None:
        return [], _note(model, "no_published_price", _UNREADABLE, url)
    if lines == []:
        return [], _note(model, "conflicting_sources",
                         "OpenRouter's endpoints for this model list different prices, so the charge depends on "
                         "which one runs the request.", url)
    if any(unit == "token" for _, unit, _, _ in lines):
        return [], _note(model, "priced_per_token", _TOKENS, url)
    entries: list[price_ledger.Entry] = []
    for billable, unit, variant, amount in lines:
        if unit != "image" or amount is None or billable not in ("output_image", "input_image"):
            return [], _note(model, "no_published_price", _UNREADABLE, url)
        if billable == "input_image":
            if variant is not None:
                return [], _note(model, "no_published_price", _UNREADABLE, url)
            if amount > 0:
                entries.append(price_ledger.Entry(PROVIDER, model, "usd_per_reference_image", amount, url,
                                                  f"{model} input_image", as_of, usd=amount))
            continue
        if variant is not None and variant not in resolutions:
            # e.g. "high_resolution": OpenRouter does not say which resolutions it covers.
            return [], _note(model, "no_published_price",
                             "OpenRouter lists price tiers for this model that do not say which resolutions they "
                             "cover.", url)
        entries.append(price_ledger.Entry(PROVIDER, model, "usd_per_image", amount, url,
                                          f"{model} output_image {variant or ''}".strip(), as_of,
                                          resolution=variant, usd=amount))
    outputs = [e for e in entries if e.unit == "usd_per_image"]
    if not outputs:
        return [], _note(model, "no_published_price", _UNREADABLE, url)
    if any(e.resolution is not None for e in outputs):
        if any(e.resolution is None for e in outputs):
            # A flat price next to tiers: which applies is not said.
            return [], _note(model, "no_published_price", _UNREADABLE, url)
    else:
        # One flat price for every resolution: list it for each, so a lookup by resolution finds it.
        flat = outputs[0]
        entries = [e for e in entries if e.unit != "usd_per_image"]
        entries += [price_ledger.Entry(PROVIDER, model, "usd_per_image", flat.amount, url, flat.source_row, as_of,
                                       resolution=r, usd=flat.amount) for r in resolutions or (None,)]
    return entries, None


def build_ledger(videos: Any, images: Mapping[str, Any], fetched_at: str) -> price_ledger.Ledger:
    """A ledger of the offered OpenRouter models from the two public lists. Pure."""
    video_ids, image_ids, resolutions = _offered_models()
    as_of = fetched_at[:10]
    entries: list[price_ledger.Entry] = []
    notes: list[price_ledger.Note] = []
    listed = videos.get("data") if isinstance(videos, Mapping) else None
    by_id = {m.get("id"): m for m in listed if isinstance(m, Mapping)} if isinstance(listed, list) else {}
    for model in sorted(video_ids):
        found, note = _video_prices(model, (by_id.get(model) or {}).get("pricing_skus"),
                                    resolutions.get(model, ()), as_of)
        entries += found
        if note:
            notes.append(note)
    for model in sorted(image_ids):
        found, note = _image_prices(model, images.get(model), resolutions.get(model, ()), as_of)
        entries += found
        if note:
            notes.append(note)
    sources = {VIDEO_MODELS_URL: {"url": VIDEO_MODELS_URL, "fetched_at": fetched_at}}
    for model in sorted(image_ids):
        sources[image_endpoints_url(model)] = {"url": image_endpoints_url(model), "fetched_at": fetched_at}
    return price_ledger.Ledger(schema_version=1, generated_at=fetched_at, sources=sources, entries=tuple(entries),
                               notes=tuple(notes))


# ------------------------------------------------------------------ fetching and state


class _State:
    def __init__(self) -> None:
        self.ledger: price_ledger.Ledger | None = None
        self.fetched_at: float | None = None
        self.attempted_at: float | None = None
        self.error: str | None = None
        self.thread: threading.Thread | None = None


_lock = threading.Lock()
_state = _State()


def reset_state() -> None:
    global _state
    with _lock:
        _state = _State()


def _get(url: str) -> Any:
    try:
        resp = transport("GET", url, dict(_HEADERS), None, TIMEOUT_S)
    except (ProviderError, OSError) as exc:
        raise RuntimeError(f"{url}: {type(exc).__name__}") from None
    if resp.status != 200:
        raise RuntimeError(f"{url}: HTTP {resp.status}")
    if len(resp.body) > MAX_BYTES:
        raise RuntimeError(f"{url}: larger than {MAX_BYTES} bytes")
    try:
        return json.loads(resp.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise RuntimeError(f"{url}: not JSON") from None


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def refresh() -> dict[str, Any]:
    """Fetch both lists and replace the prices. A failure keeps the last good list."""
    now = clock()
    with _lock:
        _state.attempted_at = now
    try:
        _, image_ids, _ = _offered_models()
        videos = _get(VIDEO_MODELS_URL)
        images = {model: _get(image_endpoints_url(model)) for model in sorted(image_ids)}
        led = build_ledger(videos, images, _iso(now))
    except RuntimeError as exc:
        logger.info("OpenRouter price list not refreshed (%s)", exc)
        with _lock:
            _state.error = str(exc)
        return {"ok": False, "error": str(exc)}
    with _lock:
        _state.ledger, _state.fetched_at, _state.error = led, now, None
    return {"ok": True, "entries": len(led.entries), "notes": len(led.notes)}


def due(now: float) -> bool:
    with _lock:
        if _state.fetched_at is not None and now - _state.fetched_at < TTL_S:
            return False
        if _state.error is not None and _state.attempted_at is not None:
            return now - _state.attempted_at >= RETRY_S
        return True


def _refresh_in_background() -> threading.Thread | None:
    """The running refresh, started when one is due."""
    with _lock:
        running = _state.thread
        if running is not None and running.is_alive():
            return running
    if not due(clock()):
        return None
    thread = threading.Thread(target=refresh, name="openrouter-price-refresh", daemon=True)
    with _lock:
        _state.thread = thread
    thread.start()
    return thread


def active() -> price_ledger.Ledger | None:
    """The current price list, or None while none has been fetched.
    Starts a background refresh when one is due. Only while there is no list
    yet does it wait for that refresh, at most ``FIRST_WAIT_S``."""
    if AUTO_REFRESH:
        thread = _refresh_in_background()
        with _lock:
            have = _state.ledger is not None
        if thread is not None and not have:
            thread.join(FIRST_WAIT_S)
    with _lock:
        return _state.ledger
