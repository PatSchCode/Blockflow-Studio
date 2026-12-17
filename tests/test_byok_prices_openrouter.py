"""OpenRouter's live prices (backend/byok/prices_openrouter.py) and the
estimates built from them (backend/byok/pricing.py).

OpenRouter publishes prices in public model lists that need no key:
``GET /api/v1/videos/models`` (``pricing_skus``) and
``GET /api/v1/images/models/{id}/endpoints`` (``pricing``), read 2026-12-17.
Every test uses a fake transport; nothing reaches OpenRouter.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.byok import prices_openrouter, pricing  # noqa: E402
from backend.byok.http import HttpResponse  # noqa: E402

VIDEOS = {"data": [
    {"id": "alibaba/wan-3.0", "pricing_skus": {
        "duration_seconds_480p": "0.05", "duration_seconds_720p": "0.1", "duration_seconds_1080p": "0.2",
        "input_video_seconds_480p": "0.05", "input_video_seconds_720p": "0.1", "input_video_seconds_1080p": "0.2"}},
    {"id": "alibaba/happywan-prime", "pricing_skus": {
        "duration_seconds_4k": "0.51", "duration_seconds_480p": "0.068", "duration_seconds_720p": "0.14",
        "duration_seconds_1080p": "0.28", "duration_seconds_4k_hdr": "0.59", "input_video_seconds_4k": "0.31",
        "input_video_seconds_480p": "0.0408", "input_video_seconds_720p": "0.084",
        "input_video_seconds_1080p": "0.168"}},
    {"id": "alibaba/wan-3.0-prime", "pricing_skus": {
        "duration_seconds_480p": "0.068", "minimum_cents_per_generation": "10"}},
    {"id": "bytedance/seedance-2.0", "pricing_skus": {"video_tokens": "0.000007", "video_tokens_4k": "0.000004"}},
    {"id": "some/other-model", "pricing_skus": {"duration_seconds_480p": "0.01"}},
]}


def endpoints(*pricing_lists):
    return {"endpoints": [{"provider_slug": f"p{i}", "pricing": p} for i, p in enumerate(pricing_lists)]}


IMAGES = {
    "bytedance-seed/seedream-5-0-flash": endpoints([
        {"billable": "output_image", "unit": "image", "cost_usd": 0.018},
        {"billable": "input_image", "unit": "image", "cost_usd": 0}]),
    "bytedance-seed/seedream-5-0-lite": endpoints([
        {"billable": "output_image", "unit": "image", "cost_usd": 0.035},
        {"billable": "input_image", "unit": "image", "cost_usd": 0.002}]),
    "bytedance-seed/seedream-5-0-pro": endpoints([
        {"billable": "output_image", "unit": "image", "cost_usd": 0.045},
        {"billable": "output_image", "unit": "image", "cost_usd": 0.09, "variant": "high_resolution"}]),
    "bytedance-seed/seedream-5-5": endpoints([
        {"billable": "output_image", "unit": "image", "cost_usd": 0.02, "variant": "1k"},
        {"billable": "output_image", "unit": "image", "cost_usd": 0.03, "variant": "1.5k"},
        {"billable": "output_image", "unit": "image", "cost_usd": 0.04, "variant": "2k"}]),
    "minimax/minimax-h3-image": endpoints([{"billable": "output_image", "unit": "token", "cost_usd": 3.8e-06}]),
    "google/gemini-nano-banana-3": endpoints(
        [{"billable": "output_image", "unit": "image", "cost_usd": 0.1}],
        [{"billable": "output_image", "unit": "image", "cost_usd": 0.12}]),
}
NOW = 1_800_000_000.0


class FakeTransport:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": dict(headers)})
        item = self.routes.get(url)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            return HttpResponse(404, b'{"error":{"code":404,"message":"Not found"}}')
        if isinstance(item, HttpResponse):
            return item
        return HttpResponse(200, json.dumps(item).encode())


def routes():
    r = {prices_openrouter.VIDEO_MODELS_URL: VIDEOS}
    for model, body in IMAGES.items():
        r[prices_openrouter.image_endpoints_url(model)] = body
    return r


@pytest.fixture
def live(monkeypatch):
    transport = FakeTransport(routes())
    monkeypatch.setattr(prices_openrouter, "transport", transport)
    monkeypatch.setattr(prices_openrouter, "clock", lambda: NOW)
    assert prices_openrouter.refresh()["ok"] is True
    return transport


def est(model, mode, params, refs=()):
    return pricing.explain_cost("openrouter", model, mode, {"prompt": "a fox", **params}, list(refs),
                                use_observed=False)


# ------------------------------------------------------------------ the price list


def test_build_reads_per_second_and_per_image_prices():
    led = prices_openrouter.build_ledger(VIDEOS, IMAGES, "2026-12-17T10:00:00Z")
    find = led.find
    assert find("openrouter", "alibaba/wan-3.0", "usd_per_second", "480p", None).amount == 0.05
    assert find("openrouter", "alibaba/wan-3.0", "usd_per_second", "1080p", "input_video_seconds").amount == 0.2
    assert find("openrouter", "alibaba/happywan-prime", "usd_per_second", "4k", None).amount == 0.51
    # One flat image price is listed for each resolution the model offers.
    assert find("openrouter", "bytedance-seed/seedream-5-0-flash", "usd_per_image", "1k", None).amount == 0.018
    assert find("openrouter", "bytedance-seed/seedream-5-0-flash", "usd_per_image", "2k", None).amount == 0.018
    # A zero input-image price adds nothing; a non-zero one is a per-reference surcharge.
    assert find("openrouter", "bytedance-seed/seedream-5-0-flash", "usd_per_reference_image", None, None) is None
    assert find("openrouter", "bytedance-seed/seedream-5-0-lite", "usd_per_reference_image", None,
                None).amount == 0.002
    assert find("openrouter", "bytedance-seed/seedream-5-5", "usd_per_image", "1.5k", None).amount == 0.03
    assert led.generated_at == "2026-12-17T10:00:00Z"
    # Only models BlockFlow offers are kept.
    assert not [e for e in led.entries if e.model == "some/other-model"]


def test_rates_for_settings_blockflow_never_sends_are_ignored():
    led = prices_openrouter.build_ledger(VIDEOS, IMAGES, "2026-12-17T10:00:00Z")
    assert not [e for e in led.entries if "hdr" in (e.resolution or "") or "hdr" in (e.variant or "")]


@pytest.mark.parametrize("model,code", [
    ("bytedance/seedance-2.0", "priced_per_token"),
    ("minimax/minimax-h3-image", "priced_per_token"),
    ("alibaba/wan-3.0-prime", "no_published_price"),          # a charge BlockFlow cannot add up
    ("bytedance-seed/seedream-5-0-pro", "no_published_price"),  # a tier that names no resolution
    ("google/gemini-nano-banana-3", "conflicting_sources"),     # endpoints disagree
])
def test_models_that_cannot_be_priced_up_front_get_a_note(model, code):
    led = prices_openrouter.build_ledger(VIDEOS, IMAGES, "2026-12-17T10:00:00Z")
    note = led.note("openrouter", model)
    assert note is not None and note.code == code
    assert note.source.startswith("https://openrouter.ai/")
    assert not [e for e in led.entries if e.model == model]


@pytest.mark.parametrize("bad", [{"data": [{"id": "alibaba/wan-3.0", "pricing_skus": {"duration_seconds_480p": "x"}}]},
                                 {"data": [{"id": "alibaba/wan-3.0", "pricing_skus": {"duration_seconds_480p": "-1"}}]},
                                 {"data": [{"id": "alibaba/wan-3.0", "pricing_skus": {"duration_seconds_480p": "1e9"}}]},
                                 {"data": [{"id": "alibaba/wan-3.0", "pricing_skus": "nope"}]}])
def test_unreadable_prices_are_not_used(bad):
    led = prices_openrouter.build_ledger(bad, {}, "2026-12-17T10:00:00Z")
    assert led.find("openrouter", "alibaba/wan-3.0", "usd_per_second", "480p", None) is None
    assert led.note("openrouter", "alibaba/wan-3.0").code == "no_published_price"


# ------------------------------------------------------------------ fetching


def test_refresh_reads_the_public_lists_without_a_key(live):
    urls = [c["url"] for c in live.calls]
    assert urls[0] == "https://openrouter.ai/api/v1/videos/models"
    assert sorted(urls[1:]) == sorted(
        f"https://openrouter.ai/api/v1/images/models/{m}/endpoints" for m in IMAGES)
    for call in live.calls:
        assert call["method"] == "GET"
        assert not {k.lower() for k in call["headers"]} & {"authorization", "cookie"}


def test_a_failed_refresh_keeps_the_last_good_list(live, monkeypatch):
    monkeypatch.setattr(prices_openrouter, "transport", FakeTransport({}))
    monkeypatch.setattr(prices_openrouter, "clock", lambda: NOW + prices_openrouter.TTL_S + 1)
    result = prices_openrouter.refresh()
    assert result["ok"] is False and "HTTP 404" in result["error"]
    assert est("wan-3.0", "text_to_video", {"duration": 2, "resolution": "480p"})[0]["amount"] == 0.1


def test_refresh_is_due_once_a_day_and_retried_sooner_after_a_failure(live, monkeypatch):
    assert prices_openrouter.due(NOW + 60) is False
    assert prices_openrouter.due(NOW + prices_openrouter.TTL_S + 1) is True
    prices_openrouter.reset_state()
    monkeypatch.setattr(prices_openrouter, "transport", FakeTransport({}))
    prices_openrouter.refresh()
    assert prices_openrouter.due(NOW + 60) is False
    assert prices_openrouter.due(NOW + prices_openrouter.RETRY_S + 1) is True


def test_a_network_error_is_reported_without_raising(monkeypatch):
    monkeypatch.setattr(prices_openrouter, "transport", FakeTransport({prices_openrouter.VIDEO_MODELS_URL: OSError("down")}))
    result = prices_openrouter.refresh()
    assert result["ok"] is False
    assert prices_openrouter.active() is None


# ------------------------------------------------------------------ estimates


def test_wan_per_second_estimate(live):
    estimate, why = est("wan-3.0", "text_to_video", {"duration": 5, "resolution": "720p"})
    assert why is None
    assert (estimate["amount"], estimate["unit"], estimate["usd_equivalent"]) == (0.5, "usd", 0.5)
    assert estimate["basis"] == "5 s × $0.10/s at 720p"
    assert estimate["price_source"] == "ledger" and estimate["confidence"] == "listed"
    assert estimate["source"] == "https://openrouter.ai/api/v1/videos/models"


def test_input_video_seconds_use_their_own_rate(live):
    refs = [{"kind": "video", "url": "https://x.test/v.mp4", "duration_s": 4}]
    estimate, _ = est("happywan-prime", "omni_reference_to_video", {"duration": 5, "resolution": "1080p"}, refs)
    assert estimate["amount"] == pytest.approx(5 * 0.28 + 4 * 0.168)


def test_unknown_input_video_length_is_a_lower_bound(live):
    refs = [{"kind": "video", "url": "https://x.test/v.mp4"}]
    estimate, _ = est("wan-3.0", "omni_reference_to_video", {"duration": 5, "resolution": "480p"}, refs)
    assert estimate["confidence"] == "partial" and estimate["amount"] == 0.25


def test_image_estimates(live):
    flash, _ = est("seedream-5-flash", "text_to_image", {})
    assert flash["amount"] == 0.018 and flash["basis"] == "1 image × $0.018/image at 1K"
    lite, _ = est("seedream-5-lite", "image_to_image", {}, [{"kind": "image", "url": "https://x.test/a.png"}] * 2)
    assert lite["amount"] == pytest.approx(0.035 + 2 * 0.002)
    tiered, _ = est("seedream-5.5", "text_to_image", {"resolution": "1.5K"})
    assert tiered["amount"] == 0.03


@pytest.mark.parametrize("model,mode,params,code", [
    ("seedance-2", "text_to_video", {"duration": 5}, "priced_per_token"),
    ("minimax-h3-image", "text_to_image", {}, "priced_per_token"),
    ("seedream-5-pro", "text_to_image", {}, "no_published_price"),
    ("nano-banana-3", "text_to_image", {}, "conflicting_sources"),
])
def test_unpriceable_models_say_why(live, model, mode, params, code):
    estimate, why = est(model, mode, params)
    assert estimate is None and why["code"] == code
    assert why["message"].endswith(pricing.AFTER_RUN)


def test_before_the_list_is_loaded_there_is_no_estimate_and_a_reason():
    estimate, why = est("wan-3.0", "text_to_video", {"duration": 5, "resolution": "480p"})
    assert estimate is None and why["code"] == "price_list_unavailable"
    assert "OpenRouter" in why["message"]


def test_kie_and_piapi_estimates_never_touch_the_openrouter_list(monkeypatch):
    def refuse():
        raise AssertionError("not for Kie or PiAPI")

    monkeypatch.setattr(prices_openrouter, "active", refuse)
    estimate, _ = pricing.explain_cost("kie", "wan-3.0", "text_to_video",
                                       {"prompt": "a fox", "duration": 5, "resolution": "480P"}, [],
                                       use_observed=False)
    assert estimate is not None


def test_the_first_estimate_waits_briefly_for_the_first_list(monkeypatch):
    monkeypatch.setattr(prices_openrouter, "transport", FakeTransport(routes()))
    monkeypatch.setattr(prices_openrouter, "AUTO_REFRESH", True)
    estimate, why = est("wan-3.0", "text_to_video", {"duration": 2, "resolution": "480p"})
    assert why is None and estimate["amount"] == 0.1


def test_the_first_wait_is_bounded(monkeypatch):
    import threading

    gate = threading.Event()

    def slow(method, url, headers, body, timeout):
        gate.wait(5)
        return HttpResponse(503, b"")

    monkeypatch.setattr(prices_openrouter, "transport", slow)
    monkeypatch.setattr(prices_openrouter, "AUTO_REFRESH", True)
    monkeypatch.setattr(prices_openrouter, "FIRST_WAIT_S", 0.05)
    try:
        assert prices_openrouter.active() is None
    finally:
        gate.set()
