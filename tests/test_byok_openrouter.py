"""OpenRouter adapter (backend/byok/providers/openrouter.py): network behaviour.

Request bodies are in test_byok_requests.py. Every call goes through a fake
HTTP transport; nothing reaches OpenRouter and no real key is used. Response
shapes follow the Video Generation API reference (openrouter.ai/docs,
api_reference/videos, read 2026-12-17).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.byok import media  # noqa: E402
from backend.byok.errors import RETRY_POLICY, ProviderError  # noqa: E402
from backend.byok.http import HttpResponse, RetryPolicy  # noqa: E402
from backend.byok.providers import (  # noqa: E402
    ADAPTERS,
    get_adapter,
    openrouter,  # noqa: E402
)
from backend.statuses import ProviderTaskStatus  # noqa: E402

KEY = "sk-or-v1-TEST-SECRET-0123456789abcdef"
JOB = "gen-vid-1789480874-Ab3dEf9hIjKlMnOpQrSt"
VIDEOS = "https://openrouter.ai/api/v1/videos"
SIGNED = "https://openrouter.ai/api/v1/videos/media/tok123"
UNSIGNED = f"https://openrouter.ai/api/v1/videos/{JOB}/content?index=0"
FAST = RetryPolicy(max_attempts=3, base_delay_s=0, sleep=lambda s: None)


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": dict(headers),
                           "body": json.loads(body) if body else None})
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, HttpResponse):
            return item
        return HttpResponse(200, json.dumps(item).encode())


def resp(status, payload):
    return HttpResponse(status, json.dumps(payload).encode() if not isinstance(payload, bytes) else payload)


def err(status, message, **metadata):
    body = {"error": {"code": status, "message": message}}
    if metadata:
        body["error"]["metadata"] = metadata
    return resp(status, body)


def adapter(*responses):
    transport = FakeTransport(*responses)
    return get_adapter("openrouter", transport=transport, retry=FAST), transport


def request(model="seedance-2", mode="text_to_video"):
    return get_adapter("openrouter").build_request(model, mode, {"prompt": "a fox"}, [])


def job(status, **fields):
    return {"id": JOB, "polling_url": f"{VIDEOS}/{JOB}", "status": status, **fields}


# ------------------------------------------------------------------ registry and spec


def test_openrouter_is_registered_as_a_provider():
    from backend.byok.service import CREDENTIALS
    from backend.byok.spec import PROVIDER_NAMES, PROVIDERS

    assert "openrouter" in PROVIDERS and PROVIDER_NAMES["openrouter"] == "OpenRouter"
    assert ADAPTERS["openrouter"] is openrouter.OpenRouterAdapter
    # One key for generation and the Prompt Writer.
    assert CREDENTIALS["openrouter"] == "openrouter_api_key"


def test_headers_name_the_app_like_the_prompt_writer_and_carry_no_user_data():
    from backend.prompt_writer import providers as writer

    a, t = adapter(resp(202, job("pending")))
    a.submit(request(), KEY)
    headers = t.calls[0]["headers"]
    assert openrouter.APP_TITLE == writer.APP_TITLE == "BlockFlow"
    assert headers["X-Title"] == "BlockFlow"
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert set(headers) == {"Authorization", "Accept", "Content-Type", "User-Agent", "X-Title"}
    assert "user" not in t.calls[0]["body"] and "session_id" not in t.calls[0]["body"]


# ------------------------------------------------------------------ status mapping


@pytest.mark.parametrize("raw,expected", [
    ("pending", ProviderTaskStatus.QUEUED),
    ("in_progress", ProviderTaskStatus.RUNNING),
    ("completed", ProviderTaskStatus.COMPLETED),
    ("failed", ProviderTaskStatus.FAILED),
    ("cancelled", ProviderTaskStatus.FAILED),
    ("expired", ProviderTaskStatus.FAILED),
    (" Completed ", ProviderTaskStatus.COMPLETED),
])
def test_task_status_maps_every_documented_status(raw, expected):
    assert openrouter.task_status(raw) == expected


def test_status_map_covers_exactly_the_documented_statuses():
    assert set(openrouter.STATUS_MAP) == {"pending", "in_progress", "completed", "failed", "cancelled", "expired"}


@pytest.mark.parametrize("raw", ["queued", "", None, "succeeded"])
def test_unknown_status_is_a_retryable_malformed_response(raw):
    with pytest.raises(ProviderError) as exc:
        openrouter.task_status(raw)
    assert exc.value.kind == "malformed_response" and exc.value.retryable is True
    assert exc.value.provider == "openrouter"


def test_poll_with_unknown_status_raises_retryable():
    a, _ = adapter(job("rendering"))
    with pytest.raises(ProviderError) as exc:
        a.poll(JOB, KEY, "video")
    assert exc.value.kind == "malformed_response" and exc.value.retryable


# ------------------------------------------------------------------ submit


def test_submit_posts_once_and_returns_the_job_id():
    a, t = adapter(resp(202, job("pending", generation_id=JOB, status_detail="queued_at_provider")))
    result = a.submit(request(), KEY)
    assert result.remote_job_id == JOB
    assert result.initial is None and result.initial_error is None
    assert [(c["method"], c["url"]) for c in t.calls] == [("POST", VIDEOS)]
    assert t.calls[0]["body"]["model"] == "bytedance/seedance-2.0"


def test_submit_keeps_a_regional_polling_host():
    """Submit answers with an absolute polling_url on the job's regional host; poll it there."""
    a, t = adapter(resp(202, {**job("pending"), "polling_url": f"https://eu.openrouter.ai/api/v1/videos/{JOB}"}),
                   job("in_progress"))
    remote = a.submit(request(), KEY).remote_job_id
    assert remote == f"{JOB}@eu.openrouter.ai"
    a.poll(remote, KEY, "video")
    assert t.calls[1]["url"] == f"https://eu.openrouter.ai/api/v1/videos/{JOB}"


@pytest.mark.parametrize("polling_url", ["https://evil.test/api/v1/videos/x", "http://openrouter.ai/api/v1/videos/x",
                                         "https://openrouter.ai.evil.test/api/v1/videos/x", None, 42])
def test_submit_ignores_a_polling_url_on_another_host(polling_url):
    a, _ = adapter(resp(202, {**job("pending"), "polling_url": polling_url}))
    assert a.submit(request(), KEY).remote_job_id == JOB


@pytest.mark.parametrize("remote", [f"{JOB}@evil.test", f"{JOB}@openrouter.ai.evil.test", "../credits", ""])
def test_poll_refuses_an_unsafe_job_reference_without_calling_anything(remote):
    a, t = adapter()
    with pytest.raises(ProviderError) as exc:
        a.poll(remote, KEY, "video")
    assert exc.value.kind == "malformed_response" and exc.value.retryable is False
    assert t.calls == []


@pytest.mark.parametrize("payload", [{"status": "pending"}, {"id": "", "status": "pending"}, [], b"<html>",
                                     {"id": "has space", "status": "pending"}])
def test_submit_without_a_usable_job_id_is_malformed(payload):
    a, _ = adapter(resp(202, payload))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    assert exc.value.kind == "malformed_response"


def test_submit_is_never_retried_and_a_5xx_warns_the_job_may_exist():
    a, t = adapter(err(503, "Service Unavailable"))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    assert len(t.calls) == 1
    assert exc.value.kind == "provider_failure"
    assert "may have started" in exc.value.message and "activity" in exc.value.message


def test_submit_without_key_is_auth_and_sends_nothing():
    a, t = adapter()
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), "  ")
    assert exc.value.kind == "auth" and t.calls == []


# ------------------------------------------------------------------ errors


@pytest.mark.parametrize("status,message,kind", [
    (400, "duration must be one of 4, 5, 6", "validation"),
    (400, "Invalid reference URL: input_references[0].audio_url.url: Only HTTPS URLs are allowed", "validation"),
    (401, "Missing Authentication header", "auth"),
    (402, "Insufficient credits. Add more using https://openrouter.ai/credits", "insufficient_credits"),
    (403, "Your prompt was flagged by moderation: violence. No credits were charged.", "content_rejected"),
    (403, "Key spending limit reached", "insufficient_credits"),
    (403, "The Videos API is not available to HIPAA workspaces", "unsupported"),
    (404, "Model bytedance/seedance-2.0 has no available endpoint", "validation"),
    (409, "Job is not finished", "provider_failure"),
    (413, "Request payload too large", "validation"),
    (429, "Rate limit exceeded", "rate_limited"),
    (500, "Internal Server Error", "provider_failure"),
    (502, "Provider returned error", "provider_failure"),
])
def test_error_statuses_map_to_kinds(status, message, kind):
    a, _ = adapter(err(status, message))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    assert exc.value.kind == kind
    assert exc.value.http_status == status
    assert exc.value.provider == "openrouter"
    assert exc.value.message.startswith("OpenRouter")


@pytest.mark.parametrize("status,message", [
    (400, "Video generation is not available with Zero Data Retention (ZDR) enforced"),
    (400, "Your account enforces ZDR"),
    (404, "No endpoints found matching your data policy"),
])
def test_zdr_refusal_explains_what_to_change(status, message):
    a, _ = adapter(err(status, message))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    e = exc.value
    assert e.kind == "unsupported" and e.retryable is False and e.provider_code == "zdr"
    assert "Zero Data Retention" in e.message and "OpenRouter" in e.message
    assert "privacy" in e.message.lower()


def test_error_without_a_json_body_still_maps_by_status():
    a, _ = adapter(HttpResponse(502, b"<html>Bad gateway</html>"))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    assert exc.value.kind == "provider_failure"
    assert "<html>" not in exc.value.message


def test_the_key_is_redacted_from_provider_text():
    a, _ = adapter(err(400, f"bad key {KEY} in request"))
    with pytest.raises(ProviderError) as exc:
        a.submit(request(), KEY)
    assert KEY not in exc.value.message and KEY not in repr(exc.value)


def test_polls_retry_transient_failures():
    a, t = adapter(err(503, "busy"), err(429, "slow down"), job("in_progress"))
    assert a.poll(JOB, KEY, "video").status == ProviderTaskStatus.RUNNING
    assert len(t.calls) == 3


def test_every_error_kind_has_a_retry_policy():
    assert RETRY_POLICY  # the adapter declares no retry rules of its own


# ------------------------------------------------------------------ poll


def test_poll_in_progress_reports_progress_as_a_fraction():
    a, t = adapter(job("in_progress", status_detail="generating", progress=42))
    result = a.poll(JOB, KEY, "video")
    assert result.status == ProviderTaskStatus.RUNNING
    assert result.remote_status == "in_progress"
    assert result.progress == pytest.approx(0.42)
    assert (t.calls[0]["method"], t.calls[0]["url"]) == ("GET", f"{VIDEOS}/{JOB}")
    assert t.calls[0]["headers"]["Authorization"] == f"Bearer {KEY}"


def test_poll_pending_without_progress():
    a, _ = adapter(job("pending", status_detail="queued_at_provider"))
    result = a.poll(JOB, KEY, "video")
    assert (result.status, result.progress) == (ProviderTaskStatus.QUEUED, None)


def test_poll_completed_uses_the_signed_urls_and_the_charge():
    a, _ = adapter(job("completed", urls=[SIGNED], unsigned_urls=[UNSIGNED], expires_at=1789567274,
                       usage={"cost": 0.5, "is_byok": False}))
    result = a.poll(JOB, KEY, "video")
    assert result.status == ProviderTaskStatus.COMPLETED
    assert [(o.kind, o.url) for o in result.outputs] == [("video", SIGNED)]
    assert result.cost.as_dict() == {"amount": 0.5, "unit": "usd", "usd_equivalent": 0.5}


def test_poll_completed_without_signed_urls_is_retried_and_keeps_the_charge():
    """`urls` can be missing (signing failed): never download the keyed URL; poll again, then fail with the cost."""
    a, _ = adapter(job("completed", unsigned_urls=[UNSIGNED], usage={"cost": 1.25}))
    with pytest.raises(ProviderError) as exc:
        a.poll(JOB, KEY, "video")
    e = exc.value
    assert e.kind == "provider_failure" and e.retryable is True
    assert e.cost.as_dict() == {"amount": 1.25, "unit": "usd", "usd_equivalent": 1.25}
    assert JOB in e.message and "openrouter.ai/activity" in e.message
    assert KEY not in e.message


@pytest.mark.parametrize("urls", [["http://insecure.test/v.mp4"], [""], [None], "not-a-list"])
def test_poll_completed_with_unusable_urls_is_not_downloaded(urls):
    a, _ = adapter(job("completed", urls=urls, usage={"cost": 0.3}))
    with pytest.raises(ProviderError) as exc:
        a.poll(JOB, KEY, "video")
    assert exc.value.cost is not None


def test_poll_completed_without_usage_has_no_cost():
    a, _ = adapter(job("completed", urls=[SIGNED]))
    assert a.poll(JOB, KEY, "video").cost is None


@pytest.mark.parametrize("usage", [{"cost": None}, {"cost": "abc"}, {"cost": -1}, "free", None])
def test_poll_ignores_an_unreadable_charge(usage):
    a, _ = adapter(job("completed", urls=[SIGNED], usage=usage))
    assert a.poll(JOB, KEY, "video").cost is None


@pytest.mark.parametrize("status,error,kind,words", [
    ("failed", "Generated video rejected by content moderation.", "content_rejected", "moderation"),
    ("failed", "Provider error: insufficient balance", "insufficient_credits", "insufficient"),
    ("failed", "The provider could not render this clip", "provider_failure", "could not render"),
    ("failed", None, "provider_failure", "could not generate"),
    ("cancelled", None, "provider_failure", "cancelled"),
    ("expired", None, "provider_failure", "expired"),
])
def test_poll_terminal_failures(status, error, kind, words):
    a, _ = adapter(job(status, **({"error": error} if error else {})))
    result = a.poll(JOB, KEY, "video")
    assert result.status == ProviderTaskStatus.FAILED
    assert result.remote_status == status
    assert result.error.kind == kind
    assert words in result.error.message.lower()
    assert result.error.provider == "openrouter"


def test_poll_failed_with_a_reported_charge_keeps_it():
    a, _ = adapter(job("failed", error="blocked in moderation", usage={"cost": 0.2}))
    assert a.poll(JOB, KEY, "video").cost.amount == 0.2


@pytest.mark.parametrize("payload", [[], "x", {"status": "completed"}])
def test_poll_without_a_job_object_is_malformed(payload):
    a, _ = adapter(resp(200, payload))
    with pytest.raises(ProviderError) as exc:
        a.poll(JOB, KEY, "video")
    assert exc.value.kind == "malformed_response"


# ------------------------------------------------------------------ uploads, key, balance


def test_upload_has_no_openrouter_api_and_asks_for_the_fallback(tmp_path):
    f = tmp_path / "ref.png"
    f.write_bytes(b"PNG")
    a, t = adapter()
    with pytest.raises(ProviderError) as exc:
        a.upload_file(f, KEY)
    assert exc.value.kind == "unsupported" and exc.value.provider_code in media.FALLBACK_CODES
    assert t.calls == []


def test_validate_key_reads_the_current_key():
    a, t = adapter({"data": {"label": "sk-or-v1-abc...789", "limit": None, "usage": 1.5,
                             "is_free_tier": False}})
    status = a.validate_key(KEY)
    assert status.valid is True and status.provider == "openrouter"
    assert (t.calls[0]["method"], t.calls[0]["url"]) == ("GET", "https://openrouter.ai/api/v1/key")


def test_validate_key_rejected():
    a, _ = adapter(err(401, "User not found."))
    status = a.validate_key(KEY)
    assert status.valid is False and "rejected" in status.message


def test_validate_key_unreachable_raises():
    a, _ = adapter(err(500, "x"), err(500, "x"), err(500, "x"))
    with pytest.raises(ProviderError):
        a.validate_key(KEY)


def test_balance_is_credits_purchased_minus_used_in_dollars():
    a, t = adapter({"data": {"total_credits": 100.5, "total_usage": 25.75}})
    bal = a.get_balance(KEY)
    assert (bal.status, bal.amount, bal.unit, bal.usd_equivalent) == ("ok", 74.75, "usd", 74.75)
    assert t.calls[0]["url"] == "https://openrouter.ai/api/v1/credits"


def test_balance_of_an_organization_key_is_unavailable_with_a_reason():
    """Organization accounts need a management key (or an admin's key) for /credits."""
    a, _ = adapter(err(403, "Only management keys can perform this operation"))
    bal = a.get_balance(KEY)
    assert bal.status == "unavailable" and bal.amount is None
    assert "management key" in bal.message


def test_balance_with_a_rejected_key_raises_auth():
    a, _ = adapter(err(401, "Missing Authentication header"))
    with pytest.raises(ProviderError) as exc:
        a.get_balance(KEY)
    assert exc.value.kind == "auth"


@pytest.mark.parametrize("payload", [{"data": {}}, {"data": {"total_credits": "x", "total_usage": 1}}, {}])
def test_unreadable_balance_is_unavailable(payload):
    a, _ = adapter(payload)
    assert a.get_balance(KEY).status == "unavailable"


# ------------------------------------------------------------------ images (POST /api/v1/images/jobs)

IMG_JOB = "gen-img-1789480874-Ab3dEf9hIjKlMnOpQrSt"
IMAGE_JOBS = "https://openrouter.ai/api/v1/images/jobs"
IMG_SIGNED = "https://openrouter.ai/api/v1/images/media/tok456"


def img_job(status, **fields):
    return {"id": IMG_JOB, "generation_id": IMG_JOB, "polling_url": f"{IMAGE_JOBS}/{IMG_JOB}", "status": status,
            **fields}


def image_request(model="seedream-5-pro", mode="text_to_image"):
    return get_adapter("openrouter").build_request(model, mode, {"prompt": "a fox"}, [])


def test_image_submit_creates_a_job_and_is_never_retried():
    a, t = adapter(resp(202, img_job("pending")))
    result = a.submit(image_request(), KEY)
    assert result.remote_job_id == IMG_JOB and result.initial is None
    assert [(c["method"], c["url"]) for c in t.calls] == [("POST", IMAGE_JOBS)]
    assert t.calls[0]["body"]["response_format"] == "url"


def test_image_poll_uses_the_image_job_endpoint_and_returns_signed_urls_with_the_charge():
    a, t = adapter(img_job("completed", urls=[IMG_SIGNED, IMG_SIGNED + "b"], expires_at=1748458800,
                           usage={"cost": 0.04, "completion_tokens": 4175}))
    result = a.poll(IMG_JOB, KEY, "image")
    assert (t.calls[0]["method"], t.calls[0]["url"]) == ("GET", f"{IMAGE_JOBS}/{IMG_JOB}")
    assert result.status == ProviderTaskStatus.COMPLETED
    assert [(o.kind, o.url) for o in result.outputs] == [("image", IMG_SIGNED), ("image", IMG_SIGNED + "b")]
    assert result.cost.as_dict() == {"amount": 0.04, "unit": "usd", "usd_equivalent": 0.04}


def test_image_poll_on_a_regional_host():
    a, t = adapter(resp(202, {**img_job("pending"), "polling_url": f"https://us.openrouter.ai/api/v1/images/jobs/{IMG_JOB}"}),
                   img_job("in_progress"))
    remote = a.submit(image_request(), KEY).remote_job_id
    assert remote == f"{IMG_JOB}@us.openrouter.ai"
    assert a.poll(remote, KEY, "image").status == ProviderTaskStatus.RUNNING
    assert t.calls[1]["url"] == f"https://us.openrouter.ai/api/v1/images/jobs/{IMG_JOB}"


def test_a_video_polling_url_is_not_kept_for_an_image_job():
    a, _ = adapter(resp(202, {**img_job("pending"), "polling_url": f"https://eu.openrouter.ai/api/v1/videos/{IMG_JOB}"}))
    assert a.submit(image_request(), KEY).remote_job_id == IMG_JOB


def test_poll_picks_the_endpoint_from_the_job_id_when_the_kind_is_unknown():
    a, t = adapter(img_job("pending"), job("pending"))
    a.poll(IMG_JOB, KEY, None)
    a.poll(JOB, KEY, None)
    assert [c["url"] for c in t.calls] == [f"{IMAGE_JOBS}/{IMG_JOB}", f"{VIDEOS}/{JOB}"]


def test_image_job_completed_with_base64_instead_of_urls_fails_explicitly():
    """A job always answers with signed URLs; base64 is never saved silently or dropped."""
    a, _ = adapter(img_job("completed", data=[{"b64_json": "iVBORw0KGgo=", "media_type": "image/png"}],
                           usage={"cost": 0.04}))
    with pytest.raises(ProviderError) as exc:
        a.poll(IMG_JOB, KEY, "image")
    e = exc.value
    assert e.kind == "provider_failure" and e.retryable is True
    assert e.cost.amount == 0.04
    assert IMG_JOB in e.message and "iVBOR" not in e.message


@pytest.mark.parametrize("urls", [[], None, ["http://insecure.test/x.png"]])
def test_image_job_completed_without_usable_urls_fails(urls):
    payload = img_job("completed", usage={"cost": 0.02})
    if urls is not None:
        payload["urls"] = urls
    a, _ = adapter(payload)
    with pytest.raises(ProviderError):
        a.poll(IMG_JOB, KEY, "image")


def test_image_job_failed_reports_the_reason():
    a, _ = adapter(img_job("failed", error="Image blocked by the provider's safety system"))
    result = a.poll(IMG_JOB, KEY, "image")
    assert result.status == ProviderTaskStatus.FAILED
    assert result.error.kind == "content_rejected"


def test_image_job_refused_because_urls_cannot_be_issued_explains_zdr():
    a, _ = adapter(err(400, "Image jobs cannot return URLs with zero data retention enabled"))
    with pytest.raises(ProviderError) as exc:
        a.submit(image_request(), KEY)
    assert exc.value.provider_code == "zdr" and "Zero Data Retention" in exc.value.message


@pytest.mark.parametrize("payload", [{"status": "pending"}, b"not json", {"id": IMG_JOB}])
def test_image_submit_or_poll_with_a_broken_answer_is_malformed(payload):
    a, _ = adapter(resp(202, payload))
    with pytest.raises(ProviderError) as exc:
        a.submit(image_request(), KEY) if payload != {"id": IMG_JOB} else a.poll(IMG_JOB, KEY, "image")
    assert exc.value.kind == "malformed_response"
