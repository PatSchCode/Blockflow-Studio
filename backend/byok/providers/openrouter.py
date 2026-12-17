"""OpenRouter adapter: the asynchronous video and image job APIs.

``POST /api/v1/videos`` answers ``202`` with a job id and an absolute
``polling_url`` on the job's regional host; ``GET /api/v1/videos/{jobId}``
reports the status. A completed job lists signed ``urls`` that need no key
(each one redirects to the stored video), so the generation service's
ordinary download takes them; the keyed ``unsigned_urls`` are never used.
Images use the job API too (``POST /api/v1/images/jobs``, then
``GET /api/v1/images/jobs/{jobId}``), which always answers with signed URLs,
so no base64 is ever handled. Errors use
``{"error": {"code", "message", "metadata"}}``.

Source: openrouter.ai/docs/api_reference/videos and the API reference pages
for videos, credits and key, read 2026-12-17. Capabilities per model are in
``catalog_openrouter.py``; gaps are listed in its ``UNVERIFIED``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from backend.byok.catalog_openrouter import GENERATE_TASK_MODELS
from backend.byok.errors import (
    ErrorInfo,
    ProviderError,
    classify,
    mentions_content_rejection,
    mentions_insufficient_credits,
    provider_message,
    redact,
    with_hint,
)
from backend.byok.http import NO_RETRY, USER_AGENT, json_body, lenient_json, parse_json, send, with_retry
from backend.byok.ledger import get_model
from backend.byok.providers.base import (
    Balance,
    Cost,
    KeyStatus,
    PollResult,
    Prepared,
    ProviderAdapter,
    ProviderRequest,
    SubmitResult,
    finite_number,
    output_kind_for,
    unique_outputs,
    unknown_status_error,
)
from backend.byok.spec import IMAGE_MODES, VIDEO_MODES, Reference
from backend.statuses import ProviderTaskStatus

API_HOST = "openrouter.ai"
# The hosts a job may be polled on (the docs' regional origins). Nothing else
# ever receives the key.
API_HOSTS = frozenset({"openrouter.ai", "eu.openrouter.ai", "us.openrouter.ai"})
VIDEOS_PATH = "/api/v1/videos"
VIDEOS_URL = f"https://{API_HOST}{VIDEOS_PATH}"
IMAGE_JOBS_PATH = "/api/v1/images/jobs"
IMAGE_JOBS_URL = f"https://{API_HOST}{IMAGE_JOBS_PATH}"
_IMAGE_JOB_PREFIX = "gen-img-"
CREDITS_URL = f"https://{API_HOST}/api/v1/credits"
KEY_URL = f"https://{API_HOST}/api/v1/key"
ACTIVITY_URL = "https://openrouter.ai/activity"

# The app's name for OpenRouter's app attribution, as the Prompt Writer sends
# it (backend/prompt_writer/providers.py; a test keeps both equal). No
# HTTP-Referer, user id or session id is sent.
APP_TITLE = "BlockFlow"

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")

# Every documented job status (Video Generation API, "Job lifecycle and statuses").
_Q, _R, _C, _F = (ProviderTaskStatus.QUEUED, ProviderTaskStatus.RUNNING, ProviderTaskStatus.COMPLETED,
                  ProviderTaskStatus.FAILED)
STATUS_MAP: Mapping[str, ProviderTaskStatus] = {
    "pending": _Q, "in_progress": _R, "completed": _C,
    "failed": _F, "cancelled": _F, "expired": _F,
}

_ZDR_WORDS = ("zdr", "zero data retention", "data retention", "data policy", "data policies")
_LIMIT_WORDS = ("limit", "budget", "guardrail")


def task_status(raw: Any) -> ProviderTaskStatus:
    """The one place a raw OpenRouter job status is decided. An unknown status
    is a retryable ``malformed_response`` naming it."""
    status = STATUS_MAP.get(str(raw or "").strip().lower())
    if status is None:
        raise unknown_status_error("openrouter", "OpenRouter", raw or "")
    return status


def _usd_cost(usage: Any) -> Cost | None:
    """``usage.cost`` (US dollars) as a Cost; None when absent or unreadable."""
    amount = finite_number(usage.get("cost")) if isinstance(usage, Mapping) else None
    if amount is None or amount < 0:
        return None
    return Cost(amount, "usd", amount)


def _mentions_zdr(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in _ZDR_WORDS)


# ------------------------------------------------------------------ request bodies


def _part(kind: str, url: str) -> dict[str, Any]:
    field = f"{kind}_url"
    return {"type": field, field: {"url": url}}


def _video_body(prep: Prepared) -> dict[str, Any]:
    p, spec = prep.params, prep.spec
    model = spec.ids.model
    body: dict[str, Any] = {"model": model}
    if p["prompt"] is not None:
        body["prompt"] = p["prompt"]
    for key in ("duration", "resolution", "aspect_ratio"):
        if p[key] is not None:
            body[key] = p[key]
    for key in ("generate_audio", "seed"):
        value = p["settings"].get(key)
        if value is not None:
            body[key] = value
    if spec.mode == "image_to_video":
        body["frame_images"] = [{**_part("image", r.url), "frame_type": r.role}
                                for r in prep.refs if r.role in ("first_frame", "last_frame")]
    elif spec.mode == "omni_reference_to_video":
        body["input_references"] = [_part(r.kind, r.url) for r in prep.refs if r.role == "reference"]
        if model in GENERATE_TASK_MODELS:
            body["task"] = "generate"
    return body


def _image_body(prep: Prepared) -> dict[str, Any]:
    p = prep.params
    body: dict[str, Any] = {"model": prep.spec.ids.model}
    if p["prompt"] is not None:
        body["prompt"] = p["prompt"]
    for key in ("resolution", "aspect_ratio"):
        if p[key] is not None:
            body[key] = p[key]
    for key in ("output_format", "background", "seed"):
        value = p["settings"].get(key)
        if value is not None:
            body[key] = value
    if prep.spec.mode == "image_to_image":
        body["input_references"] = [_part("image", r.url) for r in prep.refs if r.kind == "image"]
    # Jobs always answer with signed URLs; sent so the intent is explicit.
    body["response_format"] = "url"
    return body


def _jobs_path(url: str) -> str:
    return IMAGE_JOBS_PATH if urlsplit(url).path.startswith(IMAGE_JOBS_PATH) else VIDEOS_PATH


class OpenRouterAdapter(ProviderAdapter):
    name = "openrouter"

    # -- pure ------------------------------------------------------------------

    def build_request(self, model_id: str, mode: str, params: Mapping[str, Any] | None,
                      references: Sequence[Reference | Mapping[str, Any]] | None) -> ProviderRequest:
        prep = self.prepare(model_id, mode, params, references)
        if mode in VIDEO_MODES:
            url, body = VIDEOS_URL, _video_body(prep)
        elif mode in IMAGE_MODES:
            url, body = IMAGE_JOBS_URL, _image_body(prep)
        else:
            raise ProviderError("unsupported", f"OpenRouter has no request mapping for {mode}.", provider=self.name,
                                retryable=False)
        return ProviderRequest(
            provider=self.name, model_id=model_id, mode=mode, method="POST", url=url,
            headers=(("Content-Type", "application/json"), ("Accept", "application/json"),
                     ("User-Agent", USER_AGENT)),
            body=body, output_kind=get_model(model_id).output, warnings=prep.warnings,
        )

    # -- helpers -----------------------------------------------------------------

    def _headers(self, api_key: str, with_body: bool) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json", "User-Agent": USER_AGENT,
                   "X-Title": APP_TITLE}
        if with_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _error(self, status: int, data: Any, api_key: str) -> ProviderError:
        error = data.get("error") if isinstance(data, Mapping) else None
        detail = error.get("message") if isinstance(error, Mapping) else None
        detail = redact(detail if isinstance(detail, str) else "", api_key).strip()
        if status in (400, 404) and detail and _mentions_zdr(detail):
            message, _ = provider_message(self.display_name, detail, "OpenRouter refused the request.")
            return ProviderError(
                "unsupported",
                with_hint(message, "OpenRouter does not run video generation with Zero Data Retention (ZDR). "
                                   "Turn off ZDR enforcement for this key or account in OpenRouter's privacy "
                                   "settings, then run again."),
                provider=self.name, retryable=False, http_status=status, provider_code="zdr")
        if status == 403 and detail:
            lowered = detail.lower()
            if mentions_content_rejection(detail) or "flagged" in lowered:
                kind = "content_rejected"
            elif any(word in lowered for word in _LIMIT_WORDS):
                kind = "insufficient_credits"
            elif "hipaa" in lowered:
                kind = "unsupported"
            else:
                kind = None
            if kind:
                message, _ = provider_message(self.display_name, detail, "OpenRouter refused the request.")
                return ProviderError(kind, message, provider=self.name, retryable=False, http_status=status,
                                     provider_code=status)
        return classify(self.name, self.display_name, status, detail, api_key=api_key, http_status=status)

    def _call(self, method: str, url: str, api_key: str, payload: Mapping[str, Any] | None = None,
              timeout: float = 30.0) -> Any:
        body = json_body(payload) if payload is not None else None
        resp = send(self.transport, method, url, self._headers(api_key, body is not None), body, timeout=timeout,
                    provider=self.name, api_key=api_key)
        if resp.status not in (200, 202):
            raise self._error(resp.status, lenient_json(resp), api_key)
        return parse_json(resp, self.name, self.display_name, api_key)

    def _malformed(self, message: str, retryable: bool = False, cost: Cost | None = None) -> ProviderError:
        return ProviderError("malformed_response", message, provider=self.name, retryable=retryable, cost=cost)

    def _job_url(self, remote_job_id: str, expected_kind: str | None) -> str:
        job_id, _, host = str(remote_job_id).partition("@")
        host = host or API_HOST
        if host not in API_HOSTS or not _JOB_ID_RE.match(job_id):
            raise self._malformed("BlockFlow cannot poll this OpenRouter job: its id or host is not one "
                                  "OpenRouter uses.")
        if expected_kind is None:
            path = IMAGE_JOBS_PATH if job_id.startswith(_IMAGE_JOB_PREFIX) else VIDEOS_PATH
        else:
            path = IMAGE_JOBS_PATH if expected_kind == "image" else VIDEOS_PATH
        return f"https://{host}{path}/{quote(job_id, safe='')}"

    @staticmethod
    def _remote_job_id(job_id: str, polling_url: Any, jobs_path: str) -> str:
        """The job id, plus ``@host`` when the polling URL is on a regional host."""
        if not isinstance(polling_url, str):
            return job_id
        parts = urlsplit(polling_url)
        host = (parts.hostname or "").lower()
        if (parts.scheme == "https" and host in API_HOSTS and host != API_HOST
                and parts.path == f"{jobs_path}/{job_id}"):
            return f"{job_id}@{host}"
        return job_id

    # -- network -------------------------------------------------------------------

    def submit(self, request: ProviderRequest, api_key: str) -> SubmitResult:
        key = self._require_key(api_key)
        try:
            # Never retried: a second submit is a second paid job.
            data = with_retry(lambda: self._call("POST", request.url, key, request.body, self.submit_timeout_s),
                              NO_RETRY)
        except ProviderError as err:
            if err.kind == "provider_failure" and (err.http_status or 0) >= 500:
                err.message = with_hint(err.message, "The job may have started anyway: check your OpenRouter "
                                                     f"activity ({ACTIVITY_URL}) before running again.")
                err.args = (err.message,)
            raise
        job_id = data.get("id") if isinstance(data, Mapping) else None
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            raise self._malformed("OpenRouter accepted the request but returned no job id.")
        return SubmitResult(self._remote_job_id(job_id, data.get("polling_url"), _jobs_path(request.url)))

    def poll(self, remote_job_id: str, api_key: str, expected_kind: str | None = None) -> PollResult:
        key = self._require_key(api_key)
        url = self._job_url(remote_job_id, expected_kind)
        data = with_retry(lambda: self._call("GET", url, key, timeout=self.poll_timeout_s), self.retry)
        if not isinstance(data, Mapping) or "status" not in data or not isinstance(data.get("id"), str):
            raise self._malformed("OpenRouter returned a job without an id or status.")
        raw = str(data.get("status") or "").strip().lower()
        status = task_status(raw)
        cost = _usd_cost(data.get("usage"))
        if status == ProviderTaskStatus.FAILED:
            return PollResult(status, raw, None, (), self._failure(raw, data.get("error"), key), cost=cost)
        if status != ProviderTaskStatus.COMPLETED:
            progress = finite_number(data.get("progress"))
            progress = min(1.0, max(0.0, progress / 100.0)) if progress is not None else None
            return PollResult(status, raw, progress)
        urls = data.get("urls")
        signed = [u for u in urls if isinstance(u, str) and u.lower().startswith("https://")] \
            if isinstance(urls, list) else []
        outputs = unique_outputs([(output_kind_for(u, expected_kind), u) for u in signed])
        if not outputs:
            # Finished and billed, but no signed link came back (only keyed links,
            # or base64 data). Poll again (the signed copy may appear); the job
            # keeps the charge if it never does. Nothing is saved silently.
            job_id = str(remote_job_id).partition("@")[0]
            inline = " It sent the result as inline data, which BlockFlow does not save." \
                if isinstance(data.get("data"), list) and data.get("data") else ""
            raise ProviderError(
                "provider_failure",
                f"OpenRouter finished job {job_id} but returned no download link that works without the API key, "
                f"and BlockFlow does not send the key to download.{inline} Download it from {ACTIVITY_URL}.",
                provider=self.name, retryable=True, cost=cost)
        return PollResult(status, raw, 1.0, outputs, cost=cost)

    def _failure(self, raw: str, text: Any, key: str) -> ErrorInfo:
        detail = redact(text if isinstance(text, str) else "", key).strip()
        if detail and mentions_content_rejection(detail):
            kind, generic = "content_rejected", "OpenRouter rejected the content of this request."
        elif detail and mentions_insufficient_credits(detail):
            kind, generic = "insufficient_credits", "Your OpenRouter account does not have enough credits."
        elif raw == "cancelled":
            kind, generic = "provider_failure", "OpenRouter cancelled the job before it finished."
        elif raw == "expired":
            kind, generic = "provider_failure", "The job expired at OpenRouter before it finished."
        else:
            kind, generic = "provider_failure", "OpenRouter could not generate this result."
        message, _ = provider_message(self.display_name, detail, generic, key)
        return ErrorInfo(kind, message, False, None, raw, self.name)

    def upload_file(self, path: Path, api_key: str) -> str:
        """OpenRouter has no upload: the service falls back to the app's
        temporary public link when the user allows it (Settings, Files &
        history), and otherwise refuses with that hint."""
        raise ProviderError("unsupported", "OpenRouter has no file upload; it fetches references from public "
                            "https links.", provider=self.name, retryable=False, provider_code="no_upload_api")

    def validate_key(self, api_key: str) -> KeyStatus:
        key = self._require_key(api_key)
        try:
            data = with_retry(lambda: self._call("GET", KEY_URL, key, timeout=self.poll_timeout_s), self.retry)
        except ProviderError as err:
            if err.kind == "auth":
                return KeyStatus(self.name, False, "OpenRouter rejected this API key.")
            raise
        if not isinstance(data, Mapping) or not isinstance(data.get("data"), Mapping):
            raise self._malformed("OpenRouter answered the key check without key details.")
        return KeyStatus(self.name, True, "OpenRouter API key is valid.")

    def get_balance(self, api_key: str) -> Balance:
        """``GET /api/v1/credits``: credits purchased minus credits used, in US
        dollars. An organization account answers 403 to an ordinary key."""
        key = self._require_key(api_key)
        try:
            data = self._call("GET", CREDITS_URL, key, timeout=self.balance_timeout_s)
        except ProviderError as err:
            if err.http_status == 403:
                return Balance(self.name, "unavailable",
                               message="OpenRouter shows an organization's credits only to a management key or "
                                       "an organization admin's key.")
            raise
        info = data.get("data") if isinstance(data, Mapping) else None
        total = finite_number(info.get("total_credits")) if isinstance(info, Mapping) else None
        used = finite_number(info.get("total_usage")) if isinstance(info, Mapping) else None
        if total is None or used is None:
            return Balance(self.name, "unavailable", message="OpenRouter answered without a readable credit balance.")
        remaining = round(total - used, 6)
        return Balance(self.name, "ok", remaining, "usd", remaining, "USD")
