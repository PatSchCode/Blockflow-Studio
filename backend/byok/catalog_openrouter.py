"""OpenRouter offerings for models already in the catalog (``catalog.py``).

Kept in its own file so updates from the upstream repository merge cleanly:
``catalog.py`` only calls :func:`with_openrouter` and appends
:data:`UNVERIFIED` / :data:`UNSUPPORTED_FEATURES`.

Source: ``GET https://openrouter.ai/api/v1/videos/models`` and the Video
Generation API reference (openrouter.ai/docs/api_reference/videos), both read
2026-12-17. Only what OpenRouter lists for a model is offered: its
resolutions, aspect ratios, durations, frame roles (``supported_frame_images``),
reference kinds (``input_modalities``), ``generate_audio`` and ``seed``. What
OpenRouter leaves open is taken from the same model's limits on Kie and listed
in ``UNVERIFIED``.
"""

from __future__ import annotations

from dataclasses import replace

from backend.byok.spec import (
    ChoiceSpec,
    DurationSpec,
    FrameSpec,
    MediaLimit,
    ModelEntry,
    ModeSpec,
    PromptSpec,
    ProviderModelId,
    ProviderOffering,
    SettingSpec,
    Unverified,
)

PROVIDER = "openrouter"
NOT_ON_OPENROUTER = "Not offered by OpenRouter"

_GENERATE_AUDIO = SettingSpec("generate_audio", "bool", "Generate audio", True,
                              description="Generate audio with the video. Off asks for a silent video.")
_SEED = SettingSpec("seed", "int", "Seed", None, minimum=0, maximum=2147483647,
                    description="Leave empty for a random seed.")

_SD2_ASPECTS = ("1:1", "3:4", "9:16", "4:3", "16:9", "21:9", "9:21")
_SIX_ASPECTS = ("16:9", "4:3", "1:1", "3:4", "9:16", "21:9")


def _video(model: str, *, resolutions: tuple[str, ...], default_res: str, aspects: tuple[str, ...],
           duration: DurationSpec, refs: tuple[MediaLimit, ...], max_total: int | None,
           audio_only: bool, omni_rules: tuple[str, ...] = (), omni_notes: tuple[str, ...] = ()) -> ProviderOffering:
    common = dict(ids=ProviderModelId(model), prompt=PromptSpec("required"), duration=duration,
                  resolutions=ChoiceSpec(resolutions, default_res), settings=(_GENERATE_AUDIO, _SEED))
    return ProviderOffering(
        provider=PROVIDER,
        offered=True,
        modes=(
            ModeSpec(mode="text_to_video", supported=True, aspect_ratios=ChoiceSpec(aspects, "16:9"), **common),
            # No default aspect ratio: OpenRouter notes that some providers follow the first frame.
            ModeSpec(mode="image_to_video", supported=True, aspect_ratios=ChoiceSpec(aspects, None),
                     media=(MediaLimit("image", 2),),
                     frames=FrameSpec(first_frame_required=True, last_frame_allowed=True),
                     mixed_media_allowed=False, **common),
            ModeSpec(mode="omni_reference_to_video", supported=True, aspect_ratios=ChoiceSpec(aspects, "16:9"),
                     media=refs, max_total_references=max_total, min_total_references=1,
                     audio_only_allowed=audio_only, rules=omni_rules, notes=omni_notes, **common),
        ),
    )


def _refs(image: int, video: int, audio: int) -> tuple[MediaLimit, ...]:
    return (MediaLimit("image", image), MediaLimit("video", video), MediaLimit("audio", audio))


def _seedance(model: str, resolutions: tuple[str, ...]) -> ProviderOffering:
    return _video(model, resolutions=resolutions, default_res="720p", aspects=_SD2_ASPECTS,
                  duration=DurationSpec(4, 15, 5), refs=_refs(9, 3, 3), max_total=12, audio_only=False)


def _seedance_25() -> ProviderOffering:
    return _video("bytedance/seedance-2.5", resolutions=("480p", "720p", "1080p"), default_res="720p",
                  aspects=_SIX_ASPECTS, duration=DurationSpec(4, 30, 5, auto_value=-1), refs=_refs(30, 10, 10),
                  max_total=50, audio_only=False)


def _wan(model: str) -> ProviderOffering:
    return _video(model, resolutions=("480p", "720p", "1080p"), default_res="1080p", aspects=_SIX_ASPECTS,
                  duration=DurationSpec(2, 30, 5), refs=_refs(10, 5, 5), max_total=None, audio_only=True,
                  omni_rules=("wan_video_plus_output",))


def _happywan(model: str, resolutions: tuple[str, ...]) -> ProviderOffering:
    return _video(model, resolutions=resolutions, default_res="1080p", aspects=_SIX_ASPECTS,
                  duration=DurationSpec(2, 45, 5), refs=_refs(50, 10, 10), max_total=None, audio_only=True,
                  omni_notes=("Sent with task \"generate\", so reference videos are never edited or extended.",))


OFFERINGS: dict[str, ProviderOffering] = {
    "seedance-2": _seedance("bytedance/seedance-2.0", ("480p", "720p", "1080p", "4K")),
    "seedance-2-fast": _seedance("bytedance/seedance-2.0-fast", ("480p", "720p")),
    "seedance-2-mini": _seedance("bytedance/seedance-2.0-mini", ("480p", "720p")),
    "seedance-2.5": _seedance_25(),
    "wan-3.0": _wan("alibaba/wan-3.0"),
    "wan-3.0-prime": _wan("alibaba/wan-3.0-prime"),
    "happywan": _happywan("alibaba/happywan", ("480p", "720p", "1080p")),
    "happywan-prime": _happywan("alibaba/happywan-prime", ("480p", "720p", "1080p", "4K")),
}

#: Models whose OpenRouter omni request carries ``task: "generate"`` (they list
#: ``supported_tasks`` with edit and extend; "generate" keeps a reference video a reference).
GENERATE_TASK_MODELS = frozenset({"alibaba/happywan", "alibaba/happywan-prime"})


def _absent() -> ProviderOffering:
    return ProviderOffering(provider=PROVIDER, offered=False, reason=NOT_ON_OPENROUTER)


def with_openrouter(catalog: tuple[ModelEntry, ...]) -> tuple[ModelEntry, ...]:
    """``catalog`` with an OpenRouter offering on every model: the documented
    one from :data:`OFFERINGS`, or an absent one."""
    return tuple(replace(m, offerings=m.offerings + (OFFERINGS.get(m.id, _absent()),)) for m in catalog)


_VIDEO_MODELS = "seedance-2, seedance-2-fast, seedance-2-mini, seedance-2.5, wan-3.0, wan-3.0-prime, happywan, " \
                "happywan-prime"

UNSUPPORTED_FEATURES: tuple[dict[str, str], ...] = (
    {"id": "openrouter_provider_routing",
     "label": "OpenRouter provider routing and data policy (provider.order / only / ignore / zdr)"},
    {"id": "openrouter_passthrough_options",
     "label": "OpenRouter provider-specific options (provider.options: watermark, return_last_frame, "
              "output_format, dynamic_range, ...)"},
    {"id": "openrouter_previous_job", "label": "OpenRouter video continuation (previous_job_id) and task edit / extend"},
    {"id": "openrouter_size", "label": "OpenRouter exact video size (size: WIDTHxHEIGHT)"},
    {"id": "openrouter_keyed_download",
     "label": "Downloading OpenRouter outputs with the API key (unsigned_urls / the /content endpoint)"},
)

UNVERIFIED: tuple[Unverified, ...] = (
    Unverified(PROVIDER, _VIDEO_MODELS, "prompt mention syntax",
               "OpenRouter documents no way to refer to references in the prompt; the fallback form "
               "(Image1, Video1, Audio1) is used."),
    Unverified(PROVIDER, _VIDEO_MODELS, "reference limits",
               "OpenRouter lists which reference kinds a model takes but not how many, nor formats, sizes or "
               "durations. The counts are the same model's limits on Kie (Seedance 2: 9 images, 3 videos, "
               "3 audio, 12 in total; Seedance 2.5: 30 / 10 / 10, 50; Wan 3.0: 10 / 5 / 5; HappyWan: "
               "50 / 10 / 10). Formats, sizes and durations are not checked before sending; OpenRouter "
               "rejects an unsupported input with a 400 before the job is created, which is not billed."),
    Unverified(PROVIDER, _VIDEO_MODELS, "prompt",
               "required_input_modalities is [\"text\"] for every one of these models, so the prompt is "
               "required (Kie makes it optional for Wan and HappyWan Image to Video). No prompt length limit "
               "is documented."),
    Unverified(PROVIDER, "seedance-2, seedance-2-fast, seedance-2-mini, seedance-2.5, wan-3.0, wan-3.0-prime, "
               "happywan, happywan-prime", "aspect_ratio",
               "OpenRouter lists no 'adaptive' aspect ratio (Kie does) and lists 9:21 for Seedance 2.0. Image to "
               "Video sends no aspect ratio unless the user picks one; OpenRouter notes some providers follow "
               "the first frame and may ignore it."),
    Unverified(PROVIDER, "seedance-2, seedance-2-fast, seedance-2-mini, wan-3.0, wan-3.0-prime, happywan, "
               "happywan-prime", "duration",
               "Only Seedance 2.5 lists -1 (automatic) in supported_durations; it is not offered for the others "
               "(Kie offers it for all of them)."),
    Unverified(PROVIDER, "wan-3.0, wan-3.0-prime", "reference video plus output",
               "OpenRouter documents no limit on reference video length plus output; Kie's 30 s rule for the "
               "same model is kept."),
    Unverified(PROVIDER, "happywan, happywan-prime", "task",
               "Omni Reference requests send task \"generate\", which OpenRouter documents as treating every "
               "video_url as a reference. Text and frame requests omit it."),
    Unverified(PROVIDER, "seedance-2, happywan-prime", "resolution",
               "OpenRouter spells the top tier '4K' (Kie: '4k' for Seedance 2). HappyWan Prime lists 4K on "
               "OpenRouter but not on Kie."),
    Unverified(PROVIDER, _VIDEO_MODELS, "image references",
               "Frame and reference images must be public https URLs or base64 data URLs; videos and audio must "
               "be public https URLs. OpenRouter has no upload, so a local file needs \"Use a temporary public "
               "link\" in Settings, Files & history; data URLs are not used."),
    Unverified(PROVIDER, "*", "task status",
               "Documented statuses: pending, in_progress, completed, failed, cancelled, expired. cancelled and "
               "expired are failures. Any other status is treated as an unknown response: the job keeps polling "
               "and fails as malformed_response after several such answers in a row."),
    Unverified(PROVIDER, "*", "urls",
               "A completed job's signed `urls` (no key needed) may be missing, for example when signing failed. "
               "BlockFlow never sends the key to download, so it polls again a few times and then fails the job "
               "with its charge and the job id to download it from the OpenRouter activity page."),
    Unverified(PROVIDER, "*", "zero data retention",
               "Video generation is not eligible for ZDR. A key or account that enforces it gets a 400 (or a 404 "
               "when the data policy filters out every endpoint); BlockFlow reads the message for ZDR or data "
               "policy and says how to turn it off."),
    Unverified(PROVIDER, "*", "regional polling",
               "The submit answer's polling_url is on the job's regional host (openrouter.ai, eu.openrouter.ai "
               "or us.openrouter.ai); a regional host is kept with the job id. Any other host is ignored."),
    Unverified(PROVIDER, "*", "cost",
               "usage.cost (US dollars) is documented for completed jobs only; a failed job may still be charged "
               "without it (check OpenRouter's activity page)."),
    Unverified(PROVIDER, "*", "balance",
               "GET /api/v1/credits (purchased minus used). Organization accounts need a management key or an "
               "admin's key for it; otherwise the balance shows as unavailable."),
    Unverified(PROVIDER, "*", "error codes",
               "403 covers several causes (moderation, a spending limit, a HIPAA workspace, a rejected key); "
               "they are told apart by the message text."),
)
