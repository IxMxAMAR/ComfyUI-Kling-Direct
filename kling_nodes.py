"""Kling AI nodes for ComfyUI-Kling-Direct.

v2.1.0 — full audit pass:
- cv2 cap leak fixed for early-fail path (open-before-try-finally bug)
- Memory-efficient video load (pre-allocates target tensor; ~6x less peak RAM)
- Empty-waveform crash fixed (audio_to_base64_string would div/0)
- download_to_output now retries + cleans up partial files
- Filenames truncated to fit MAX_PATH on Windows
- New nodes: TaskStatus, CameraPreset, AspectRatioPicker, CostEstimator,
  VideoToFile, LipSyncFromUrl, ApiHealthCheck, KeyframeVideo, RegionSelector
"""

import json
import math
import torch
import numpy as np
from PIL import Image
import io
import base64
import ipaddress
import requests
import os
import uuid
import re
import wave
import logging
import socket
import cv2
import shutil
import time
from requests.adapters import HTTPAdapter
from requests.utils import select_proxy
from urllib.parse import urljoin, urlparse
from typing import Dict, Any, List, Optional, Tuple

import folder_paths

try:
    from .kling_client import KlingClient, KlingAPIError, get_client, KLING_REGIONS, KLING4_VIDEO_MODELS, KLING4_IMAGE_MODEL, KLING45_VIDEO_MODEL, KLING4_FRAME_MODELS, TASKS_ENDPOINT
    from .shared.auth import DualKeyAPIKeyNode, check_key, protect_key, typed_key
    from .shared.node_utils import AlwaysExecuteMixin
except ImportError:
    # Standalone import path (tests / direct script execution)
    from kling_client import KlingClient, KlingAPIError, get_client, KLING_REGIONS, KLING4_VIDEO_MODELS, KLING4_IMAGE_MODEL, KLING45_VIDEO_MODEL, KLING4_FRAME_MODELS, TASKS_ENDPOINT
    from shared.auth import DualKeyAPIKeyNode, check_key, protect_key, typed_key
    from shared.node_utils import AlwaysExecuteMixin

logger = logging.getLogger(__name__)

# --- Constants & Configs ---

MIN_AUDIO_DURATION = 2.0
MAX_AUDIO_DURATION = 300.0
TARGET_SAMPLE_RATE = 16000
INT16_MAX = 32767
MIN_IMAGE_DIM = 300
DOWNLOAD_CHUNK_SIZE = 8192
DOWNLOAD_TIMEOUT = 120
MAX_REDIRECTS = 5
SAVE_FORMATS = ["auto", ".mp4", ".mp3", ".png", ".jpg"]
# Domains in Kling's API docs. Results can also come from other CDN hosts; those are
# added to _result_hosts when the API returns them.
KLING_DOMAINS = ("klingai.com", "kling.ai", "kechuangai.com")
_result_hosts = set()
NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")
MAX_DOWNLOAD_BYTES = 2 * 1024 ** 3
MAX_IMAGE_BYTES = 256 * 1024 ** 2
MAX_VIDEO_FRAMES = 600
SAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
# First bytes of the audio/video files that may be decoded: MKV/WebM, AVI/WAV, Ogg, FLV, MPEG, TS/GIF, WMV, FLAC, AIFF
MEDIA_SIGNATURES = (b"\x1a\x45\xdf\xa3", b"RIFF", b"OggS", b"FLV\x01", b"\x00\x00\x01", b"GIF8", b"\x30\x26\xb2\x75", b"fLaC", b"FORM")
MP4_ATOMS = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")

EMPTY_AUDIO = {"waveform": torch.zeros((1, 1, 1024)), "sample_rate": 44100}

VIDEO_MODELS = ["kling-v3", "kling-v2-5-turbo", "kling-v2-6", "kling-v2-master", "kling-v1-6", *KLING4_FRAME_MODELS]
VIDEO_MODELS_I2V = ["kling-v3", "kling-v2-6", "kling-v2-master", "kling-v1-6", "kling-v2-5-turbo", *KLING4_FRAME_MODELS]
OMNI_VIDEO_MODELS = ["kling-video-o1", "kling-v3-omni", *KLING4_VIDEO_MODELS]
MOTION_CONTROL_MODELS = ["kling-v2-6", "kling-v3"]
VIDEO_DURATIONS = [str(d) for d in range(3, 46)]
# Kling 4.0 takes a resolution instead of a mode.
KLING4_RESOLUTIONS = {"std": "720p", "pro": "1080p", "4k": "4k"}
UPSCALE_MODELS = ["kling-v1", "kling-v3"]

# v2.1: Camera-control presets. Each emits a (type, config) pair that
# matches Kling's camera_control schema: type "simple" with exactly one
# non-zero axis in -10..10.
CAMERA_PRESETS = {
    "none": ("simple", {}),
    "orbit_left": ("simple", {"horizontal": -7.0}),
    "orbit_right": ("simple", {"horizontal": 7.0}),
    "dolly_in": ("simple", {"zoom": 5.0}),
    "dolly_out": ("simple", {"zoom": -5.0}),
    "zoom_in": ("simple", {"zoom": 7.0}),
    "zoom_out": ("simple", {"zoom": -7.0}),
    "pan_left": ("simple", {"pan": -5.0}),
    "pan_right": ("simple", {"pan": 5.0}),
    "tilt_up": ("simple", {"tilt": 5.0}),
    "tilt_down": ("simple", {"tilt": -5.0}),
    "crane_up": ("simple", {"vertical": 5.0}),
    "crane_down": ("simple", {"vertical": -5.0}),
    "roll_cw": ("simple", {"roll": 5.0}),
    "roll_ccw": ("simple", {"roll": -5.0}),
}
CAMERA_AXES = ("horizontal", "vertical", "pan", "tilt", "roll", "zoom")
# Predefined movements that take no config.
CAMERA_MOVES = ["down_back", "forward_up", "right_turn_forward", "left_turn_forward"]

# v2.1: Polling endpoints (used by the new Task Status node).
TASK_ENDPOINTS = [
    "/tasks",
    "/v1/videos/text2video",
    "/v1/videos/image2video",
    "/v1/videos/omni-video",
    "/v1/videos/video-extend",
    "/v1/videos/lip-sync",
    "/v1/videos/advanced-lip-sync",
    "/v1/videos/motion-control",
    "/v1/videos/avatar/image2video",
    "/v1/videos/effects",
    "/v1/videos/upscale",
    "/v1/videos/multi-image2video",
    "/v1/images/multi-image2image",
    "/v1/images/generations",
    "/v1/images/omni-image",
    "/v1/images/editing/expand",
    "/v1/images/ai-multi-shot",
    "/v1/images/kolors-virtual-try-on",
    "/v1/images/recognize",
    "/v1/images/upscale",
    "/v1/audio/text-to-audio",
    "/v1/audio/tts",
    "/v1/audio/video-to-audio",
    "/v1/general/custom-voices",
    "/v1/general/advanced-custom-elements",
    "/v1/general/ai-multi-shot",
]


def _extract_video_url(res: dict) -> str:
    """Safely extract the first video URL from a poll_task result."""
    task_result = res.get("task_result")
    if not task_result:
        raise Exception(f"Kling task completed but returned no task_result. Response keys: {list(res.keys())}")
    videos = task_result.get("videos")
    if not videos:
        raise Exception(f"Kling task completed but returned no videos. task_result keys: {list(task_result.keys())}")
    _note_result_hosts(videos)
    url = videos[0].get("url")
    if not url:
        raise Exception(f"Kling task completed but video has no URL. Video data: {videos[0]}")
    return url


def _extract_video_id(res: dict) -> str:
    """Safely extract the first video ID from a poll_task result."""
    task_result = res.get("task_result")
    if not task_result:
        return ""
    videos = task_result.get("videos")
    if not videos:
        return ""
    return videos[0].get("id", "")


def _task_images(res: dict) -> list:
    """Return task_result.images from a poll_task result."""
    images = _note_result_hosts((res.get("task_result") or {}).get("images") or [])
    if not images:
        raise Exception(f"Kling task completed but returned no images. Response keys: {list(res.keys())}")
    return images


def _extract_image_url(res: dict, index: int = 0) -> str:
    """Safely extract an image URL from a poll_task result."""
    images = _task_images(res)
    if index >= len(images):
        raise Exception(f"Kling task returned {len(images)} image(s), but index {index} requested.")
    url = images[index].get("url")
    if not url:
        raise Exception(f"Kling task completed but image has no URL. Image data: {images[index]}")
    return url


def _extract_audio_url(res: dict) -> str:
    """Safely extract the first audio URL (mp3 when offered) from a task result."""
    audios = _note_result_hosts((res.get("task_result") or {}).get("audios") or [])
    if not audios:
        raise Exception(f"Kling task completed but returned no audios. Response keys: {list(res.keys())}")
    url = audios[0].get("url_mp3") or audios[0].get("url")
    if not url:
        raise Exception(f"Kling task completed but audio has no URL. Audio data: {audios[0]}")
    return url


def _build_multi_shot(shot_list: str, shot_type: str = ""):
    """Return (shot_type, multi_prompt) for Kling's multi-shot fields.

    Each non-empty line of shot_list is `seconds|prompt` (customize storyboard).
    Without lines, shot_type "intelligence" lets Kling split the prompt itself.
    """
    shots = []
    for line in (shot_list or "").splitlines():
        if not line.strip():
            continue
        seconds, sep, text = line.partition("|")
        if not sep or not seconds.strip().isdigit():
            raise ValueError(f"Kling shot_list lines must look like 'seconds|prompt', got: {line!r}")
        shots.append({"index": len(shots) + 1, "prompt": text.strip(), "duration": seconds.strip()})
    if shots:
        return "customize", shots
    if shot_type == "intelligence":
        return "intelligence", None
    return None, None


def _expansion_ratios(width: int, height: int, aspect_ratio: str) -> tuple:
    """Return (up, down, left, right) outpaint ratios that pad an image evenly to aspect_ratio."""
    target_w, target_h = (float(x) for x in aspect_ratio.split(":"))
    target = target_w / target_h
    if target >= width / height:
        pad = (height * target - width) / 2 / width
        return 0.0, 0.0, pad, pad
    pad = (width / target - height) / 2 / height
    return pad, pad, 0.0, 0.0


def _element_list(element_ids: str) -> list:
    """Parse comma/space separated element IDs into Kling's element_list."""
    return [{"element_id": int(i)} for i in re.split(r"[,\s]+", element_ids or "") if i]


def _extract_asset_id(res: dict) -> str:
    """Extract asset ID from upload response, trying all known key names."""
    asset_id = res.get("id") or res.get("materials_id") or res.get("file_id")
    if not asset_id:
        raise Exception(f"Kling asset upload succeeded but returned no ID. Response: {res}")
    return asset_id


def _sanitize_filename(name: str, max_len: int = 200) -> str:
    """Remove characters that are invalid in Windows filenames.
    v2.1: also caps length to avoid Windows MAX_PATH (260) failures."""
    cleaned = SAFE_FILENAME_RE.sub("_", name or "")
    return cleaned[:max_len] if max_len > 0 else cleaned


def _make_client(auth: dict) -> KlingClient:
    """Create or retrieve a cached KlingClient from an auth dict.

    Credentials left blank on the Auth node fall back to the KLING_* environment
    variables here, so they are only ever sent to an official Kling gateway.
    `base_url` (set by KlingDirect_RegionSelector) must be one of KLING_REGIONS.
    """
    api_key = typed_key(auth.get("api_key")) or os.environ.get("KLING_API_KEY", "").strip()
    access_key = typed_key(auth.get("access_key")) or os.environ.get("KLING_ACCESS_KEY", "").strip()
    secret_key = typed_key(auth.get("secret_key")) or os.environ.get("KLING_SECRET_KEY", "").strip()
    for key in (api_key, access_key, secret_key):
        check_key(key, "Kling AI")
    if not api_key:
        if not access_key:
            raise ValueError("No Kling AI access key provided. Enter it in the Kling AI Authentication node or set the KLING_ACCESS_KEY environment variable.")
        if not secret_key:
            raise ValueError("No Kling AI secret key provided. Enter it in the Kling AI Authentication node or set the KLING_SECRET_KEY environment variable.")
    return get_client(
        access_key,
        secret_key,
        debug=auth.get("debug", False),
        base_url=auth.get("base_url") or KLING_REGIONS["singapore"],
        api_key=api_key,
    )


def _within(path: str, roots) -> bool:
    path = os.path.normcase(path)
    for root in roots:
        root = os.path.normcase(root)
        try:
            if os.path.commonpath([path, root]) == root:
                return True
        except ValueError:
            continue
    return False


def _contained_path(path: str) -> str:
    """Resolve path and require it to be inside ComfyUI's input, output or temp folder."""
    roots = (folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory())
    real_roots = [os.path.realpath(r) for r in roots]
    # realpath opens the path on Windows, so check the plain path first: a UNC path must not reach its host
    path = os.path.abspath(path)
    if _within(path, [os.path.abspath(r) for r in roots] + real_roots):
        real = os.path.realpath(path)
        if _within(real, real_roots):
            return real
    raise ValueError("Kling: path must be inside ComfyUI's input, output or temp folder")


def _input_file(name: str) -> str:
    """Resolve a file widget value to a path inside ComfyUI's input, output or temp folder.

    A linked value skips ComfyUI's own check of the file list, and get_annotated_filepath opens
    the path, so a network path is handled by _contained_path alone.
    """
    if os.path.isabs(name) or name.replace("\\", "/").startswith("//"):
        return _contained_path(name)
    return _contained_path(folder_paths.get_annotated_filepath(name))


def _note_result_hosts(items: list) -> list:
    """Remember which hosts Kling serves these result files from, so they can be downloaded. Returns items."""
    for item in items:
        for key, value in item.items():
            if "url" in key and isinstance(value, str):
                _result_hosts.add(urlparse(value).hostname)
    return items


def _check_result_url(url: str) -> str:
    """Return url if it is https and on a Kling domain or a host Kling returned a result from."""
    if not url or not isinstance(url, str):
        raise ValueError("Kling: download URL is empty or non-string.")
    parsed = urlparse(url)
    host = parsed.hostname
    if parsed.scheme != "https" or not host or "@" in parsed.netloc or "\\" in parsed.netloc:
        raise ValueError("Kling: only https URLs can be downloaded.")
    if host not in _result_hosts and not any(host == d or host.endswith("." + d) for d in KLING_DOMAINS):
        raise ValueError(f"Kling: refusing to download from {host}. Only files returned by the Kling API can be downloaded.")
    return url


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        if ip.is_site_local or int(ip) >> 32 == 0:
            return False
        # look at the IPv4 address inside mapped, 6to4 and NAT64 addresses
        nat64 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF) if ip in NAT64_NETWORK else None
        ip = ip.ipv4_mapped or ip.sixtofour or nat64 or ip
    return ip.is_global and not ip.is_multicast


def _public_addresses(url: str) -> list:
    """Resolve an https url's host and return its addresses, which must all be public."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or "@" in parsed.netloc or "\\" in parsed.netloc:
        raise ValueError("Kling: only https URLs can be downloaded.")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise requests.exceptions.ConnectionError(f"Kling: could not resolve host {parsed.hostname}.") from None
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not all(_is_public_address(a) for a in addresses):
        raise ValueError(f"Kling: refusing to download from non-public host {parsed.hostname}. If a VPN or proxy app answers "
                         "DNS with its own addresses (TUN / fake-IP mode), set HTTPS_PROXY to it or turn that mode off.")
    return addresses


class _PinnedAdapter(HTTPAdapter):
    """Connects to the IP address in the URL while TLS is checked against the real host name."""

    def __init__(self, hostname: str):
        self._hostname = hostname
        super().__init__()

    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, server_hostname=self._hostname, **kwargs)


def _get_pinned(url: str):
    """GET url from an address that passed _public_addresses, so a second DNS lookup can't change the target."""
    session = requests.Session()
    settings = session.merge_environment_settings(url, {}, True, None, None)
    if select_proxy(url, settings["proxies"]):
        # the user's proxy looks the name up itself
        return session.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT, allow_redirects=False)
    addresses = _public_addresses(url)
    parsed = urlparse(url)
    session.mount("https://", _PinnedAdapter(parsed.hostname))
    for i, address in enumerate(addresses):
        netloc = f"[{address}]" if ":" in address else address
        pinned = parsed._replace(netloc=f"{netloc}:{parsed.port or 443}").geturl()
        request = session.prepare_request(requests.Request("GET", pinned, headers={"Host": parsed.netloc}))
        try:
            return session.send(request, timeout=DOWNLOAD_TIMEOUT, allow_redirects=False, **settings)
        except requests.exceptions.ConnectionError:
            if i == len(addresses) - 1:
                raise


def _open_result(url: str):
    """GET a Kling result file as a stream. Every redirect must stay on a host Kling serves results from."""
    for _ in range(MAX_REDIRECTS + 1):
        _check_result_url(url)
        response = _get_pinned(url)
        if response.is_redirect:
            url = urljoin(url, response.headers.get("Location", ""))
            response.close()
            continue
        response.raise_for_status()
        return response
    raise ValueError("Kling: too many redirects.")


def _download_bytes(url: str, max_bytes: int) -> bytes:
    response = _open_result(url)
    try:
        data = bytearray()
        for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
            data.extend(chunk)
            if len(data) > max_bytes:
                raise ValueError("Kling: download is larger than the allowed size.")
        return bytes(data)
    finally:
        response.close()


def _download_to_file(url: str, file_path: str, max_bytes: int = MAX_DOWNLOAD_BYTES) -> None:
    response = _open_result(url)
    try:
        size = 0
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                size += len(chunk)
                if size > max_bytes:
                    raise ValueError("Kling: download is larger than the allowed size.")
                f.write(chunk)
    except BaseException:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
    finally:
        response.close()


def _safe_extension(path: str, default: str = "") -> str:
    """Lower-case extension (with dot) of path, or default if it is not a plain 1-8 char extension."""
    ext = os.path.splitext(path)[1].lower()
    return ext if re.fullmatch(r"\.[a-z0-9]{1,8}", ext) else default


def _check_media_file(path: str) -> None:
    """Require a known audio/video container, whatever the extension says. FFmpeg opens the files and
    network paths listed in a playlist (HLS, DASH, ffconcat), so playlists must not reach it."""
    if not os.path.isfile(path):
        return
    with open(path, "rb") as f:
        start, head = 0, f.read(256)
        # FFmpeg skips leading ID3 tags, so look at what follows them
        while len(head) >= 10 and head.startswith(b"ID3"):
            size = 0
            for b in head[6:10]:
                size = size << 7 | b & 0x7F
            start += size + (20 if head[5] & 0x10 else 10)
            f.seek(start)
            head = f.read(256)
    # XML can be written so that bytes 4-8 look like an MP4 atom
    xml = head[:2] in (b"\xff\xfe", b"\xfe\xff") or head.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<")
    # MPEG-TS packets start with "G" and are 188, 192 (4 bytes before the "G") or 204 bytes long
    mpeg_ts = any(head[i:i + 1] == head[i + size:i + size + 1] == b"G" for i, size in ((0, 188), (4, 192), (0, 204)))
    mpeg_audio = head[:1] == b"\xff" and head[1:2] >= b"\xe0"
    if xml or not (head.startswith(MEDIA_SIGNATURES) or head[4:8] in MP4_ATOMS or mpeg_ts or mpeg_audio):
        raise ValueError(f"Kling: {os.path.basename(path)} is not a supported video or audio file.")


VOICES_CONFIG = {
    "Melody (EN Female)": ("girlfriend_4_speech02", "en"),
    "Sunny (EN Boy)": ("genshin_vindi2", "en"),
    "Sage (EN Student)": ("zhinen_xuesheng", "en"),
    "Ace (EN Male)": ("AOT", "en"),
    "Blossom (EN Girl)": ("ai_shatang", "en"),
    "Peppy (EN Child)": ("genshin_klee2", "en"),
    "Dove (EN Energetic)": ("genshin_kirara", "en"),
    "Shine (EN Bright)": ("ai_kaiya", "en"),
    "Anchor (EN Male)": ("oversea_male1", "en"),
    "Lyric (EN Literary)": ("ai_chenjiahao_712", "en"),
    "Tender (EN Female)": ("chat1_female_new-3", "en"),
    "Siren (EN Calm)": ("chat_0407_5-1", "en"),
    "Lore (EN Story)": ("calm_story1", "en"),
    "The Reader (EN)": ("reader_en_m-v1", "en"),
    "Commercial Lady (EN)": ("commercial_lady_en_f-v1", "en"),
    "\u9633\u5149\u5c11\u5e74 (ZH)": ("genshin_vindi2", "zh"),
    "\u61c2\u4e8b\u5c0f\u5f1f (ZH)": ("zhinen_xuesheng", "zh"),
    "\u9752\u6625\u5c11\u5973 (ZH)": ("ai_shatang", "zh"),
    "\u6e29\u67d4\u5c0f\u59b9 (ZH)": ("genshin_klee2", "zh"),
    "\u5143\u6c14\u5c11\u5973 (ZH)": ("genshin_kirara", "zh"),
    "\u751c\u7f8e\u90bb\u5bb6 (ZH)": ("girlfriend_1_speech02", "zh"),
    "\u65b0\u95fb\u64ad\u62a5 (ZH)": ("diyinnansang_DB_CN_M_04-v2", "zh"),
    "\u8bd1\u5236\u7247 (ZH)": ("yizhipiannan-v1", "zh"),
}

MODES = ["pro", "std"]
VIDEO_MODES = MODES + ["4k"]
ASPECT_RATIOS = ["16:9", "9:16", "1:1", "3:2", "2:3", "4:3", "3:4"]
IMAGE_ASPECT_RATIOS = ASPECT_RATIOS + ["21:9"]
OMNI_IMAGE_ASPECT_RATIOS = IMAGE_ASPECT_RATIOS + ["auto"]
VIDEO_ASPECT_RATIOS = ASPECT_RATIOS + ["21:9"]
OMNI_VIDEO_ASPECT_RATIOS = VIDEO_ASPECT_RATIOS + ["adaptive"]
IMAGE_RESOLUTIONS = ["1k", "2k"]
OMNI_IMAGE_RESOLUTIONS = IMAGE_RESOLUTIONS + ["4k", "8k"]
KEEP_SOUND_CHOICES = ["default", "yes", "no"]

# --- Helper Functions ---

def validate_prompt_length(prompt: str, max_len: int = 2500):
    if not prompt:
        return
    if len(prompt) > max_len:
        raise ValueError(f"Kling Prompt too long: {len(prompt)} characters (Max {max_len}). Please shorten it.")

def normalize_prompts(prompt: str) -> str:
    if not prompt:
        return prompt
    validate_prompt_length(prompt)
    def _image_repl(match): return f"<<<image_{match.group('idx') or '1'}>>>"
    def _video_repl(match): return f"<<<video_{match.group('idx') or '1'}>>>"
    prompt = re.sub(r"(?<!\w)@image(?P<idx>\d*)(?!\w)", _image_repl, prompt)
    prompt = re.sub(r"(?<!\w)@video(?P<idx>\d*)(?!\w)", _video_repl, prompt)
    return prompt

def _kling4_prompt(prompt: str, model_name: str = "") -> str:
    """Kling 4.x refers to inputs as @image_1 / @video_1 (the id sent with each input)."""
    validate_prompt_length(prompt, 52000 if model_name == KLING45_VIDEO_MODEL else 26000)
    return re.sub(r"(?<!\w)@(image|video)(\d*)(?!\w)", lambda m: f"@{m.group(1)}_{m.group(2) or '1'}", prompt or "")


def _kling4_resolution(model_name: str, mode: str) -> str:
    if model_name == KLING45_VIDEO_MODEL:
        return "480p" if mode == "std" else "1080p"
    return "720p" if model_name == "kling-4.0-flash" else KLING4_RESOLUTIONS[mode]


def _kling4_unsupported(camera_control=None, shot_list=""):
    if camera_control or (shot_list or "").strip():
        raise ValueError("Kling 4.x does not take camera_control or shot_list; describe the camera and shots in the prompt.")


def tensor_to_base64_string(image: torch.Tensor, max_bytes: int = 8 * 1024 * 1024) -> str:
    """Convert a ComfyUI IMAGE tensor to base64.

    v2.1 fix: tries PNG first (lossless), falls back to JPEG q95/q85/q75 if
    the payload would exceed Kling's ~10MB JSON limit. Also handles RGBA
    by dropping the alpha channel (Kling expects RGB).
    """
    if image is None:
        return None
    if image.dim() == 4:
        image = image[0]
    h, w, c = image.shape
    if h < MIN_IMAGE_DIM or w < MIN_IMAGE_DIM:
        logger.warning(f"Kling Warning: Image resolution ({w}x{h}) is below recommended {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}.")
    # Clamp to [0,1] before scaling so over-bright inputs don't wrap around.
    arr = (image.clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
    # Drop alpha channel if present (Kling expects RGB)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    img = Image.fromarray(arr, mode="RGB")
    # Try lossless first
    buffered = io.BytesIO()
    img.save(buffered, format="PNG", optimize=True)
    data = buffered.getvalue()
    if len(data) <= max_bytes:
        return base64.b64encode(data).decode("utf-8")
    # Too large -- fall back to JPEG at descending quality
    for quality in (95, 90, 85, 75):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            logger.info(f"[KLING] Image too large for PNG ({w}x{h}); using JPEG q={quality} ({len(data)//1024} KB).")
            return base64.b64encode(data).decode("utf-8")
    # Still too large at q75 — caller should downscale.
    logger.warning(f"[KLING] Image still {len(data)//1024}KB at JPEG q75; sending anyway. Consider downscaling.")
    return base64.b64encode(data).decode("utf-8")

def audio_to_base64_string(audio: Dict[str, Any], target_sr: int = TARGET_SAMPLE_RATE) -> str:
    """Convert a ComfyUI AUDIO dict to base64-encoded WAV for Kling.

    v2.1 fixes:
    - Empty-waveform guard (was dividing by zero on shape[-1]==0).
    - sample_rate None / non-numeric guard.
    - Resampling now uses torchaudio (high quality, always available with
      ComfyUI) instead of scipy / lossy zero-order-hold fallback.
    """
    if audio is None or "waveform" not in audio:
        return None
    waveform = audio["waveform"]
    sample_rate = audio.get("sample_rate", 44100)
    # K-FIX v2.1: tolerate None / non-int sample_rate without TypeError.
    try:
        sample_rate = int(sample_rate) if sample_rate is not None else 0
    except (TypeError, ValueError):
        sample_rate = 0
    if sample_rate <= 0:
        raise ValueError(
            f"Audio has invalid sample_rate ({audio.get('sample_rate')}). "
            f"Check the upstream audio node — it may have produced a corrupted AUDIO dict."
        )

    if waveform.dim() == 3:
        waveform = waveform[0]
    elif waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # K-FIX v2.1: empty-waveform guard. Was crashing with ZeroDivisionError in `repeats`.
    if waveform.shape[-1] == 0:
        raise ValueError("Audio waveform is empty (0 samples). Check your upstream audio source.")

    w = waveform.cpu().numpy()

    duration = w.shape[-1] / sample_rate
    if duration < MIN_AUDIO_DURATION:
        logger.warning(f"Kling Warning: Audio duration ({duration:.2f}s) is too short. Looping to reach {MIN_AUDIO_DURATION}s minimum.")
        repeats = int(np.ceil(MIN_AUDIO_DURATION / max(duration, 1e-6)))
        w = np.tile(w, (1, repeats))
        w = w[:, :int(MIN_AUDIO_DURATION * sample_rate)]
        duration = MIN_AUDIO_DURATION
    elif duration > MAX_AUDIO_DURATION:
        logger.warning(f"Kling Warning: Audio duration ({duration:.2f}s) exceeds {MAX_AUDIO_DURATION}s. Clipping.")
        w = w[:, :int(MAX_AUDIO_DURATION * sample_rate)]

    # Mix down to Mono for LipSync compatibility
    if w.shape[0] > 1:
        logger.info(f"[KLING] Mixing down {w.shape[0]} channels to Mono.")
        w = np.mean(w, axis=0, keepdims=True)

    # K-FIX v2.1: high-quality resampling via torchaudio (always available
    # inside the ComfyUI env). Falls back to scipy, then to lossy zero-order-hold.
    if sample_rate != target_sr:
        resampled = None
        try:
            import torchaudio.functional as taF
            t = torch.from_numpy(w).float()
            t = taF.resample(t, orig_freq=sample_rate, new_freq=target_sr)
            resampled = t.cpu().numpy()
        except Exception:
            try:
                from scipy.interpolate import interp1d
                times = np.arange(w.shape[-1]) / sample_rate
                new_n = max(1, int(w.shape[-1] * target_sr / sample_rate))
                new_times = np.arange(new_n) / target_sr
                new_w = []
                for channel in range(w.shape[0]):
                    f = interp1d(times, w[channel], kind='linear', fill_value="extrapolate")
                    new_w.append(f(new_times))
                resampled = np.array(new_w)
            except Exception:
                # Last-resort nearest-neighbor (lossy but never crashes).
                logger.warning("[KLING] torchaudio and scipy both unavailable; using lossy nearest-neighbor resampling.")
                new_samples = max(1, int(w.shape[-1] * target_sr / sample_rate))
                indices = np.linspace(0, w.shape[-1] - 1, new_samples).astype(np.int64)
                resampled = w[:, indices]
        w = resampled
        sample_rate = target_sr

    w = (np.clip(w, -1.0, 1.0) * INT16_MAX).astype(np.int16)
    channels, samples = w.shape

    buffered = io.BytesIO()
    with wave.open(buffered, 'wb') as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(w.tobytes())

    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def download_to_output(url: str, ext: str = "mp4", retries: int = 3, directory: str = None) -> tuple:
    """Download a Kling result to ComfyUI's output dir (or `directory`), retrying
    on transient errors and removing partial files on failure."""
    url = _check_result_url(url)
    output_dir = directory or folder_paths.get_output_directory()
    os.makedirs(output_dir, exist_ok=True)

    filename = f"kling_{uuid.uuid4().hex}.{_safe_extension(urlparse(url).path).lstrip('.') or ext}"
    file_path = os.path.join(output_dir, filename)

    # Print URL first so it's recoverable if download fails
    print(f"[KLING] Download URL: {url}")

    last_err = None
    for attempt in range(retries):
        try:
            _download_to_file(url, file_path)
            print(f"[KLING] Saved to output: {filename}")
            return file_path, filename
        except (requests.exceptions.RequestException, OSError) as e:
            last_err = e
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except OSError:
                pass
            if attempt < retries - 1:
                wait = 2 * (2 ** attempt)
                print(f"[KLING] Download failed ({type(e).__name__}); retrying in {wait}s...")
                time.sleep(wait)
    raise RuntimeError(f"[KLING] Download failed after {retries} attempts: {type(last_err).__name__}: {last_err}")

def _count_frames(video_path: str) -> int:
    """Count the frames of a video whose container doesn't say, such as a WebM recorded in a browser."""
    cap = cv2.VideoCapture(video_path)
    try:
        total = 0
        while cap.grab():
            total += 1
        return total
    finally:
        cap.release()


def load_video_to_tensor(video_path: str, frame_count: int = 0) -> torch.Tensor:
    """Load video frames into a ComfyUI image-batch tensor [N,H,W,C] in [0,1].

    v2.1 fixes:
    - cv2 cap leak on early-fail path (was: open, isOpened()==False, raise OUTSIDE
      try/finally -> ffmpeg fd held until interpreter GC). Now wraps everything
      in try/finally so cap.release() always runs.
    - Memory-efficient: pre-allocates the final float32 tensor instead of
      stacking a list of arrays. Cuts peak RAM ~3x by removing the intermediate
      np.stack copy (which doubles memory) and the subsequent .float() cast
      (which doubles it again).
    """
    _check_media_file(video_path)
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise Exception(f"[KLING] Could not open video file: {os.path.basename(video_path)}")

        counted = frame_count > 0
        total_frames = frame_count or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            counted, total_frames = True, _count_frames(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        step = 1
        if total_frames > MAX_VIDEO_FRAMES:
            step = math.ceil(total_frames / MAX_VIDEO_FRAMES)
            logger.info(f"[KLING] Video has {total_frames} frames -- keeping 1 of every {step} (~{total_frames // step} frames, {fps / step:.2f} fps) to avoid OOM.")

        # First pass: count + sample first frame to learn (H, W).
        first_frame = None
        # Quick read to discover dims (most codecs need a read).
        ret, peek = cap.read()
        if not ret or peek is None:
            raise Exception(f"[KLING] Video '{os.path.basename(video_path)}' contains no readable frames.")
        peek = cv2.cvtColor(peek, cv2.COLOR_BGR2RGB)
        h, w, _ = peek.shape

        # How many frames will we keep? With subsampling at `step`, ceiling of total/step.
        est_kept = max(1, (total_frames + step - 1) // step)

        try:
            # Pre-allocate the final tensor directly. Peak RAM ~ est_kept*h*w*3*4 bytes.
            out = torch.empty((est_kept, h, w, 3), dtype=torch.float32)
        except (MemoryError, RuntimeError) as mem_err:
            logger.warning(f"[KLING] MEMORY ERROR pre-allocating ({est_kept} x {h}x{w}): {mem_err}")
            # Return just the first frame as a degraded result.
            return torch.from_numpy(peek).float().unsqueeze(0) / 255.0

        kept = 0
        # The peek frame is index 0 — only emit if 0 % step == 0 (always True).
        out[0] = torch.from_numpy(peek).float() / 255.0
        kept = 1

        frame_idx = 1
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0 and kept < est_kept:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                out[kept] = torch.from_numpy(rgb).float() / 255.0
                kept += 1
            frame_idx += 1
            if kept >= est_kept:
                # safety stop — buffer full
                break

        if kept == 0:
            raise Exception(f"[KLING] Video '{os.path.basename(video_path)}' contains no readable frames.")
        if not counted and kept < est_kept and math.ceil(frame_idx / MAX_VIDEO_FRAMES) < step:
            # The header's estimate was too high (MKV and WebM), so more frames fit
            del out
            return load_video_to_tensor(video_path, frame_idx)
        if not counted and all(cap.grab() for _ in range(step)):
            # The header only gave an estimate that was too low (MPEG program streams)
            del out
            return load_video_to_tensor(video_path, _count_frames(video_path))
        # Trim if we over-allocated.
        if kept < est_kept:
            out = out[:kept].contiguous()
        return out
    finally:
        # K-FIX v2.1: cap.release() guaranteed even on `if not cap.isOpened()` early-fail.
        cap.release()

def download_to_tensor(url: str, retries: int = 3) -> torch.Tensor:
    """Download an image URL and return as a ComfyUI IMAGE tensor [1,H,W,C]."""
    url = _check_result_url(url)
    last_err = None
    for attempt in range(retries):
        try:
            img = Image.open(io.BytesIO(_download_bytes(url, MAX_IMAGE_BYTES))).convert("RGB")
            img_np = np.array(img).astype(np.float32) / 255.0
            return torch.from_numpy(img_np)[None, ]
        except (requests.exceptions.RequestException, OSError) as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(2 * (2 ** attempt))
    raise RuntimeError(f"[KLING] Image download failed after {retries} attempts: {last_err}")


def _empty_audio() -> Dict[str, Any]:
    """Return a fresh empty AUDIO dict. v2.1: clones the shared waveform so
    downstream in-place mutation can't corrupt the module-level singleton."""
    return {"waveform": EMPTY_AUDIO["waveform"].clone(), "sample_rate": EMPTY_AUDIO["sample_rate"]}


def load_audio_to_tensor(file_path: str) -> Dict[str, Any]:
    try:
        import torchaudio
        _check_media_file(file_path)
        waveform, sample_rate = torchaudio.load(file_path)
        return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
    except ImportError:
        logger.warning("[KLING] torchaudio not installed -- returning silent audio placeholder.")
        return _empty_audio()
    except Exception as e:
        logger.warning(f"[KLING] Could not extract audio from '{os.path.basename(file_path)}': {e}. Returning silent placeholder.")
        return _empty_audio()


def download_audio_to_tensor(url: str) -> Dict[str, Any]:
    """Download audio URL to ComfyUI AUDIO dict (the temp file is removed afterwards)."""
    path, _ = download_to_output(url, ext="mp3", directory=folder_paths.get_temp_directory())
    try:
        return load_audio_to_tensor(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

# ============================================================
# Node Definitions
# ============================================================

# --- K5: Auth node using DualKeyAPIKeyNode ---

class KlingDirect_Auth(DualKeyAPIKeyNode):
    """Kling AI authentication node with access_key + secret_key (or a single
    API key) + debug toggle. Blank keys fall back to the KLING_ACCESS_KEY /
    KLING_SECRET_KEY / KLING_API_KEY environment variables when a request is sent."""

    ENV_VAR_ACCESS = "KLING_ACCESS_KEY"
    ENV_VAR_SECRET = "KLING_SECRET_KEY"
    ENV_VAR_API_KEY = "KLING_API_KEY"
    SERVICE_NAME = "Kling AI"

    @classmethod
    def INPUT_TYPES(cls):
        base = DualKeyAPIKeyNode.INPUT_TYPES()
        base["required"]["debug"] = ("BOOLEAN", {
            "default": False,
            "tooltip": "Enable verbose debug logging for all Kling API requests.",
        })
        base["optional"] = {"api_key": ("STRING", {
            "default": "",
            "password": True,
            "tooltip": f"Kling API key. Used instead of the access/secret keys when set (required for Kling 3.0 Turbo and Kling 4.0). Leave blank to use the {cls.ENV_VAR_API_KEY} environment variable.",
        })}
        return base

    RETURN_TYPES = ("KLING_AUTH",)
    RETURN_NAMES = ("auth",)
    FUNCTION = "execute"
    CATEGORY = "Kling AI/Config"

    def execute(self, access_key: str = "", secret_key: str = "", debug: bool = False, api_key: str = ""):
        ak, sk = self.provide_keys(access_key, secret_key)
        return ({"access_key": ak, "secret_key": sk, "api_key": protect_key(api_key), "debug": debug},)


# --- Config / Utility Nodes ---

class KlingDirect_VideoLoader:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = folder_paths.filter_files_content_types(os.listdir(input_dir), ["video"]) if os.path.isdir(input_dir) else []
        return {"required": {"video": (sorted(files), {"video_upload": True, "tooltip": "Select a video file from the ComfyUI input directory."})}}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO")
    RETURN_NAMES = ("video", "video_path", "audio")
    FUNCTION = "load_video"
    CATEGORY = "Kling AI/Config"

    def load_video(self, video):
        video_path = _input_file(video)
        return (load_video_to_tensor(video_path), video_path, load_audio_to_tensor(video_path))


class KlingDirect_RawFileLoader:
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))] if os.path.isdir(input_dir) else []
        return {"required": {"filename": (sorted(files), {"tooltip": "Select any file from the ComfyUI input directory."})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "load"
    CATEGORY = "Kling AI/Config"

    def load(self, filename):
        file_path = _input_file(filename)
        if not os.path.isfile(file_path):
            raise ValueError(f"Kling: file not found: {os.path.basename(file_path)}")
        return (file_path,)


class KlingDirect_RawFileSaver:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "url_or_path": ("STRING", {"default": "", "forceInput": True, "tooltip": "URL returned by a Kling node, or a file inside the ComfyUI input, output or temp folder, to save."}),
            "filename_prefix": ("STRING", {"default": "kling_save", "tooltip": "Prefix for the saved filename."}),
            "format": (SAVE_FORMATS, {"default": "auto", "tooltip": "Output format. 'auto' detects from URL."})
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    CATEGORY = "Kling AI/Config"
    OUTPUT_NODE = True

    def save(self, url_or_path, filename_prefix, format):
        if format not in SAVE_FORMATS:
            raise ValueError("Kling: unknown format")
        if not url_or_path:
            return ("",)
        is_url = url_or_path.startswith(("http://", "https://"))
        source = url_or_path if is_url else _contained_path(url_or_path)
        if not is_url and not os.path.isfile(source):
            raise ValueError(f"Kling: file not found: {os.path.basename(source)}")
        output_dir = folder_paths.get_output_directory()
        ext = format if format != "auto" else _safe_extension(urlparse(source).path if is_url else source)
        if not ext:
            ext = ".mp4" if "video" in url_or_path else ".png"
        safe_prefix = _sanitize_filename(filename_prefix)
        filename = f"{safe_prefix}_{uuid.uuid4().hex[:8]}{ext}"
        save_path = os.path.join(output_dir, filename)
        logger.info(f"[KLING] Saving file to: {save_path}")
        if is_url:
            for attempt in range(3):
                try:
                    _download_to_file(url_or_path, save_path)
                    break
                except (requests.exceptions.RequestException, OSError):
                    if attempt == 2:
                        raise
                    time.sleep(2 * (2 ** attempt))
        else:
            shutil.copy2(source, save_path)
        return (save_path,)


class KlingDirect_AssetUpload(AlwaysExecuteMixin):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "asset_type": (["image", "video"], {"default": "image", "tooltip": "Type of asset to upload."})
        }, "optional": {
            "image": ("IMAGE",),
            "image_path": ("STRING", {"default": "", "tooltip": "Path to an image file inside the ComfyUI input, output or temp folder."}),
            "video_path": ("STRING", {"default": "", "tooltip": "Path to a video file inside the ComfyUI input, output or temp folder."})
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("asset_id", "asset_url")
    FUNCTION = "upload"
    CATEGORY = "Kling AI/Config"

    def upload(self, auth, asset_type, image=None, image_path=None, video_path=None):
        client = _make_client(auth)
        if asset_type == "image":
            if image_path:
                return (_extract_asset_id(client.upload_asset(file_path=_input_file(image_path), asset_type="image")), "")
            if image is not None:
                return (_extract_asset_id(client.upload_asset(b64_data=tensor_to_base64_string(image), asset_type="image")), "")
            raise ValueError("Kling Image Upload requires either an image input or image_path.")
        elif asset_type == "video":
            if video_path:
                return (_extract_asset_id(client.upload_asset(file_path=_input_file(video_path), asset_type="video")), "")
            raise ValueError("Kling Video Upload requires a video_path (Raw File).")
        raise ValueError("Unsupported Asset Type or missing data.")


class KlingDirect_ElementSelector:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "element_id": ("STRING", {"default": "", "tooltip": "The element ID from Kling AI."}),
            "type": (["character", "face", "style"], {"default": "character", "tooltip": "Type of element: character, face, or style."})
        }}
    RETURN_TYPES = ("KLING_ELEMENT",)
    FUNCTION = "select"
    CATEGORY = "Kling AI/Config"

    def select(self, element_id, type):
        return ({"element_id": element_id, "type": type},)


class KlingDirect_VoiceSelector:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"voice_name": (list(VOICES_CONFIG.keys()), {"tooltip": "Select a preset voice for TTS."})}}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("voice_id", "language")
    FUNCTION = "execute"
    CATEGORY = "Kling AI/Config"

    def execute(self, voice_name):
        return VOICES_CONFIG[voice_name]


class KlingDirect_CameraControl:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "type": (["simple", *CAMERA_AXES, *CAMERA_MOVES], {"default": "simple", "tooltip": "Camera movement type. An axis name moves only along that axis; simple uses all six values below; the remaining types are predefined moves."}),
            "horizontal": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Horizontal camera movement (-10 to 10)."}),
            "vertical": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Vertical camera movement (-10 to 10)."}),
            "pan": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Camera pan (-10 to 10)."}),
            "tilt": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Camera tilt (-10 to 10)."}),
            "roll": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Camera roll (-10 to 10)."}),
            "zoom": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "tooltip": "Camera zoom (-10 to 10)."})
        }}
    RETURN_TYPES = ("KLING_CAMERA",)
    FUNCTION = "execute"
    CATEGORY = "Kling AI/Config"

    def execute(self, **kwargs):
        cam_type = kwargs["type"]
        config = {k: v for k, v in kwargs.items() if k != "type"}
        if cam_type in CAMERA_AXES:
            return ({"type": "simple", "config": {k: (v if k == cam_type else 0.0) for k, v in config.items()}},)
        if cam_type in CAMERA_MOVES:
            return ({"type": cam_type},)
        return ({"type": "simple", "config": config},)


# ============================================================
# Core Features (Video)
# ============================================================

class KlingDirect_TextToVideo(AlwaysExecuteMixin):
    """Generate video from a text prompt using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the video to generate. Supports @image1 and @video1 references."}),
            "negative_prompt": ("STRING", {"default": "", "tooltip": "Things to avoid in the generated video."}),
            "model_name": (VIDEO_MODELS, {"default": "kling-v3", "tooltip": "Kling model version. v3 for most uses, v2-master for cinematic quality. kling-4.0, kling-4.0-flash and kling-4.5-preview need an API key."}),
            "aspect_ratio": (VIDEO_ASPECT_RATIOS, {"default": "16:9", "tooltip": "Output video aspect ratio. 4:3, 3:4 and 21:9 are for kling-4.0, kling-4.0-flash and kling-4.5-preview only."}),
            "duration": (VIDEO_DURATIONS, {"default": "5", "tooltip": "Video duration in seconds. Supported range varies by model (kling-v3 supports 3-15, kling-4.0 3-30, kling-4.0-flash 3-20, kling-4.5-preview 3-45)."}),
            "mode": (VIDEO_MODES, {"default": "pro", "tooltip": "Generation mode: 'pro' for higher quality, 'std' for faster/cheaper, '4k' for 4K output (kling-v3). For kling-4.0 this selects the resolution: std = 720p, pro = 1080p, 4k = 4k; kling-4.0-flash is always 720p. For kling-4.5-preview std makes a 480p draft that Draft to Video can finish; pro and 4k = 1080p."}),
            "sound": ("BOOLEAN", {"default": True, "tooltip": "Enable AI-generated sound effects and ambient audio. Not sent for kling-4.0 and kling-4.5-preview."}),
            "cfg_scale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Classifier-free guidance scale. Higher = more prompt adherence, lower = more creative. Not sent for kling-4.0 and kling-4.5-preview."}),
            "shot_type": (["natural", "wide_angle", "medium_shot", "close_up", "intelligence"], {"default": "natural", "tooltip": "Only 'intelligence' is sent: Kling splits the prompt into multiple shots itself. The other values have no effect."})
        }, "optional": {
            "camera_control": ("KLING_CAMERA",),
            "shot_list": ("STRING", {"default": "", "multiline": True, "tooltip": "Multi-shot storyboard, one shot per line as 'seconds|prompt' (up to 6 shots; seconds must add up to duration). Leave blank for a single shot."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, prompt, negative_prompt, model_name, aspect_ratio, duration, mode, sound, cfg_scale, shot_type="natural", camera_control=None, shot_list=""):
        client = _make_client(auth)
        if model_name in KLING4_FRAME_MODELS:
            _require_api_key(client, model_name)
            _kling4_unsupported(camera_control, shot_list)
            task_id = client.kling4_text_to_video(model_name, _kling4_prompt(prompt, model_name), _kling4_resolution(model_name, mode), aspect_ratio, duration)
            endpoint = "/tasks"
        else:
            sound_val = "on" if sound else "off"
            multi_shot_type, multi_prompt = _build_multi_shot(shot_list, shot_type)
            task_id = client.text_to_video(model_name, normalize_prompts(prompt), aspect_ratio, duration, negative_prompt, cfg_scale, camera_control, mode, sound_val, shot_type=multi_shot_type, multi_prompt=multi_prompt)
            endpoint = "/v1/videos/text2video"
        res = client.poll_task(endpoint, task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_ImageToVideo(AlwaysExecuteMixin):
    """Generate video from an image using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image": ("IMAGE",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional text prompt to guide the video generation from the image."}),
            "negative_prompt": ("STRING", {"default": "", "tooltip": "Things to avoid in the generated video."}),
            "model_name": (VIDEO_MODELS_I2V, {"default": "kling-v3", "tooltip": "Kling model version for image-to-video. kling-4.0, kling-4.0-flash and kling-4.5-preview need an API key."}),
            "duration": (VIDEO_DURATIONS, {"default": "5", "tooltip": "Video duration in seconds. Supported range varies by model (kling-v3 supports 3-15, kling-4.0 3-30, kling-4.0-flash 3-20, kling-4.5-preview 3-45)."}),
            "mode": (VIDEO_MODES, {"default": "pro", "tooltip": "Generation mode: 'pro' for higher quality, 'std' for faster/cheaper, '4k' for 4K output (kling-v3). For kling-4.0 this selects the resolution: std = 720p, pro = 1080p, 4k = 4k; kling-4.0-flash is always 720p. For kling-4.5-preview std makes a 480p draft that Draft to Video can finish; pro and 4k = 1080p."}),
            "sound": ("BOOLEAN", {"default": True, "tooltip": "Enable AI-generated sound effects and ambient audio. Not sent for kling-4.0 and kling-4.5-preview."}),
            "cfg_scale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Classifier-free guidance scale. Higher = more prompt adherence, lower = more creative. Not sent for kling-4.0 and kling-4.5-preview."})
        }, "optional": {
            "image_tail": ("IMAGE",),
            "camera_control": ("KLING_CAMERA",),
            "shot_list": ("STRING", {"default": "", "multiline": True, "tooltip": "Multi-shot storyboard, one shot per line as 'seconds|prompt' (up to 6 shots; seconds must add up to duration). Leave blank for a single shot."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, image, prompt, negative_prompt, model_name, duration, mode, sound, cfg_scale, image_tail=None, camera_control=None, shot_list=""):
        client = _make_client(auth)
        if model_name in KLING4_FRAME_MODELS:
            _require_api_key(client, model_name)
            _kling4_unsupported(camera_control, shot_list)
            task_id = client.kling4_image_to_video(model_name, tensor_to_base64_string(image), _kling4_prompt(prompt, model_name), _kling4_resolution(model_name, mode), duration, tensor_to_base64_string(image_tail))
            endpoint = "/tasks"
        else:
            sound_val = "on" if sound else "off"
            multi_shot_type, multi_prompt = _build_multi_shot(shot_list)
            task_id = client.image_to_video(model_name, tensor_to_base64_string(image), duration, normalize_prompts(prompt), tensor_to_base64_string(image_tail), negative_prompt, cfg_scale, camera_control, mode, sound_val, shot_type=multi_shot_type, multi_prompt=multi_prompt)
            endpoint = "/v1/videos/image2video"
        res = client.poll_task(endpoint, task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_VideoOmni(AlwaysExecuteMixin):
    """Generate video using Kling Omni model with optional image/video inputs."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text prompt. Use @image1, @video1 to reference optional inputs."}),
            "model_name": (OMNI_VIDEO_MODELS, {"default": "kling-video-o1", "tooltip": "Omni model version. kling-4.0 and kling-4.0-flash need an API key."}),
            "duration": (VIDEO_DURATIONS, {"default": "5", "tooltip": "Video duration in seconds (kling-4.0 supports 3-30, kling-4.0-flash 3-20)."}),
            "aspect_ratio": (OMNI_VIDEO_ASPECT_RATIOS, {"default": "16:9", "tooltip": "Output video aspect ratio. 4:3, 3:4, 21:9 and adaptive are for kling-4.0 and kling-4.0-flash only."}),
            "mode": (VIDEO_MODES, {"default": "pro", "tooltip": "Generation mode. 4k is supported by kling-v3-omni. For kling-4.0 this selects the resolution: std = 720p, pro = 1080p, 4k = 4k; kling-4.0-flash is always 720p."})
        }, "optional": {
            "image_1": ("IMAGE",),
            "image_2": ("IMAGE",),
            "video_url": ("STRING", {"default": "", "tooltip": "URL of a reference video for omni generation."}),
            "sound": ("BOOLEAN", {"default": True, "tooltip": "Generate sound with the video. Always off when a reference video is used."}),
            "element_ids": ("STRING", {"default": "", "tooltip": "Element IDs from the Kling element library (see Create Element), comma separated. Reference them in the prompt as <<<element_1>>> (@element_1 for kling-4.0)."}),
            "shot_list": ("STRING", {"default": "", "multiline": True, "tooltip": "Multi-shot storyboard, one shot per line as 'seconds|prompt' (up to 6 shots; seconds must add up to duration). Leave blank for a single shot."}),
            "video_refer_type": (["base", "feature"], {"default": "base", "tooltip": "How the reference video is used: base = the video to edit, feature = a style/camera/next-shot reference."}),
            "keep_original_sound": (KEEP_SOUND_CHOICES, {"default": "default", "tooltip": "Keep the reference video's original audio. 'default' leaves it to Kling. For kling-4.0 only 'yes' is sent (audio = original)."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, prompt, model_name, duration, aspect_ratio, mode, image_1=None, image_2=None, video_url=None,
                 sound=True, element_ids="", shot_list="", video_refer_type="base", keep_original_sound="default"):
        client = _make_client(auth)
        if model_name in KLING4_VIDEO_MODELS:
            _require_api_key(client, "Kling 4.0")
            _kling4_unsupported(shot_list=shot_list)
            contents = [{"type": "prompt", "text": _kling4_prompt(prompt)}]
            for n, image in enumerate((image_1, image_2), 1):
                if image is not None:
                    contents.append({"type": "refer_image", "url": tensor_to_base64_string(image), "id": f"image_{n}"})
            if video_url and video_url.strip():
                contents.append({"type": "base_video" if video_refer_type == "base" else "feature_video", "url": video_url.strip(), "id": "video_1"})
            for n, element in enumerate(_element_list(element_ids), 1):
                contents.append({"type": "element", "element_id": element["element_id"], "id": f"element_{n}"})
            task_id = client.kling4_omni_video(model_name, contents, _kling4_resolution(model_name, mode), aspect_ratio, duration,
                                               audio="original" if keep_original_sound == "yes" else None)
            res = client.poll_task("/tasks", task_id)
            url = _extract_video_url(res)
            path, name = download_to_output(url)
            return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)
        # K2: Build image/video lists from optional inputs instead of empty []
        images = []
        if image_1 is not None:
            images.append({"image_url": tensor_to_base64_string(image_1)})
        if image_2 is not None:
            images.append({"image_url": tensor_to_base64_string(image_2)})
        videos = []
        if video_url and video_url.strip():
            videos.append({
                "video_url": video_url.strip(), "refer_type": video_refer_type,
                "keep_original_sound": None if keep_original_sound == "default" else keep_original_sound,
            })
        multi_shot_type, multi_prompt = _build_multi_shot(shot_list)
        task_id = client.omni_video(
            model_name, normalize_prompts(prompt), images, videos, aspect_ratio, duration, mode=mode,
            multi_prompt=multi_prompt, shot_type=multi_shot_type,
            sound="on" if sound and not videos else "off", elements=_element_list(element_ids))
        res = client.poll_task("/v1/videos/omni-video", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_VideoExtend(AlwaysExecuteMixin):
    """Extend an existing Kling video by appending more frames."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "video_id": ("STRING", {"default": "", "forceInput": True, "tooltip": "ID of the video to extend (from a previous generation). Kling can only extend videos made by kling-v1, kling-v1-5 and kling-v1-6, within 30 days."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Prompt for the extended portion."}),
            "negative_prompt": ("STRING", {"default": "", "tooltip": "Things to avoid in the extended video."}),
            "cfg_scale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Classifier-free guidance scale."})
        }, "optional": {"video": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, video_id, prompt, negative_prompt="", cfg_scale=0.5, video=None):
        client = _make_client(auth)
        task_id = client.extend_video(video_id, normalize_prompts(prompt), negative_prompt, cfg_scale)
        res = client.poll_task("/v1/videos/video-extend", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_LipSync(AlwaysExecuteMixin):
    """Standard Lip-Sync: sync lips to audio (audio2video) or generated TTS (text2video)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "video_url": ("STRING", {"default": "", "tooltip": "URL of the source video for lip-sync."}),
            "mode": (["audio2video", "text2video"], {"default": "audio2video", "tooltip": "audio2video syncs to provided audio; text2video generates speech from text via Kling voice."})
        }, "optional": {
            "audio": ("AUDIO", {"tooltip": "audio2video mode: ComfyUI audio to sync with the video."}),
            "audio_url": ("STRING", {"default": "", "tooltip": "audio2video mode: alternative URL of audio."}),
            "text": ("STRING", {"default": "", "multiline": True, "tooltip": "text2video mode: text to speak. Required if mode=text2video."}),
            "voice_id": ("STRING", {"default": "girlfriend_4_speech02", "tooltip": "text2video mode: Kling voice ID. Use Voice Selector node."}),
            "voice_speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.1, "tooltip": "text2video mode: speech speed."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, video_url, mode, audio=None, audio_url=None,
                 text="", voice_id="girlfriend_4_speech02", voice_speed=1.0):
        client = _make_client(auth)

        # Validate based on mode
        if mode == "text2video":
            if not text or not text.strip():
                raise ValueError("LipSync text2video mode requires a non-empty 'text' input.")
            audio_b64 = None
            audio_url_val = None
            text_val = text.strip()
        else:  # audio2video
            if (audio is None) and (not audio_url or not audio_url.strip()):
                raise ValueError("LipSync audio2video mode requires either 'audio' or 'audio_url'.")
            audio_b64 = audio_to_base64_string(audio) if audio is not None else None
            audio_url_val = audio_url if audio_url else None
            text_val = None

        # K-FIX v2.1: voice_speed is None in audio2video mode (was 1.0 which
        # Kling can reject as an unexpected param in audio2video flow).
        task_id = client.lip_sync(
            video_url,
            audio_url=audio_url_val,
            audio_b64=audio_b64,
            text=text_val,
            voice_id=voice_id if mode == "text2video" else None,
            voice_speed=voice_speed if mode == "text2video" else None,
            mode=mode,
        )
        res = client.poll_task("/v1/videos/lip-sync", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_AvatarGen(AlwaysExecuteMixin):
    """Generate an avatar (digital human) video from an image and optional audio."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image": ("IMAGE",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional text prompt for the avatar animation."}),
            "mode": (MODES, {"default": "pro", "tooltip": "Generation mode."})
        }, "optional": {
            "audio": ("AUDIO",),
            "audio_url": ("STRING", {"default": "", "tooltip": "URL of audio for the avatar to speak."})
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, image, prompt, mode, audio=None, audio_url=None):
        client = _make_client(auth)
        audio_b64 = audio_to_base64_string(audio, target_sr=TARGET_SAMPLE_RATE) if audio is not None else None

        task_id = client.avatar(
            image_b64=tensor_to_base64_string(image),
            audio_url=audio_url or None,
            audio_b64=audio_b64,
            prompt=prompt,
            mode=mode
        )
        res = client.poll_task("/v1/videos/avatar/image2video", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_AdvancedLipSync(AlwaysExecuteMixin):
    """Advanced Lip-Sync with face detection and per-face audio control."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "video_url": ("STRING", {"default": "", "tooltip": "URL of the source video."}),
            "audio_url": ("STRING", {"default": "", "tooltip": "URL of the audio to sync."}),
            "face_index": ("INT", {"default": 0, "min": 0, "max": 10, "tooltip": "Index of the detected face to sync (0 = first face)."}),
            "volume": ("INT", {"default": 10, "min": 0, "max": 100, "tooltip": "Volume of the synced audio. 10 = normal; Kling caps the gain at 2x (20)."})
        }, "optional": {
            "sound_start_time": ("INT", {"default": 0, "min": 0, "max": 3600000, "tooltip": "Start of the audio crop in ms."}),
            "sound_end_time": ("INT", {"default": 0, "min": 0, "max": 3600000, "tooltip": "End of the audio crop in ms. 0 = the full audio length (measured by downloading the audio, which only works for audio made by Kling; set this for audio hosted elsewhere)."}),
            "sound_insert_time": ("INT", {"default": 0, "min": 0, "max": 3600000, "tooltip": "Where in the video (ms) the audio is inserted. 0 = when the selected face first appears."}),
            "audio": ("AUDIO", {"tooltip": "Audio to sync, sent with the request instead of audio_url (2-60 s). Use this for audio made in the workflow, e.g. TTS."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, video_url, audio_url, face_index=0, volume=10, sound_start_time=0, sound_end_time=0, sound_insert_time=0, audio=None):
        client = _make_client(auth)
        if audio is None and not sound_end_time:
            try:
                _check_result_url(audio_url)
            except ValueError as e:
                raise ValueError(f"{e} Connect the audio input or set sound_end_time (ms).") from None

        print("[KLING] Identifying face in video...")
        ident_res = client.identify_face(video_url=video_url)
        session_id = ident_res.get("session_id")
        if not session_id:
            raise Exception(f"Kling face identification returned no session_id. Response: {ident_res}")
        faces = ident_res.get("face_data", [])

        if not faces:
            raise Exception("Kling Error: No faces detected in the provided video for Lip-Sync.")

        idx = min(face_index, len(faces) - 1)
        face_id = faces[idx].get("face_id")
        if not face_id:
            raise Exception(f"Kling face at index {idx} has no face_id. Face data: {faces[idx]}")
        print(f"[KLING] Selected face ID: {face_id} from {len(faces)} detected face(s).")

        if audio is not None:
            sound_file = audio_to_base64_string(audio)
            clip = audio
        else:
            sound_file = audio_url
            clip = None
        if not sound_end_time:
            if clip is None:
                path, _ = download_to_output(audio_url, ext="mp3", directory=folder_paths.get_temp_directory())
                try:
                    clip = load_audio_to_tensor(path)
                finally:
                    os.remove(path)
            sound_end_time = int(clip["waveform"].shape[-1] / clip["sample_rate"] * 1000)
            if audio is not None:  # audio_to_base64_string loops short clips and trims long ones
                sound_end_time = int(min(max(sound_end_time, MIN_AUDIO_DURATION * 1000), MAX_AUDIO_DURATION * 1000))
            if sound_end_time < 2000:
                raise ValueError("Kling Advanced Lip Sync could not measure the audio length. Set sound_end_time (ms).")
        sound_insert_time = sound_insert_time or faces[idx].get("start_time", 0)

        task_id = client.advanced_lip_sync(session_id, face_id, sound_file, sound_start_time, sound_end_time, sound_insert_time, volume=min(volume / 10.0, 2.0))
        res = client.poll_task("/v1/videos/advanced-lip-sync", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


# ============================================================
# Core Features (Image)
# ============================================================

class KlingDirect_ImageGen(AlwaysExecuteMixin):
    """Generate images from text using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the image to generate."}),
            "negative_prompt": ("STRING", {"default": "", "tooltip": "Things to avoid in the generated image."}),
            "model_name": (["kling-v3", "kling-v2-1", KLING4_IMAGE_MODEL], {"default": "kling-v3", "tooltip": "Kling image model version. kling-4.0 needs an API key and ignores negative_prompt."}),
            "aspect_ratio": (IMAGE_ASPECT_RATIOS, {"default": "1:1", "tooltip": "Output image aspect ratio."}),
            "resolution": (OMNI_IMAGE_RESOLUTIONS, {"default": "1k", "tooltip": "Output resolution: 1k (~1024px) or 2k (~2048px). 4k and 8k are for kling-4.0; kling-4.0 has no 1k and uses 2k instead."}),
            "fidelity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Not used: the Kling image API no longer accepts this value for the available models."}),
            "n": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Number of images to generate (1-9)."})
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, prompt, negative_prompt, model_name, aspect_ratio, resolution, fidelity, n=1):
        client = _make_client(auth)
        if model_name == KLING4_IMAGE_MODEL:
            _require_api_key(client, "Kling Image 4.0")
            contents = [{"type": "prompt", "text": _kling4_prompt(prompt)}]
            task_id = client.kling4_image(contents, "2k" if resolution == "1k" else resolution, aspect_ratio, n)
            endpoint = "/tasks"
        else:
            task_id = client.image_generation(model_name, normalize_prompts(prompt), aspect_ratio, n, resolution, negative_prompt)
            endpoint = "/v1/images/generations"
        res = client.poll_task(endpoint, task_id)
        if n > 1:
            images = _task_images(res)
            imgs = [download_to_tensor(img["url"]) for img in images]
            url = images[0].get("url", "")
            return (torch.cat(imgs, dim=0), url, task_id)
        url = _extract_image_url(res)
        return (download_to_tensor(url), url, task_id)


class KlingDirect_ImageOmni(AlwaysExecuteMixin):
    """Generate images using Kling Omni Image model with reference images."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text prompt for omni image generation. Use @image1 to reference input."}),
            "image_1": ("IMAGE",),
            "aspect_ratio": (OMNI_IMAGE_ASPECT_RATIOS, {"default": "1:1", "tooltip": "Output aspect ratio. 'auto' lets Kling choose from the inputs."}),
            "resolution": (OMNI_IMAGE_RESOLUTIONS, {"default": "1k", "tooltip": "Output resolution."})
        }, "optional": {
            "model_name": (["kling-image-o1", "kling-v3-omni", KLING4_IMAGE_MODEL], {"default": "kling-image-o1", "tooltip": "Omni image model. 4k needs kling-v3-omni or kling-4.0; 8k is for kling-4.0 (an API key is required, and it has no 1k: 1k uses 2k)."}),
            "element_ids": ("STRING", {"default": "", "tooltip": "Element IDs from the Kling element library (see Create Element), comma separated."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, prompt, image_1, aspect_ratio, resolution, model_name="kling-image-o1", element_ids=""):
        client = _make_client(auth)
        if model_name == KLING4_IMAGE_MODEL:
            _require_api_key(client, "Kling Image 4.0")
            contents = [{"type": "prompt", "text": _kling4_prompt(prompt)}, {"type": "refer_image", "url": tensor_to_base64_string(image_1), "id": "image_1"}]
            for n, element in enumerate(_element_list(element_ids), 1):
                contents.append({"type": "element", "element_id": element["element_id"], "id": f"element_{n}"})
            task_id = client.kling4_image(contents, "2k" if resolution == "1k" else resolution, aspect_ratio)
            endpoint = "/tasks"
        else:
            task_id = client.omni_image(model_name, normalize_prompts(prompt), [{"image": tensor_to_base64_string(image_1)}], elements=_element_list(element_ids), aspect_ratio=aspect_ratio, resolution=resolution)
            endpoint = "/v1/images/omni-image"
        res = client.poll_task(endpoint, task_id)
        url = _extract_image_url(res)
        return (download_to_tensor(url), url, task_id)


class KlingDirect_ImageExtend(AlwaysExecuteMixin):
    """Extend/outpaint an image using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image_id": ("STRING", {"default": "", "forceInput": True, "tooltip": "URL of the image to extend. Leave blank and connect `image` to extend an image tensor."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Prompt for the extended area."}),
            "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1", "tooltip": "Target aspect ratio for the extended image (used when all four expansion ratios are 0). The image is padded evenly on both sides."})
        }, "optional": {
            "image": ("IMAGE",),
            "up_expansion_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Expand upwards, as a multiple of the image height."}),
            "down_expansion_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Expand downwards, as a multiple of the image height."}),
            "left_expansion_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Expand leftwards, as a multiple of the image width."}),
            "right_expansion_ratio": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Expand rightwards, as a multiple of the image width."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, image_id, prompt, aspect_ratio, image=None, up_expansion_ratio=0.0, down_expansion_ratio=0.0,
                 left_expansion_ratio=0.0, right_expansion_ratio=0.0):
        client = _make_client(auth)
        source = image_id.strip() or tensor_to_base64_string(image)
        if not source:
            raise ValueError("Kling Image Extend requires an image URL (image_id) or an image input.")
        ratios = (up_expansion_ratio, down_expansion_ratio, left_expansion_ratio, right_expansion_ratio)
        if not any(ratios):
            if image is None:
                raise ValueError("Kling Image Extend needs the `image` input (or explicit expansion ratios) to reach an aspect ratio.")
            ratios = _expansion_ratios(image.shape[-2], image.shape[-3], aspect_ratio)
        task_id = client.extend_image(source, *ratios, prompt=normalize_prompts(prompt))
        res = client.poll_task("/v1/images/editing/expand", task_id)
        url = _extract_image_url(res)
        return (download_to_tensor(url), url, task_id)


class KlingDirect_VirtualTryOn(AlwaysExecuteMixin):
    """Virtual try-on: apply clothing from one image to a person in another."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "human_image": ("IMAGE",),
            "cloth_image": ("IMAGE",),
            "model_name": (["kolors-virtual-try-on-v1", "kolors-virtual-try-on-v1-5"], {"default": "kolors-virtual-try-on-v1", "tooltip": "Virtual try-on model. v1-5 also accepts an upper + lower combination image."})
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, human_image, cloth_image, model_name):
        client = _make_client(auth)
        task_id = client.virtual_try_on(tensor_to_base64_string(human_image), tensor_to_base64_string(cloth_image), model_name=model_name)
        res = client.poll_task("/v1/images/kolors-virtual-try-on", task_id)
        url = _extract_image_url(res)
        return (download_to_tensor(url), url, task_id)


class KlingDirect_MultiShot(AlwaysExecuteMixin):
    """Generate multi-shot consistent images (up to 6 shots) from a single prompt."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "tooltip": "Overall scene/character description for consistency across shots."}),
            "shot_1_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 1 (required)."}),
            "aspect_ratio": (ASPECT_RATIOS, {"default": "1:1", "tooltip": "Aspect ratio for all generated shots."})
        }, "optional": {
            "shot_2_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 2."}),
            "shot_3_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 3."}),
            "shot_4_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 4."}),
            "shot_5_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 5."}),
            "shot_6_prompt": ("STRING", {"default": "", "tooltip": "Prompt for shot 6."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, prompt, shot_1_prompt, aspect_ratio, shot_2_prompt="", shot_3_prompt="", shot_4_prompt="", shot_5_prompt="", shot_6_prompt=""):
        client = _make_client(auth)
        shots = [{"prompt": shot_1_prompt}]
        for sp in [shot_2_prompt, shot_3_prompt, shot_4_prompt, shot_5_prompt, shot_6_prompt]:
            if sp and sp.strip():
                shots.append({"prompt": sp.strip()})
        task_id = client.multi_shot_image("kling-image-o1", prompt, shots, aspect_ratio=aspect_ratio)
        res = client.poll_task("/v1/images/ai-multi-shot", task_id)
        url = _extract_image_url(res)
        imgs = [download_to_tensor(img["url"]) for img in _task_images(res)]
        return (torch.cat(imgs, dim=0), url, task_id)


# ============================================================
# Core Features (Audio & Effects)
# ============================================================

class KlingDirect_AudioGenerate(AlwaysExecuteMixin):
    """Generate audio from a text prompt using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the audio to generate."}),
            "duration": ("INT", {"default": 5, "min": 3, "max": 10, "tooltip": "Audio duration in seconds (Kling supports 3-10)."})
        }}
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio", "audio_file", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Audio"

    def generate(self, auth, prompt, duration=5):
        client = _make_client(auth)
        task_id = client.text_to_audio(prompt, duration)
        res = client.poll_task("/v1/audio/text-to-audio", task_id)
        # K1: Fixed -- was calling _extract_video_url, now calls _extract_audio_url
        url = _extract_audio_url(res)
        path, name = download_to_output(url, ext="mp3")
        return (load_audio_to_tensor(path), name, url, task_id)


class KlingDirect_TTS(AlwaysExecuteMixin):
    """Text-to-Speech using Kling AI voices.

    v2.1: now exposes voice_speed and voice_language (parity with TTSAdvanced)
    so users don't have to learn two nodes for basic TTS.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "text": ("STRING", {"default": "", "multiline": True, "tooltip": "Text to convert to speech."}),
            "voice_id": ("STRING", {"default": "girlfriend_4_speech02", "tooltip": "Voice ID (use Voice Selector node or a cloned voice_id)."}),
            "voice_speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.1, "tooltip": "Speech speed multiplier (0.5 = slow, 2.0 = fast)."}),
            "voice_language": (["en", "zh"], {"default": "en", "tooltip": "Voice language: en or zh."}),
        }}
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio", "audio_file", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Audio"

    def generate(self, auth, text, voice_id, voice_speed=1.0, voice_language="en"):
        client = _make_client(auth)
        res = client.tts(text, voice_id, voice_speed, voice_language)
        url = _extract_audio_url(res)
        path, name = download_to_output(url, ext="mp3")
        return (load_audio_to_tensor(path), name, url, res.get("task_id", ""))


class KlingDirect_VideoToAudio(AlwaysExecuteMixin):
    """Extract/generate audio from a video URL using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "video_url": ("STRING", {"default": "", "tooltip": "URL of the video to extract audio from."})
        }, "optional": {
            "sound_effect_prompt": ("STRING", {"default": "", "tooltip": "Describe the sound effects to generate (max 200 characters)."}),
            "bgm_prompt": ("STRING", {"default": "", "tooltip": "Describe the background music to generate (max 200 characters)."}),
            "asmr_mode": ("BOOLEAN", {"default": False, "tooltip": "Enhance fine-grained sound detail for immersive ASMR-style content."}),
        }}
    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Audio"

    def generate(self, auth, video_url, sound_effect_prompt="", bgm_prompt="", asmr_mode=False):
        client = _make_client(auth)
        task_id = client.video_to_audio(video_url, sound_effect_prompt or None, bgm_prompt or None, asmr_mode or None)
        res = client.poll_task("/v1/audio/video-to-audio", task_id)
        url = _extract_audio_url(res)
        return (download_audio_to_tensor(url), url, task_id)


class KlingDirect_Upscale(AlwaysExecuteMixin):
    """Upscale an image or video using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "type": (["image", "video"], {"default": "image", "tooltip": "Whether to upscale an image or video."}),
            "target_id": ("STRING", {"default": "", "forceInput": True, "tooltip": "ID of the image or video to upscale (from a previous generation)."}),
            "model_name": (UPSCALE_MODELS, {"default": "kling-v1", "tooltip": "Upscale model version."})
        }, "optional": {
            "video_url": ("STRING", {"default": "", "tooltip": "URL of the video (required for video upscale)."})
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("media", "media_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Effects"

    def generate(self, auth, type, target_id, model_name="kling-v1", video_url=None):
        client = _make_client(auth)
        if type == "image":
            task_id = client.upscale_image(target_id, model_name=model_name)
            res = client.poll_task("/v1/images/upscale", task_id)
            url = _extract_image_url(res)
            # Clone the empty audio tensor so downstream mutation doesn't corrupt the shared singleton
            empty_audio = {"waveform": EMPTY_AUDIO["waveform"].clone(), "sample_rate": EMPTY_AUDIO["sample_rate"]}
            return (download_to_tensor(url), "", empty_audio, url, task_id)
        task_id = client.upscale_video(target_id, video_url, model_name=model_name)
        res = client.poll_task("/v1/videos/upscale", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_MotionControl(AlwaysExecuteMixin):
    """Apply motion from a reference video to an image using Kling AI."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image": ("IMAGE",),
            "video_url": ("STRING", {"default": "", "tooltip": "URL of the reference motion video."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional text prompt to guide the motion-controlled generation."}),
            "model_name": (MOTION_CONTROL_MODELS, {"default": "kling-v2-6", "tooltip": "Kling model for motion control."}),
            "mode": (MODES, {"default": "pro", "tooltip": "Generation mode: 'pro' for higher quality, 'std' for faster."}),
            "character_orientation": (["image", "video"], {"default": "image", "tooltip": "Whether to use the character orientation from the image or the reference video."})
        }, "optional": {
            "keep_original_sound": (KEEP_SOUND_CHOICES, {"default": "default", "tooltip": "Keep the reference video's original audio. 'default' leaves it to Kling."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, image, video_url, prompt="", model_name="kling-v2-6", mode="pro", character_orientation="image", keep_original_sound="default"):
        client = _make_client(auth)
        task_id = client.motion_control(model_name, tensor_to_base64_string(image), video_url, prompt=prompt, character_orientation=character_orientation, mode=mode,
                                        keep_original_sound=None if keep_original_sound == "default" else keep_original_sound)
        res = client.poll_task("/v1/videos/motion-control", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


# ============================================================
# New/Advanced Nodes
# ============================================================

class KlingDirect_VoiceClone(AlwaysExecuteMixin):
    """Create a custom voice from an audio URL. Returns a reusable voice_id for TTS."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"auth": ("KLING_AUTH",)},
                "optional": {
                    "audio": ("AUDIO", {"tooltip": "Not supported: Kling needs a URL. Use audio_url."}),
                    "audio_url": ("STRING", {"default": "", "tooltip": "URL of a clean, single-speaker sample (.mp3/.wav/.mp4/.mov, 5-30 seconds)."}),
                    "voice_name": ("STRING", {"default": "kling_voice", "tooltip": "Name for the new voice (max 20 characters)."}),
                }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("voice_id",)
    FUNCTION = "clone"
    CATEGORY = "Kling AI/Audio"

    def clone(self, auth, audio=None, audio_url=None, voice_name="kling_voice"):
        client = _make_client(auth)
        if not audio_url or not audio_url.strip():
            raise ValueError("Voice Clone requires audio_url: the Kling custom-voice API only accepts a URL, not raw audio.")
        task_id = client.create_voice(voice_name, audio_url.strip())
        res = client.poll_task("/v1/general/custom-voices", task_id)
        voices = (res.get("task_result") or {}).get("voices")
        if not voices:
            raise Exception(f"Kling voice task completed but returned no voices. Response keys: {list(res.keys())}")
        voice_id = voices[0]["voice_id"]
        print(f"[KLING] Voice cloned successfully! voice_id: {voice_id}")
        return (voice_id,)


class KlingDirect_TTSAdvanced(AlwaysExecuteMixin):
    """Text-to-Speech with voice speed control and optional cloned voice."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "text": ("STRING", {"default": "", "multiline": True, "tooltip": "Text to convert to speech."}),
            "voice_id": ("STRING", {"default": "girlfriend_4_speech02", "tooltip": "Voice ID (use Voice Selector or Voice Clone)."}),
            "voice_speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.1, "tooltip": "Speech speed multiplier (0.5 = slow, 2.0 = fast)."}),
            "voice_language": ("STRING", {"default": "en", "tooltip": "Voice language code (en, zh, etc.)."})
        }}
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio", "audio_file", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Audio"

    def generate(self, auth, text, voice_id, voice_speed, voice_language="en"):
        client = _make_client(auth)
        res = client.tts(text, voice_id, voice_speed, voice_language)
        url = _extract_audio_url(res)
        path, name = download_to_output(url, ext="mp3")
        return (load_audio_to_tensor(path), name, url, res.get("task_id", ""))


class KlingDirect_VideoEffects(AlwaysExecuteMixin):
    """Apply video effects (e.g., hug, kiss, heart) to one or two images."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image_1": ("IMAGE",),
            "effect_scene": ("STRING", {"default": "hug_pro", "tooltip": "Effect to apply, e.g. hug_pro, kiss_pro (two images) or pet_dance (one image). The plain hug, kiss and fight effects were discontinued. See the Kling Video Effects Center for the full list."}),
            "model_name": (["kling-v1", "kling-v1-5"], {"default": "kling-v1", "tooltip": "Not used: the Kling effects API no longer takes a model."}),
            "duration": (["5", "10"], {"default": "5", "tooltip": "Not used: the Kling effects API no longer takes a duration."}),
            "mode": (MODES, {"default": "std", "tooltip": "Not used: the Kling effects API no longer takes a mode."})
        }, "optional": {"image_2": ("IMAGE",)}}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Effects"

    def generate(self, auth, image_1, effect_scene, model_name, duration, mode, image_2=None):
        client = _make_client(auth)
        images = [tensor_to_base64_string(image_1)]
        if image_2 is not None:
            images.append(tensor_to_base64_string(image_2))
        task_id = client.video_effects(effect_scene, images)
        res = client.poll_task("/v1/videos/effects", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_EffectTemplates(AlwaysExecuteMixin):
    """Fetch available video effect templates from Kling."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"auth": ("KLING_AUTH",)}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("templates_json",)
    FUNCTION = "fetch"
    CATEGORY = "Kling AI/Effects"

    def fetch(self, auth):
        client = _make_client(auth)
        res = client.effect_templates()
        data = res.get("data", res)
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
        print(f"[KLING] Found effect templates:\n{formatted[:500]}...")
        return (formatted,)


class KlingDirect_ImageRecognize(AlwaysExecuteMixin):
    """Segment an image into subject, head, face and clothing regions with Kling's recognition API."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image": ("IMAGE",)
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("description", "task_id")
    FUNCTION = "recognize"
    CATEGORY = "Kling AI/Image"

    def recognize(self, auth, image):
        client = _make_client(auth)
        res = client.image_recognize(tensor_to_base64_string(image))
        description = json.dumps(res.get("task_result", {}), indent=2)
        print(f"[KLING] Image recognized: {description[:200]}...")
        return (description, res.get("task_id", ""))


class KlingDirect_FastVideoSaver:
    """Download video directly from URL to output folder WITHOUT loading into tensor.
    Avoids OOM for large/long videos. Returns the saved file path."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "url": ("STRING", {"default": "", "forceInput": True, "tooltip": "URL returned by a Kling node, to download and save."}),
            "filename_prefix": ("STRING", {"default": "kling_fast", "tooltip": "Prefix for the saved filename."})
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("file_path", "filename")
    FUNCTION = "save"
    CATEGORY = "Kling AI/Config"
    OUTPUT_NODE = True

    def save(self, url, filename_prefix):
        if not url:
            raise ValueError("FastVideoSaver requires a URL.")
        url = _check_result_url(url)
        safe_prefix = _sanitize_filename(filename_prefix)
        output_dir = folder_paths.get_output_directory()

        filename = f"{safe_prefix}_{uuid.uuid4().hex[:8]}{_safe_extension(urlparse(url).path, '.mp4')}"
        file_path = os.path.join(output_dir, filename)

        print(f"[KLING] Fast-saving to: {filename}")
        last_err = None
        for attempt in range(3):
            try:
                _download_to_file(url, file_path)
                size_mb = os.path.getsize(file_path) / (1024 * 1024)
                print(f"[KLING] Saved: {filename} ({size_mb:.1f} MB)")
                return (file_path, filename)
            except (requests.exceptions.RequestException, OSError) as e:
                last_err = e
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                except OSError:
                    pass
                if attempt < 2:
                    time.sleep(2 * (2 ** attempt))
        raise RuntimeError(f"FastVideoSaver failed after 3 attempts: {last_err}")


# ============================================================
# v2.1 New Nodes
# ============================================================

class KlingDirect_RegionSelector:
    """Pick the Kling API region (Singapore / China / US). Wraps an auth into a new
    auth with `base_url` set so the downstream client connects to the chosen
    regional gateway."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "region": (list(KLING_REGIONS.keys()), {"default": "singapore", "tooltip": "Kling API region."}),
        }}
    RETURN_TYPES = ("KLING_AUTH",)
    RETURN_NAMES = ("auth",)
    FUNCTION = "select"
    CATEGORY = "Kling AI/Config"

    def select(self, auth, region):
        new_auth = dict(auth)
        new_auth["base_url"] = KLING_REGIONS[region]
        return (new_auth,)


class KlingDirect_CameraPreset:
    """Pre-configured camera movements. Outputs a KLING_CAMERA dict directly."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "preset": (list(CAMERA_PRESETS.keys()), {"default": "none", "tooltip": "Camera-movement preset. Wire into TextToVideo / ImageToVideo."}),
            "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.1, "tooltip": "Multiplier on the preset's axis value (1.0 = preset default)."}),
        }}
    RETURN_TYPES = ("KLING_CAMERA",)
    RETURN_NAMES = ("camera_control",)
    FUNCTION = "build"
    CATEGORY = "Kling AI/Config"

    def build(self, preset, intensity=1.0):
        cam_type, raw_cfg = CAMERA_PRESETS[preset]
        # Build the full 6-axis config (zeros for unused axes) then scale active axis.
        cfg = {"horizontal": 0.0, "vertical": 0.0, "pan": 0.0, "tilt": 0.0, "roll": 0.0, "zoom": 0.0}
        for k, v in raw_cfg.items():
            cfg[k] = float(v) * float(intensity)
        return ({"type": cam_type, "config": cfg},)


class KlingDirect_AspectRatioPicker:
    """Given an IMAGE, output the closest valid Kling aspect_ratio string.
    Useful for I2V pipelines where you want the output ratio to match the input.
    """
    _RATIOS = {"16:9": 16/9, "9:16": 9/16, "1:1": 1.0, "3:2": 3/2, "2:3": 2/3, "4:3": 4/3, "3:4": 3/4}

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = (list(_RATIOS.keys()), "STRING")
    RETURN_NAMES = ("aspect_ratio", "info")
    FUNCTION = "pick"
    CATEGORY = "Kling AI/Config"

    def pick(self, image):
        if image.dim() == 4:
            image = image[0]
        h, w, _ = image.shape
        ratio = float(w) / float(h) if h > 0 else 1.0
        # Find closest
        best = min(self._RATIOS.items(), key=lambda kv: abs(kv[1] - ratio))
        info = f"{w}x{h} ratio={ratio:.3f} -> {best[0]} ({best[1]:.3f})"
        return (best[0], info)


class KlingDirect_CostEstimator:
    """Estimate Kling credit cost for a generation. Pure local — no API call."""
    # Heuristic credit table (5s duration, std mode = base). pro = 2x.
    # Numbers are approximate published Kling pricing as of 2026-05; users
    # should verify in their dashboard.
    _T2V_BASE = {
        "kling-v3": 35, "kling-v2-6": 30, "kling-v2-master": 50, "kling-v2-5-turbo": 25, "kling-v1-6": 20,
    }
    _IMAGE_BASE = {"kling-v3": 4, "kling-image-o1": 5}

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "kind": (["text2video", "image2video", "image", "tts", "upscale_image", "upscale_video"], {"default": "text2video"}),
            "model_name": ("STRING", {"default": "kling-v3"}),
            "duration_sec": ("INT", {"default": 5, "min": 1, "max": 60}),
            "mode": (["pro", "std"], {"default": "pro"}),
            "n": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Number of images (only used for kind=image)."}),
        }}
    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("estimated_credits", "info")
    FUNCTION = "estimate"
    CATEGORY = "Kling AI/Config"

    def estimate(self, kind, model_name, duration_sec, mode, n=1):
        mode_mult = 2.0 if mode == "pro" else 1.0
        if kind in ("text2video", "image2video"):
            base = self._T2V_BASE.get(model_name, 30)
            cost = int(base * mode_mult * (duration_sec / 5.0))
        elif kind == "image":
            base = self._IMAGE_BASE.get(model_name, 4)
            cost = int(base * n)
        elif kind == "tts":
            # ~1 credit per 5s of speech
            cost = max(1, duration_sec // 5)
        elif kind == "upscale_image":
            cost = 6
        elif kind == "upscale_video":
            cost = int(15 * (duration_sec / 5.0))
        else:
            cost = 0
        info = f"~{cost} credits (model={model_name}, mode={mode}, dur={duration_sec}s, n={n}). Heuristic — verify in dashboard."
        return (cost, info)


class KlingDirect_TaskStatus(AlwaysExecuteMixin):
    """One-shot task status check (no polling, no download). Returns the raw
    status JSON so you can chain async workflows."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "endpoint": (TASK_ENDPOINTS, {"default": "/v1/videos/text2video", "tooltip": "The endpoint the task was submitted to."}),
            "task_id": ("STRING", {"default": "", "forceInput": True, "tooltip": "Task ID returned from a previous generation node."}),
        }}
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("status", "result_json", "task_id")
    FUNCTION = "check"
    CATEGORY = "Kling AI/Config"

    def check(self, auth, endpoint, task_id):
        if endpoint not in TASK_ENDPOINTS:
            raise ValueError("Kling: unknown task endpoint")
        client = _make_client(auth)
        res = client.get_task_status(endpoint, task_id)
        data = res.get("data", {}) or {}
        status = data.get("task_status", "unknown")
        for kind in ("videos", "images", "audios"):
            _note_result_hosts((data.get("task_result") or {}).get(kind) or [])
        return (status, json.dumps(data, indent=2, default=str)[:8000], task_id)


class KlingDirect_LipSyncFromUrl(AlwaysExecuteMixin):
    """Convenience: submit a lip-sync task using URLs only (video + audio).
    Skips the local download/upload roundtrip if both are already hosted."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "video_url": ("STRING", {"default": "", "tooltip": "Public URL of the source video."}),
            "audio_url": ("STRING", {"default": "", "tooltip": "Public URL of the audio (mp3/wav)."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, video_url, audio_url):
        if not video_url.strip() or not audio_url.strip():
            raise ValueError("LipSyncFromUrl requires both video_url and audio_url.")
        client = _make_client(auth)
        task_id = client.lip_sync(video_url.strip(), audio_url=audio_url.strip(), mode="audio2video")
        res = client.poll_task("/v1/videos/lip-sync", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_KeyframeVideo(AlwaysExecuteMixin):
    """Image-to-Video with both START and END frame (Kling's image_tail feature).
    Produces an interpolated video between the two keyframes."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "start_image": ("IMAGE",),
            "end_image": ("IMAGE",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional motion description."}),
            "negative_prompt": ("STRING", {"default": ""}),
            "model_name": (VIDEO_MODELS_I2V, {"default": "kling-v3"}),
            "duration": (VIDEO_DURATIONS, {"default": "5", "tooltip": "Video duration in seconds. Supported range varies by model (kling-v3 supports 3-15, kling-4.0 3-30, kling-4.0-flash 3-20, kling-4.5-preview 3-45)."}),
            "mode": (MODES, {"default": "pro", "tooltip": "For kling-4.5-preview std makes a 480p draft that Draft to Video can finish; pro = 1080p."}),
            "cfg_scale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
        }, "optional": {
            "camera_control": ("KLING_CAMERA",),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, start_image, end_image, prompt, negative_prompt, model_name, duration, mode, cfg_scale, camera_control=None):
        client = _make_client(auth)
        if model_name in KLING4_FRAME_MODELS:
            _require_api_key(client, model_name)
            _kling4_unsupported(camera_control)
            task_id = client.kling4_image_to_video(model_name, tensor_to_base64_string(start_image), _kling4_prompt(prompt, model_name),
                                                   _kling4_resolution(model_name, mode), duration, tensor_to_base64_string(end_image))
            endpoint = "/tasks"
        else:
            task_id = client.image_to_video(
                model_name, tensor_to_base64_string(start_image), duration,
                normalize_prompts(prompt), tensor_to_base64_string(end_image),
                negative_prompt, cfg_scale, camera_control, mode, "on",
            )
            endpoint = "/v1/videos/image2video"
        res = client.poll_task(endpoint, task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_VideoToFile:
    """Write a ComfyUI IMAGE batch (video frames) to an .mp4 file via cv2.
    Pure local — no API call. Useful for saving Kling output frames as a
    standalone playable file without depending on VideoHelperSuite."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "video": ("IMAGE", {"tooltip": "Image batch where each frame is a video frame."}),
            "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
            "filename_prefix": ("STRING", {"default": "kling_export"}),
            "codec": (["mp4v", "avc1", "MJPG"], {"default": "mp4v", "tooltip": "FourCC codec. mp4v is most compatible; avc1 is H.264 (better, may need extra codecs)."}),
        }}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "write"
    CATEGORY = "Kling AI/Config"
    OUTPUT_NODE = True

    def write(self, video, fps, filename_prefix, codec):
        if video.dim() != 4 or video.shape[0] == 0:
            raise ValueError("VideoToFile expects an IMAGE batch [N,H,W,C] with N>=1.")
        fps = float(fps)
        if not math.isfinite(fps):  # cv2.VideoWriter never returns for infinity
            raise ValueError("VideoToFile: fps must be a finite number.")
        output_dir = folder_paths.get_output_directory()
        os.makedirs(output_dir, exist_ok=True)
        safe = _sanitize_filename(filename_prefix)
        filename = f"{safe}_{uuid.uuid4().hex[:8]}.mp4"
        file_path = os.path.join(output_dir, filename)
        n, h, w, _c = video.shape
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(file_path, fourcc, fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter failed to open with codec={codec}. Try mp4v.")
        try:
            arr = (video.clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            for i in range(n):
                bgr = cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR)
                writer.write(bgr)
        finally:
            writer.release()
        print(f"[KLING] VideoToFile wrote {n} frames @ {fps:g}fps -> {filename}")
        return (file_path,)


class KlingDirect_ApiHealthCheck(AlwaysExecuteMixin):
    """Verify auth + connectivity to Kling by listing resource packages
    (free call). Returns is_healthy + a status message."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"auth": ("KLING_AUTH",)}}
    RETURN_TYPES = ("BOOLEAN", "STRING")
    RETURN_NAMES = ("is_healthy", "status")
    FUNCTION = "check"
    CATEGORY = "Kling AI/Config"

    def check(self, auth):
        try:
            client = _make_client(auth)
            client.account_costs()
            return (True, "Kling API: OK (auth + connectivity verified via /account/costs).")
        except KlingAPIError as e:
            return (False, f"Kling API ERROR: {e}")
        except Exception as e:
            return (False, f"Kling API connection failed: {type(e).__name__}: {e}")


class KlingDirect_VoiceCatalog:
    """Output the preset voice catalog as JSON. Pure local — useful for browsing."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("catalog_json",)
    FUNCTION = "list"
    CATEGORY = "Kling AI/Config"

    def list(self):
        rows = [{"display_name": name, "voice_id": vid, "language": lang}
                for name, (vid, lang) in VOICES_CONFIG.items()]
        return (json.dumps(rows, indent=2, ensure_ascii=False),)


# ============================================================
# Kling 3.0 Turbo, elements, subject angles
# ============================================================

def _require_api_key(client: KlingClient, model: str = "Kling 3.0 Turbo"):
    if not client.api_key:
        raise ValueError(f"{model} needs a Kling API key. Set api_key on the Kling AI Authentication node or the KLING_API_KEY environment variable.")


class KlingDirect_TurboTextToVideo(AlwaysExecuteMixin):
    """Generate video from text with Kling 3.0 Turbo (requires an API key)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the video. Multi-shot format: 'shot 1, 3, words; shot 2, 2, words;' (shot number, seconds, prompt)."}),
            "resolution": (["720p", "1080p"], {"default": "720p", "tooltip": "Output resolution."}),
            "aspect_ratio": (["16:9", "9:16", "1:1"], {"default": "16:9", "tooltip": "Output video aspect ratio."}),
            "duration": ("INT", {"default": 5, "min": 3, "max": 15, "tooltip": "Video duration in seconds."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, prompt, resolution, aspect_ratio, duration):
        client = _make_client(auth)
        _require_api_key(client)
        task_id = client.turbo_text_to_video(normalize_prompts(prompt), resolution, aspect_ratio, duration)
        res = client.poll_task("/tasks", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_TurboImageToVideo(AlwaysExecuteMixin):
    """Animate an image from its first frame with Kling 3.0 Turbo (requires an API key)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "image": ("IMAGE",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional text prompt to guide the video generation from the image."}),
            "resolution": (["720p", "1080p"], {"default": "720p", "tooltip": "Output resolution."}),
            "duration": ("INT", {"default": 5, "min": 3, "max": 15, "tooltip": "Video duration in seconds."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, image, prompt, resolution, duration):
        client = _make_client(auth)
        _require_api_key(client)
        task_id = client.turbo_image_to_video(tensor_to_base64_string(image), normalize_prompts(prompt), resolution, duration)
        res = client.poll_task("/tasks", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_DraftToVideo(AlwaysExecuteMixin):
    """Finish a Kling 4.5 Preview 480p draft as a 1080p video (requires an API key)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "task_id": ("STRING", {"default": "", "tooltip": "Task ID of the kling-4.5-preview draft (mode std) to finish. Paste the ID of the draft you reviewed: a connected Text to Video or Image to Video node makes and bills a new draft on every queue, so mute or remove it."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, task_id):
        client = _make_client(auth)
        _require_api_key(client, KLING45_VIDEO_MODEL)
        draft = client.get_task_status(TASKS_ENDPOINT, task_id)["data"]
        draft_id = _extract_video_id(draft or {})
        if not draft_id:
            raise ValueError(f"Kling: task {task_id} has no video to finish. Use the task_id of a succeeded kling-4.5-preview draft (mode std).")
        new_task_id = client.draft_to_video(draft_id)
        res = client.poll_task(TASKS_ENDPOINT, new_task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, new_task_id)


class KlingDirect_CreateElement(AlwaysExecuteMixin):
    """Create a reusable multi-image element (character, object, scene) in the Kling element library.
    Returns the element_id to pass to Video Omni / Image Omni."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "element_name": ("STRING", {"default": "", "tooltip": "Element name (max 20 characters)."}),
            "element_description": ("STRING", {"default": "", "multiline": True, "tooltip": "Element description (max 100 characters)."}),
            "frontal_image": ("IMAGE", {"tooltip": "Frontal reference image of the element."}),
            "refer_image_1": ("IMAGE", {"tooltip": "Reference image from another angle or a close-up."}),
        }, "optional": {
            "refer_image_2": ("IMAGE",),
            "refer_image_3": ("IMAGE",),
        }}
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("element_id", "task_id")
    FUNCTION = "create"
    CATEGORY = "Kling AI/Config"

    def create(self, auth, element_name, element_description, frontal_image, refer_image_1, refer_image_2=None, refer_image_3=None):
        client = _make_client(auth)
        refers = [tensor_to_base64_string(i) for i in (refer_image_1, refer_image_2, refer_image_3) if i is not None]
        task_id = client.create_element(element_name, element_description, tensor_to_base64_string(frontal_image), refers)
        res = client.poll_task("/v1/general/advanced-custom-elements", task_id)
        elements = (res.get("task_result") or {}).get("elements")
        if not elements:
            raise Exception(f"Kling element task completed but returned no elements. Response keys: {list(res.keys())}")
        return (str(elements[0]["element_id"]), task_id)


class KlingDirect_SubjectAngles(AlwaysExecuteMixin):
    """Generate other-angle views of a subject from its frontal image (Kling AI Multi-Shot)."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "frontal_image": ("IMAGE", {"tooltip": "Frontal image of the subject."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, frontal_image):
        client = _make_client(auth)
        task_id = client.subject_completion(tensor_to_base64_string(frontal_image))
        res = client.poll_task("/v1/general/ai-multi-shot", task_id)
        urls = [img[key] for img in _task_images(res) for key in ("url_1", "url_2", "url_3") if img.get(key)]
        if not urls:
            raise Exception("Kling subject completion finished but returned no image URLs.")
        return (torch.cat([download_to_tensor(u) for u in urls], dim=0), urls[0], task_id)


class KlingDirect_MultiImageToVideo(AlwaysExecuteMixin):
    """Generate video from up to 4 subject reference images with Kling v1.6."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the video."}),
            "image_1": ("IMAGE", {"tooltip": "Subject reference image. Crop to the subject first: Kling does not crop."}),
            "negative_prompt": ("STRING", {"default": "", "tooltip": "Things to avoid in the generated video."}),
            "mode": (MODES, {"default": "std", "tooltip": "Generation mode: 'pro' for higher quality, 'std' for faster/cheaper."}),
            "duration": (["5", "10"], {"default": "5", "tooltip": "Video duration in seconds."}),
            "aspect_ratio": (["16:9", "9:16", "1:1"], {"default": "16:9", "tooltip": "Output video aspect ratio."}),
        }, "optional": {
            "image_2": ("IMAGE",),
            "image_3": ("IMAGE",),
            "image_4": ("IMAGE",),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "video_file", "audio", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Video"

    def generate(self, auth, prompt, image_1, negative_prompt, mode, duration, aspect_ratio, image_2=None, image_3=None, image_4=None):
        client = _make_client(auth)
        images = [tensor_to_base64_string(i) for i in (image_1, image_2, image_3, image_4) if i is not None]
        task_id = client.multi_image_to_video(normalize_prompts(prompt), images, negative_prompt, mode, duration, aspect_ratio)
        res = client.poll_task("/v1/videos/multi-image2video", task_id)
        url = _extract_video_url(res)
        path, name = download_to_output(url)
        return (load_video_to_tensor(path), name, load_audio_to_tensor(path), url, task_id)


class KlingDirect_ReferenceToImage(AlwaysExecuteMixin):
    """Generate images from subject, scene and style reference images with Kling v2.1."""
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "auth": ("KLING_AUTH",),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text description of the image."}),
            "subject_image_1": ("IMAGE", {"tooltip": "Subject reference image. Crop to the subject first: Kling does not crop."}),
            "aspect_ratio": (IMAGE_ASPECT_RATIOS, {"default": "1:1", "tooltip": "Output image aspect ratio."}),
            "n": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Number of images to generate (1-9)."}),
        }, "optional": {
            "subject_image_2": ("IMAGE",),
            "subject_image_3": ("IMAGE",),
            "subject_image_4": ("IMAGE",),
            "scene_image": ("IMAGE", {"tooltip": "Scene reference image."}),
            "style_image": ("IMAGE", {"tooltip": "Style reference image."}),
        }}
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "url", "task_id")
    FUNCTION = "generate"
    CATEGORY = "Kling AI/Image"

    def generate(self, auth, prompt, subject_image_1, aspect_ratio, n, subject_image_2=None, subject_image_3=None,
                 subject_image_4=None, scene_image=None, style_image=None):
        client = _make_client(auth)
        subjects = [tensor_to_base64_string(i) for i in (subject_image_1, subject_image_2, subject_image_3, subject_image_4) if i is not None]
        task_id = client.reference_to_image(normalize_prompts(prompt), subjects, tensor_to_base64_string(scene_image),
                                            tensor_to_base64_string(style_image), n, aspect_ratio)
        res = client.poll_task("/v1/images/multi-image2image", task_id)
        images = _task_images(res)
        return (torch.cat([download_to_tensor(img["url"]) for img in images], dim=0), images[0].get("url", ""), task_id)


# ============================================================
# Registry
# ============================================================

NODE_CLASS_MAPPINGS = {
    # Video
    "KlingDirect_TextToVideo": KlingDirect_TextToVideo,
    "KlingDirect_ImageToVideo": KlingDirect_ImageToVideo,
    "KlingDirect_VideoOmni": KlingDirect_VideoOmni,
    "KlingDirect_VideoExtend": KlingDirect_VideoExtend,
    "KlingDirect_LipSync": KlingDirect_LipSync,
    "KlingDirect_AdvancedLipSync": KlingDirect_AdvancedLipSync,
    "KlingDirect_MotionControl": KlingDirect_MotionControl,
    "KlingDirect_AvatarGen": KlingDirect_AvatarGen,
    "KlingDirect_MultiImageToVideo": KlingDirect_MultiImageToVideo,
    "KlingDirect_TurboTextToVideo": KlingDirect_TurboTextToVideo,
    "KlingDirect_TurboImageToVideo": KlingDirect_TurboImageToVideo,
    "KlingDirect_DraftToVideo": KlingDirect_DraftToVideo,

    # Image
    "KlingDirect_ImageGen": KlingDirect_ImageGen,
    "KlingDirect_ImageOmni": KlingDirect_ImageOmni,
    "KlingDirect_ImageExtend": KlingDirect_ImageExtend,
    "KlingDirect_VirtualTryOn": KlingDirect_VirtualTryOn,
    "KlingDirect_MultiShot": KlingDirect_MultiShot,
    "KlingDirect_ImageRecognize": KlingDirect_ImageRecognize,
    "KlingDirect_SubjectAngles": KlingDirect_SubjectAngles,
    "KlingDirect_ReferenceToImage": KlingDirect_ReferenceToImage,

    # Audio
    "KlingDirect_AudioGenerate": KlingDirect_AudioGenerate,
    "KlingDirect_TTS": KlingDirect_TTS,
    "KlingDirect_TTSAdvanced": KlingDirect_TTSAdvanced,
    "KlingDirect_VideoToAudio": KlingDirect_VideoToAudio,
    "KlingDirect_VoiceClone": KlingDirect_VoiceClone,

    # Effects
    "KlingDirect_VideoEffects": KlingDirect_VideoEffects,
    "KlingDirect_EffectTemplates": KlingDirect_EffectTemplates,
    "KlingDirect_Upscale": KlingDirect_Upscale,

    # Config
    "KlingDirect_Auth": KlingDirect_Auth,
    "KlingDirect_VideoLoader": KlingDirect_VideoLoader,
    "KlingDirect_RawFileLoader": KlingDirect_RawFileLoader,
    "KlingDirect_RawFileSaver": KlingDirect_RawFileSaver,
    "KlingDirect_AssetUpload": KlingDirect_AssetUpload,
    "KlingDirect_ElementSelector": KlingDirect_ElementSelector,
    "KlingDirect_CreateElement": KlingDirect_CreateElement,
    "KlingDirect_CameraControl": KlingDirect_CameraControl,
    "KlingDirect_VoiceSelector": KlingDirect_VoiceSelector,
    "KlingDirect_FastVideoSaver": KlingDirect_FastVideoSaver,

    # v2.1: New nodes
    "KlingDirect_RegionSelector": KlingDirect_RegionSelector,
    "KlingDirect_CameraPreset": KlingDirect_CameraPreset,
    "KlingDirect_AspectRatioPicker": KlingDirect_AspectRatioPicker,
    "KlingDirect_CostEstimator": KlingDirect_CostEstimator,
    "KlingDirect_TaskStatus": KlingDirect_TaskStatus,
    "KlingDirect_LipSyncFromUrl": KlingDirect_LipSyncFromUrl,
    "KlingDirect_KeyframeVideo": KlingDirect_KeyframeVideo,
    "KlingDirect_VideoToFile": KlingDirect_VideoToFile,
    "KlingDirect_ApiHealthCheck": KlingDirect_ApiHealthCheck,
    "KlingDirect_VoiceCatalog": KlingDirect_VoiceCatalog,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    # Video
    "KlingDirect_TextToVideo": "Kling Text to Video",
    "KlingDirect_ImageToVideo": "Kling Image to Video",
    "KlingDirect_VideoOmni": "Kling Video Omni",
    "KlingDirect_VideoExtend": "Kling Video Extend",
    "KlingDirect_LipSync": "Kling Lip Sync",
    "KlingDirect_AdvancedLipSync": "Kling Advanced Lip Sync",
    "KlingDirect_MotionControl": "Kling Motion Control",
    "KlingDirect_AvatarGen": "Kling Avatar Generation",
    "KlingDirect_MultiImageToVideo": "Kling Multi-Image to Video",
    "KlingDirect_TurboTextToVideo": "Kling 3.0 Turbo Text to Video",
    "KlingDirect_TurboImageToVideo": "Kling 3.0 Turbo Image to Video",
    "KlingDirect_DraftToVideo": "Kling Draft to Video",

    # Image
    "KlingDirect_ImageGen": "Kling Image Generation",
    "KlingDirect_ImageOmni": "Kling Image Omni",
    "KlingDirect_ImageExtend": "Kling Image Extend",
    "KlingDirect_VirtualTryOn": "Kling Virtual Try-On",
    "KlingDirect_MultiShot": "Kling AI Multi-Shot",
    "KlingDirect_ImageRecognize": "Kling Image Recognize",
    "KlingDirect_SubjectAngles": "Kling Subject Angles",
    "KlingDirect_ReferenceToImage": "Kling Reference to Image",

    # Audio
    "KlingDirect_AudioGenerate": "Kling Text to Audio",
    "KlingDirect_TTS": "Kling Text to Speech",
    "KlingDirect_TTSAdvanced": "Kling TTS Advanced",
    "KlingDirect_VideoToAudio": "Kling Video to Audio",
    "KlingDirect_VoiceClone": "Kling Voice Clone",

    # Effects
    "KlingDirect_VideoEffects": "Kling Video Effects",
    "KlingDirect_EffectTemplates": "Kling Effect Templates",
    "KlingDirect_Upscale": "Kling AI Upscale",

    # Config
    "KlingDirect_Auth": "Kling AI Authentication",
    "KlingDirect_VideoLoader": "Kling Video Loader",
    "KlingDirect_RawFileLoader": "Kling Raw File Loader",
    "KlingDirect_RawFileSaver": "Kling Raw File Saver",
    "KlingDirect_AssetUpload": "Kling AI Asset Upload",
    "KlingDirect_ElementSelector": "Kling AI Element",
    "KlingDirect_CreateElement": "Kling Create Element",
    "KlingDirect_CameraControl": "Kling Camera Control",
    "KlingDirect_VoiceSelector": "Kling Voice Selector",
    "KlingDirect_FastVideoSaver": "Kling Fast Video Saver",

    # v2.1: New nodes
    "KlingDirect_RegionSelector": "Kling Region Selector",
    "KlingDirect_CameraPreset": "Kling Camera Preset",
    "KlingDirect_AspectRatioPicker": "Kling Aspect Ratio Picker",
    "KlingDirect_CostEstimator": "Kling Cost Estimator",
    "KlingDirect_TaskStatus": "Kling Task Status",
    "KlingDirect_LipSyncFromUrl": "Kling Lip Sync (URLs)",
    "KlingDirect_KeyframeVideo": "Kling Keyframe Video (Start+End)",
    "KlingDirect_VideoToFile": "Kling Video to File (MP4)",
    "KlingDirect_ApiHealthCheck": "Kling API Health Check",
    "KlingDirect_VoiceCatalog": "Kling Voice Catalog",
}
