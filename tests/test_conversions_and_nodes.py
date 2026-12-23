"""Conversion roundtrips, EMPTY_AUDIO mutation safety, cv2 cleanup, and
new-node behavior. All tests are pure local — no Kling API calls."""

import io
import os
import tempfile
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import torch

import kling_nodes as kn
from kling_nodes import (
    tensor_to_base64_string,
    audio_to_base64_string,
    EMPTY_AUDIO,
    load_audio_to_tensor,
    _empty_audio,
    _sanitize_filename,
    download_to_output,
    KlingDirect_CameraPreset,
    KlingDirect_AspectRatioPicker,
    KlingDirect_CostEstimator,
    KlingDirect_VoiceCatalog,
    KlingDirect_RegionSelector,
    KlingDirect_VideoToFile,
)


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------

def test_tensor_to_base64_returns_string():
    img = torch.rand((1, 320, 320, 3))
    b64 = tensor_to_base64_string(img)
    assert isinstance(b64, str)
    assert len(b64) > 100


def test_tensor_to_base64_handles_rgba():
    """K-FIX: tensor_to_base64_string must NOT crash on a 4-channel input
    (some ComfyUI nodes emit RGBA)."""
    img = torch.rand((1, 320, 320, 4))
    b64 = tensor_to_base64_string(img)
    assert isinstance(b64, str)


def test_tensor_to_base64_returns_none_on_none():
    assert tensor_to_base64_string(None) is None


def test_audio_to_base64_empty_waveform_raises_value_error():
    """K-FIX REGRESSION: empty waveform used to crash with ZeroDivisionError
    inside `repeats = ceil(MIN_AUDIO_DURATION / duration)`."""
    audio = {"waveform": torch.zeros((1, 1, 0)), "sample_rate": 44100}
    with pytest.raises(ValueError, match="empty"):
        audio_to_base64_string(audio)


def test_audio_to_base64_none_sample_rate_raises_value_error():
    """K-FIX REGRESSION: sample_rate=None used to cause a TypeError, not a
    clear user-facing error."""
    audio = {"waveform": torch.zeros((1, 1, 44100)), "sample_rate": None}
    with pytest.raises(ValueError, match="invalid sample_rate"):
        audio_to_base64_string(audio)


def test_audio_to_base64_negative_sample_rate_raises():
    audio = {"waveform": torch.zeros((1, 1, 44100)), "sample_rate": -1}
    with pytest.raises(ValueError, match="invalid sample_rate"):
        audio_to_base64_string(audio)


def test_audio_to_base64_normal_case_produces_b64_string():
    # 2 sec of silence at 44100 Hz, stereo
    audio = {"waveform": torch.zeros((1, 2, 88200)), "sample_rate": 44100}
    b64 = audio_to_base64_string(audio)
    assert isinstance(b64, str)
    assert len(b64) > 100


# --------------------------------------------------------------------------
# EMPTY_AUDIO mutation safety
# --------------------------------------------------------------------------

def test_empty_audio_is_cloned():
    """K-FIX: mutating one _empty_audio() result must not affect the next call,
    nor the module-level EMPTY_AUDIO singleton."""
    a = _empty_audio()
    b = _empty_audio()
    a["waveform"][...] = 42.0
    assert torch.all(b["waveform"] == 0), "EMPTY_AUDIO was shared, not cloned!"
    assert torch.all(EMPTY_AUDIO["waveform"] == 0), "Module-level EMPTY_AUDIO was mutated!"


def test_load_audio_to_tensor_handles_bad_file_with_clone():
    """When torchaudio fails, load_audio_to_tensor returns a fresh empty audio
    (not a shared reference)."""
    a = load_audio_to_tensor("/nonexistent/path/zzz.mp3")
    b = load_audio_to_tensor("/nonexistent/path/zzz.mp3")
    a["waveform"][...] = 7.0
    assert torch.all(b["waveform"] == 0)


# --------------------------------------------------------------------------
# Filename / URL safety
# --------------------------------------------------------------------------

def test_sanitize_filename_strips_bad_chars():
    name = 'evil<>:"/\\|?*name'
    out = _sanitize_filename(name)
    for bad in "<>:\"/\\|?*":
        assert bad not in out


def test_sanitize_filename_truncates_to_max_len():
    name = "x" * 500
    assert len(_sanitize_filename(name, max_len=100)) == 100


def _resolves_to(*addrs):
    return patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", (a, 443)) for a in addrs])


BAD_URLS = ["file:///etc/passwd", "gopher://internal/data", "http://p1.klingai.com/v.mp4", "https://user@p1.klingai.com/v.mp4",
            "https://evil.example\\@p1.klingai.com/v.mp4", "https:///v.mp4", "", None]


@pytest.mark.parametrize("url", BAD_URLS)
def test_check_result_url_rejects_non_https(url):
    with pytest.raises(ValueError):
        kn._check_result_url(url)


@pytest.mark.parametrize("url", ["https://files.example/v.mp4", "https://klingai.com.evil.example/v.mp4", "https://evilklingai.com/v.mp4", "https://127.0.0.1/v.mp4"])
def test_check_result_url_rejects_other_hosts(url):
    with pytest.raises(ValueError, match="refusing to download"):
        kn._check_result_url(url)


@pytest.mark.parametrize("url", ["https://cdn.klingai.com/a/v.mp4", "https://V4-kling.kechuangai.com/v.mp4", "https://kling.ai/v.mp4"])
def test_check_result_url_accepts_kling_domains(url):
    assert kn._check_result_url(url) == url


@pytest.mark.parametrize("extract, result", [
    (lambda r: kn._extract_video_url(r), {"videos": [{"id": "1", "url": "https://cdn.other.example/v.mp4"}]}),
    (lambda r: kn._extract_image_url(r), {"images": [{"index": 0, "url": "https://cdn.other.example/v.png"}]}),
    (lambda r: kn._extract_audio_url(r), {"audios": [{"url_mp3": "https://cdn.other.example/v.mp3", "duration": "3"}]}),
])
def test_hosts_returned_by_the_api_can_be_downloaded(monkeypatch, extract, result):
    monkeypatch.setattr(kn, "_result_hosts", set())
    with pytest.raises(ValueError):
        kn._check_result_url("https://cdn.other.example/x")
    extract({"task_result": result})
    assert kn._result_hosts == {"cdn.other.example"}
    kn._check_result_url("https://cdn.other.example/x")


PRIVATE = ["127.0.0.1", "10.0.0.5", "192.168.1.9", "169.254.169.254", "100.64.0.1", "224.0.0.1", "0.0.0.0", "::1", "fe80::1%3", "fd00::1",
           "fec0::1", "::127.0.0.1", "::ffff:127.0.0.1", "2002:7f00:1::", "64:ff9b::7f00:1", "64:ff9b::a9fe:a9fe"]


@pytest.mark.parametrize("addr", PRIVATE)
def test_public_addresses_rejects_non_public(addr):
    with _resolves_to(addr), pytest.raises(ValueError, match="non-public"):
        kn._public_addresses("https://cdn.klingai.com/v.mp4")


def test_public_addresses_rejects_mixed_resolution():
    with _resolves_to("93.184.216.34", "10.0.0.1"), pytest.raises(ValueError, match="non-public"):
        kn._public_addresses("https://cdn.klingai.com/v.mp4")


def test_public_addresses_rejects_unresolvable_host():
    """A failed lookup is retried like any other connection error, so a finished result isn't lost."""
    import requests
    import socket
    with patch("socket.getaddrinfo", side_effect=socket.gaierror), pytest.raises(requests.exceptions.ConnectionError, match="resolve"):
        kn._public_addresses("https://nope.klingai.com/v.mp4")


@pytest.mark.parametrize("addr", ["93.184.216.34", "2606:4700::1111", "64:ff9b::5db8:d822"])
def test_public_addresses_accepts_public(addr):
    with _resolves_to(addr, addr):
        assert kn._public_addresses("https://cdn.klingai.com/v.mp4") == [addr]


def _response(status=200, location=None, chunks=(b"data",)):
    r = MagicMock(status_code=status, headers={"Location": location} if location else {})
    r.is_redirect = bool(location)
    r.iter_content.return_value = iter(chunks)
    return r


@pytest.fixture
def no_proxy(monkeypatch):
    monkeypatch.setattr("requests.sessions.get_environ_proxies", lambda *a, **k: {})


def test_download_connects_to_the_checked_address(no_proxy):
    """The name is looked up once: a second answer (DNS rebinding) is never used."""
    answers = [[(2, 1, 6, "", ("93.184.216.34", 443))], [(2, 1, 6, "", ("127.0.0.1", 443))]]
    with patch("socket.getaddrinfo", side_effect=answers) as lookup, patch("requests.Session.send", return_value=_response()) as send:
        kn._open_result("https://cdn.klingai.com/a/v.mp4?sig=1")
    request = send.call_args.args[0]
    assert lookup.call_count == 1
    assert request.url == "https://93.184.216.34:443/a/v.mp4?sig=1" and request.headers["Host"] == "cdn.klingai.com"
    assert send.call_args.kwargs["allow_redirects"] is False and send.call_args.kwargs["verify"] is not False


def test_pinned_adapter_checks_tls_against_the_host_name():
    pool = kn._PinnedAdapter("cdn.klingai.com").poolmanager.connection_from_url("https://93.184.216.34")
    assert pool.conn_kw["server_hostname"] == "cdn.klingai.com" and not pool.conn_kw.get("assert_hostname")


def test_download_tries_the_next_address(no_proxy):
    import requests
    with _resolves_to("2606:4700::1111", "93.184.216.34"), \
         patch("requests.Session.send", side_effect=[requests.exceptions.ConnectionError("no route"), _response()]) as send:
        kn._open_result("https://cdn.klingai.com/v.mp4")
    assert [c.args[0].url for c in send.call_args_list] == ["https://[2606:4700::1111]:443/v.mp4", "https://93.184.216.34:443/v.mp4"]


def test_download_through_a_proxy_keeps_the_host_name(monkeypatch):
    monkeypatch.setattr("requests.sessions.get_environ_proxies", lambda *a, **k: {"https": "http://proxy.example:3128"})
    with _resolves_to("93.184.216.34"), patch("requests.Session.get", return_value=_response()) as get:
        kn._open_result("https://cdn.klingai.com/v.mp4")
    assert get.call_args.args[0] == "https://cdn.klingai.com/v.mp4" and get.call_args.kwargs["allow_redirects"] is False


def test_redirect_hops_are_rechecked(no_proxy):
    def lookup(host, *args, **kwargs):
        return [(2, 1, 6, "", ("10.0.0.1" if "internal" in host else "93.184.216.34", 443))]

    with patch("socket.getaddrinfo", side_effect=lookup), \
         patch("requests.Session.send", return_value=_response(302, "https://internal.klingai.com/x")) as send:
        with pytest.raises(ValueError, match="non-public"):
            kn._open_result("https://cdn.klingai.com/v.mp4")
    assert send.call_count == 1


def test_redirect_to_another_host_is_rejected(no_proxy):
    with _resolves_to("93.184.216.34"), patch("requests.Session.send", return_value=_response(302, "https://files.example/x")) as send:
        with pytest.raises(ValueError, match="refusing to download"):
            kn._open_result("https://cdn.klingai.com/v.mp4")
    assert send.call_count == 1


def test_redirect_to_http_is_rejected(no_proxy):
    with _resolves_to("93.184.216.34"), patch("requests.Session.send", return_value=_response(302, "http://cdn.klingai.com/v.mp4")):
        with pytest.raises(ValueError, match="https"):
            kn._open_result("https://cdn.klingai.com/v.mp4")


def test_too_many_redirects_fail():
    with patch.object(kn, "_get_pinned", side_effect=lambda u: _response(302, "https://cdn.klingai.com/next")):
        with pytest.raises(ValueError, match="redirects"):
            kn._open_result("https://cdn.klingai.com/v.mp4")


def test_download_larger_than_cap_is_rejected_and_removed(tmp_path):
    target = tmp_path / "out.bin"
    with patch.object(kn, "_open_result", return_value=_response(chunks=(b"x" * 10, b"x" * 10))):
        with pytest.raises(ValueError, match="larger"):
            kn._download_to_file("https://cdn.example/v.mp4", str(target), max_bytes=15)
    assert not target.exists()


def test_download_to_output_uses_whitelisted_extension(tmp_path):
    with patch.object(kn, "folder_paths") as fp, patch.object(kn, "_check_result_url", side_effect=lambda u: u), \
         patch.object(kn, "_download_to_file"):
        fp.get_output_directory.return_value = str(tmp_path)
        _, name = download_to_output("https://cdn.example/v.mp4;x%20y")
        assert name.endswith(".mp4;x%20y") is False and name.endswith(".mp4")
        _, name = download_to_output("https://cdn.example/v.m-p4")
        assert name.endswith(".mp4")
        _, name = download_to_output("https://cdn.example/v.mov")
        assert name.endswith(".mov")


# --------------------------------------------------------------------------
# cv2 cleanup on error path
# --------------------------------------------------------------------------

def test_load_video_to_tensor_releases_cap_on_failed_open():
    """K-FIX: cap.release() must run even when cap.isOpened()==False."""
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = False
    with patch("cv2.VideoCapture", return_value=fake_cap):
        with pytest.raises(Exception, match="Could not open"):
            kn.load_video_to_tensor("/path/does/not/exist.mp4")
    fake_cap.release.assert_called()


# --------------------------------------------------------------------------
# download_to_output retries and cleans up
# --------------------------------------------------------------------------

def test_download_to_output_retries_and_cleans_up(tmp_path):
    """K-FIX: download_to_output must retry transient errors and not leave
    partial files on disk."""
    import requests as _req
    # Direct output dir to tmp_path
    output_dir = str(tmp_path)
    with patch.object(kn, "folder_paths") as fp:
        fp.get_output_directory.return_value = output_dir
        # Simulate 3 connection errors -> RuntimeError raised
        with patch.object(kn, "_open_result", side_effect=_req.exceptions.ConnectionError("boom")), \
             patch.object(kn, "_check_result_url", side_effect=lambda u: u), \
             patch("time.sleep"):
            with pytest.raises(RuntimeError, match="Download failed"):
                download_to_output("https://example.com/v.mp4")
    # No partial files left in output dir
    assert os.listdir(output_dir) == []


# --------------------------------------------------------------------------
# New v2.1 node behavior
# --------------------------------------------------------------------------

def test_camera_preset_outputs_klingcamera_dict():
    cam, = KlingDirect_CameraPreset().build("orbit_left", intensity=1.0)
    assert isinstance(cam, dict)
    assert cam["type"] == "simple"
    assert cam["config"]["horizontal"] == -7.0


def test_camera_preset_intensity_scales_values():
    cam, = KlingDirect_CameraPreset().build("zoom_in", intensity=0.5)
    assert cam["config"]["zoom"] == 7.0 * 0.5


def test_camera_preset_none_emits_simple():
    cam, = KlingDirect_CameraPreset().build("none", intensity=1.0)
    assert cam["type"] == "simple"


def test_aspect_ratio_picker_landscape():
    img = torch.zeros((1, 720, 1280, 3))  # 16:9
    ratio, info = KlingDirect_AspectRatioPicker().pick(img)
    assert ratio == "16:9"


def test_aspect_ratio_picker_portrait():
    img = torch.zeros((1, 1280, 720, 3))  # 9:16
    ratio, info = KlingDirect_AspectRatioPicker().pick(img)
    assert ratio == "9:16"


def test_aspect_ratio_picker_square():
    img = torch.zeros((1, 512, 512, 3))  # 1:1
    ratio, info = KlingDirect_AspectRatioPicker().pick(img)
    assert ratio == "1:1"


def test_cost_estimator_t2v_pro_is_double_std():
    pro, _ = KlingDirect_CostEstimator().estimate("text2video", "kling-v3", 5, "pro")
    std, _ = KlingDirect_CostEstimator().estimate("text2video", "kling-v3", 5, "std")
    assert pro == 2 * std


def test_cost_estimator_image_scales_with_n():
    one, _ = KlingDirect_CostEstimator().estimate("image", "kling-v3", 5, "pro", n=1)
    four, _ = KlingDirect_CostEstimator().estimate("image", "kling-v3", 5, "pro", n=4)
    assert four == 4 * one


def test_voice_catalog_returns_valid_json():
    import json as _json
    out, = KlingDirect_VoiceCatalog().list()
    rows = _json.loads(out)
    assert len(rows) > 5
    assert all({"display_name", "voice_id", "language"} <= set(r) for r in rows)


def test_region_selector_overrides_base_url():
    new_auth, = KlingDirect_RegionSelector().select({"access_key": "ak", "secret_key": "sk"}, "china")
    assert new_auth["base_url"] == "https://api-beijing.klingai.com"


def test_region_selector_has_no_free_text_url():
    assert list(KlingDirect_RegionSelector.INPUT_TYPES()["required"]) == ["auth", "region"]
    assert "optional" not in KlingDirect_RegionSelector.INPUT_TYPES()


@pytest.mark.parametrize("url", ["https://my-proxy.example/v1", "http://api-singapore.klingai.com", "https://api-singapore.klingai.com.evil.example"])
def test_unofficial_base_url_is_rejected(url):
    with pytest.raises(ValueError, match="region"):
        kn._make_client({"access_key": "ak", "secret_key": "sk", "base_url": url})
    with pytest.raises(ValueError, match="region"):
        kn.KlingClient("ak", "sk", base_url=url)
    with pytest.raises(ValueError, match="region"):
        kn.get_client("ak", "sk", base_url=url)


def test_official_regions_build_clients():
    for url in kn.KLING_REGIONS.values():
        assert kn.KlingClient("ak", "sk", base_url=url + "/").base_url == url


def test_video_to_file_writes_mp4(tmp_path):
    """VideoToFile produces a non-empty mp4 on disk."""
    video = torch.rand((5, 64, 64, 3))  # 5 frames
    with patch.object(kn, "folder_paths") as fp:
        fp.get_output_directory.return_value = str(tmp_path)
        (file_path,) = KlingDirect_VideoToFile().write(video, fps=12, filename_prefix="t", codec="mp4v")
    assert os.path.exists(file_path)
    assert os.path.getsize(file_path) > 0


def test_task_status_results_can_be_downloaded(monkeypatch):
    monkeypatch.setattr(kn, "_result_hosts", set())
    client = MagicMock()
    client.get_task_status.return_value = {"data": {"task_status": "succeed", "task_result": {"videos": [{"url": "https://cdn.other.example/v.mp4"}]}}}
    with patch.object(kn, "_make_client", return_value=client):
        kn.KlingDirect_TaskStatus().check({}, "/v1/videos/text2video", "t")
    assert kn._result_hosts == {"cdn.other.example"}
