"""File containment, download guards and the path-based Kling 4.0 requests.
Every HTTP call is mocked -- no real Kling API calls are made."""

import os
import subprocess
from unittest.mock import patch, MagicMock

import pytest
import torch

import kling_nodes as kn
from kling_client import KlingClient

AUTH = {"access_key": "ak", "secret_key": "sk"}
IMG = torch.rand((1, 320, 320, 3))
VIDEO_RES = {"task_result": {"videos": [{"url": "https://x/v.mp4"}]}}


@pytest.fixture
def folders(tmp_path):
    dirs = {name: tmp_path / name for name in ("input", "output", "temp")}
    for d in dirs.values():
        d.mkdir()
    with patch.object(kn, "folder_paths") as fp:
        fp.get_input_directory.return_value = str(dirs["input"])
        fp.get_output_directory.return_value = str(dirs["output"])
        fp.get_temp_directory.return_value = str(dirs["temp"])
        fp.get_annotated_filepath.side_effect = lambda name: os.path.join(str(dirs["input"]), name)
        fp.filter_files_content_types.side_effect = lambda files, types: [f for f in files if f.endswith(".mp4")]
        yield dirs


@pytest.fixture
def client():
    c = MagicMock(api_key="KEY")
    with patch.object(kn, "_make_client", return_value=c):
        yield c


@pytest.fixture
def no_video_io():
    with patch.object(kn, "download_to_output", return_value=("/tmp/v.mp4", "v.mp4")), \
         patch.object(kn, "load_video_to_tensor", return_value=torch.zeros((1, 8, 8, 3))), \
         patch.object(kn, "load_audio_to_tensor", return_value=kn._empty_audio()):
        yield


# --------------------------------------------------------------------------
# _contained_path
# --------------------------------------------------------------------------

def test_contained_path_accepts_the_three_comfy_folders(folders):
    for d in folders.values():
        f = d / "a.mp4"
        f.write_bytes(b"x")
        assert kn._contained_path(str(f)) == os.path.realpath(f)


@pytest.mark.parametrize("escape", ["../secret.txt", "sub/../../secret.txt"])
def test_contained_path_rejects_traversal(folders, escape):
    with pytest.raises(ValueError, match="input, output or temp"):
        kn._contained_path(os.path.join(str(folders["input"]), escape))


def test_contained_path_rejects_outside_folder(folders, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="input, output or temp"):
        kn._contained_path(str(outside))


def test_contained_path_rejects_sibling_with_same_prefix(folders, tmp_path):
    sibling = tmp_path / "input-evil"
    sibling.mkdir()
    with pytest.raises(ValueError):
        kn._contained_path(str(sibling / "a.mp4"))


def test_contained_path_rejects_foreign_path_without_touching_filesystem(folders):
    realpath = os.path.realpath

    def guarded(p, *a, **k):
        if "attacker-host" in str(p) or "other" in str(p):
            raise AssertionError("filesystem access")
        return realpath(p, *a, **k)

    with patch.object(kn.os.path, "realpath", side_effect=guarded):
        for foreign in (r"\\attacker-host\share\x.png", "//attacker-host/share/x.png", r"Z:\other\x.png"):
            with pytest.raises(ValueError, match="input, output or temp"):
                kn._contained_path(foreign)


def test_contained_path_accepts_its_own_output_when_a_folder_is_linked(tmp_path):
    real_out = tmp_path / "real_output"
    real_out.mkdir()
    link = tmp_path / "output"
    try:
        os.symlink(real_out, link, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(real_out)], check=True, capture_output=True)
    (real_out / "a.mp4").write_bytes(b"x")
    with patch.object(kn, "folder_paths") as fp:
        fp.get_input_directory.return_value = str(tmp_path / "input")
        fp.get_output_directory.return_value = str(link)
        fp.get_temp_directory.return_value = str(tmp_path / "temp")
        first = kn._contained_path(str(link / "a.mp4"))
        assert kn._contained_path(first) == first


def test_contained_path_ignores_case_on_windows(folders):
    if os.name != "nt":
        pytest.skip("Windows-only")
    f = folders["input"] / "a.png"
    f.write_bytes(b"x")
    assert os.path.normcase(kn._contained_path(str(f).lower())) == os.path.normcase(os.path.realpath(f))


# --------------------------------------------------------------------------
# File nodes
# --------------------------------------------------------------------------

def test_raw_file_loader_returns_contained_file(folders):
    (folders["input"] / "a.bin").write_bytes(b"x")
    (path,) = kn.KlingDirect_RawFileLoader().load("a.bin")
    assert path == os.path.realpath(folders["input"] / "a.bin")


def test_raw_file_loader_rejects_escape_and_missing(folders):
    with pytest.raises(ValueError):
        kn.KlingDirect_RawFileLoader().load("../../etc/passwd")
    with pytest.raises(ValueError, match="not found"):
        kn.KlingDirect_RawFileLoader().load("missing.bin")


def test_video_loader_lists_filtered_input_files_and_contains_load(folders):
    (folders["input"] / "a.mp4").write_bytes(b"x")
    (folders["input"] / "b.txt").write_bytes(b"x")
    assert kn.KlingDirect_VideoLoader.INPUT_TYPES()["required"]["video"][0] == ["a.mp4"]
    with pytest.raises(ValueError, match="input, output or temp"):
        kn.KlingDirect_VideoLoader().load_video("../../secret.mp4")


def test_raw_file_saver_copies_contained_file(folders):
    src = folders["temp"] / "a.mp3"
    src.write_bytes(b"audio")
    (saved,) = kn.KlingDirect_RawFileSaver().save(str(src), "pre", "auto")
    assert os.path.dirname(saved) == str(folders["output"]) and saved.endswith(".mp3")
    assert open(saved, "rb").read() == b"audio"


def test_raw_file_saver_rejects_outside_and_missing_files(folders, tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="input, output or temp"):
        kn.KlingDirect_RawFileSaver().save(str(outside), "pre", "auto")
    with pytest.raises(ValueError, match="not found"):
        kn.KlingDirect_RawFileSaver().save(str(folders["input"] / "nope.mp4"), "pre", "auto")
    assert os.listdir(folders["output"]) == []


def test_raw_file_saver_url_goes_through_public_https_download(folders):
    with patch.object(kn, "_download_to_file") as dl:
        (saved,) = kn.KlingDirect_RawFileSaver().save("https://cdn.example/a.png", "pre", "auto")
    assert saved.endswith(".png") and dl.call_args[0][0] == "https://cdn.example/a.png"


def test_raw_file_saver_rejects_http_url(folders):
    with pytest.raises(ValueError, match="https"):
        kn.KlingDirect_RawFileSaver().save("http://cdn.example/a.png", "pre", "auto")


def test_raw_file_saver_extension_is_whitelisted(folders):
    with patch.object(kn, "_download_to_file"):
        (saved,) = kn.KlingDirect_RawFileSaver().save("https://cdn.example/a.p%2Fng", "pre", "auto")
    assert os.path.dirname(saved) == str(folders["output"]) and not saved.endswith(".p%2Fng")


def test_fast_video_saver_rejects_non_public_url(folders):
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
        with pytest.raises(ValueError, match="non-public"):
            kn.KlingDirect_FastVideoSaver().save("https://localhost/v.mp4", "pre")
    assert os.listdir(folders["output"]) == []


def test_asset_upload_contains_paths(folders, tmp_path, client):
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError, match="input, output or temp"):
        kn.KlingDirect_AssetUpload().upload(AUTH, "image", image_path=str(outside))
    with pytest.raises(ValueError, match="input, output or temp"):
        kn.KlingDirect_AssetUpload().upload(AUTH, "video", video_path=str(outside))
    client.upload_asset.assert_not_called()


def test_asset_upload_sends_contained_file(folders, client):
    (folders["input"] / "a.png").write_bytes(b"x")
    client.upload_asset.return_value = {"id": "m1"}
    assert kn.KlingDirect_AssetUpload().upload(AUTH, "image", image_path="a.png") == ("m1", "")
    assert client.upload_asset.call_args.kwargs["file_path"] == os.path.realpath(folders["input"] / "a.png")


def test_asset_upload_accepts_absolute_output_and_temp_paths(folders, client):
    client.upload_asset.return_value = {"id": "m1"}
    for folder, kind, key in (("output", "video", "video_path"), ("temp", "image", "image_path")):
        f = folders[folder] / "x.bin"
        f.write_bytes(b"x")
        assert kn.KlingDirect_AssetUpload().upload(AUTH, kind, **{key: str(f)}) == ("m1", "")
        assert client.upload_asset.call_args.kwargs["file_path"] == os.path.realpath(f)


def test_advanced_lip_sync_measures_audio_in_temp_dir(folders, client, no_video_io):
    client.identify_face.return_value = {"session_id": "s", "face_data": [{"face_id": "f", "start_time": 0}]}
    client.advanced_lip_sync.return_value = "t"
    client.poll_task.return_value = VIDEO_RES
    clip = {"waveform": torch.zeros((1, 1, 16000 * 3)), "sample_rate": 16000}
    with patch.object(kn, "download_to_output", return_value=(str(folders["temp"] / "a.mp3"), "a.mp3")) as dl, \
         patch.object(kn, "load_audio_to_tensor", return_value=clip), patch.object(kn.os, "remove"):
        kn.KlingDirect_AdvancedLipSync().generate(AUTH, "https://v/x.mp4", "https://a/x.mp3")
    assert dl.call_args_list[0].kwargs["directory"] == str(folders["temp"])


def test_task_status_rejects_unknown_endpoint(client):
    with pytest.raises(ValueError, match="endpoint"):
        kn.KlingDirect_TaskStatus().check(AUTH, "/v1/../account/costs", "abc")
    client.get_task_status.assert_not_called()


def test_task_status_accepts_listed_endpoint(client):
    client.get_task_status.return_value = {"data": {"task_status": "succeed"}}
    status, _, _ = kn.KlingDirect_TaskStatus().check(AUTH, "/tasks", "abc")
    assert status == "succeed"


def test_cloud_uploader_is_gone():
    assert not any("Cloud" in name for name in kn.NODE_CLASS_MAPPINGS)
    assert not hasattr(kn, "upload_to_cloud")


# --------------------------------------------------------------------------
# Kling 4.0 requests
# --------------------------------------------------------------------------

def _api():
    c = KlingClient("ak", "sk", api_key="K")
    c._create_task = MagicMock(return_value="t")
    return c


def _sent(c):
    return c._create_task.call_args[0]


def test_kling4_text_to_video_request():
    c = _api()
    c.kling4_text_to_video("kling-4.0", "p", "1080p", "21:9", "12")
    assert _sent(c) == ("/text-to-video/kling-4.0", {"prompt": "p", "settings": {"resolution": "1080p", "aspect_ratio": "21:9", "duration": 12}})


def test_kling4_flash_image_to_video_request_with_last_frame():
    c = _api()
    c.kling4_image_to_video("kling-4.0-flash", "AAA", "go", "720p", "5", "BBB")
    endpoint, data = _sent(c)
    assert endpoint == "/image-to-video/kling-4.0-flash"
    assert data["contents"] == [{"type": "prompt", "text": "go"}, {"type": "first_frame", "url": "AAA"}, {"type": "last_frame", "url": "BBB"}]
    assert data["settings"] == {"resolution": "720p", "duration": 5}


def test_kling4_omni_and_image_requests_omit_unset_audio():
    c = _api()
    contents = [{"type": "prompt", "text": "p"}]
    c.kling4_omni_video("kling-4.0", contents, "1080p", "adaptive", 8)
    endpoint, data = _sent(c)
    assert endpoint == "/omni-video/kling-4.0" and data["contents"] == contents
    assert data["settings"] == {"resolution": "1080p", "aspect_ratio": "adaptive", "duration": 8, "audio": None}
    c.kling4_image(contents, "4k", "auto", 2)
    assert _sent(c) == ("/image-generation/kling-4.0", {"contents": contents, "settings": {"resolution": "4k", "aspect_ratio": "auto", "n": 2}})


def test_kling4_rejects_unknown_model_names():
    c = _api()
    for model in ("kling-3.0-turbo", "kling-4.0/../x", "../tasks"):
        with pytest.raises(ValueError, match="model"):
            c.kling4_text_to_video(model, "p", "720p", "16:9", 5)
    c._create_task.assert_not_called()


def test_text_to_video_node_routes_kling4(client, no_video_io):
    client.kling4_text_to_video.return_value = "t"
    client.poll_task.return_value = VIDEO_RES
    kn.KlingDirect_TextToVideo().generate(AUTH, "p", "", "kling-4.0", "21:9", "20", "4k", True, 0.5)
    assert client.kling4_text_to_video.call_args[0] == ("kling-4.0", "p", "4k", "21:9", "20")
    assert client.poll_task.call_args[0][0] == "/tasks"
    client.text_to_video.assert_not_called()


def test_kling4_flash_is_always_720p(client, no_video_io):
    client.kling4_text_to_video.return_value = "t"
    client.poll_task.return_value = VIDEO_RES
    kn.KlingDirect_TextToVideo().generate(AUTH, "p", "", "kling-4.0-flash", "16:9", "5", "pro", True, 0.5)
    assert client.kling4_text_to_video.call_args[0][2] == "720p"


def test_kling4_requires_api_key_and_rejects_unsupported_inputs(client):
    client.api_key = ""
    with pytest.raises(ValueError, match="API key"):
        kn.KlingDirect_TextToVideo().generate(AUTH, "p", "", "kling-4.0", "16:9", "5", "pro", True, 0.5)
    client.api_key = "K"
    with pytest.raises(ValueError, match="shot_list"):
        kn.KlingDirect_TextToVideo().generate(AUTH, "p", "", "kling-4.0", "16:9", "5", "pro", True, 0.5, shot_list="3|a")
    client.kling4_text_to_video.assert_not_called()


def test_image_to_video_node_routes_kling4_with_prompt_ids(client, no_video_io):
    client.kling4_image_to_video.return_value = "t"
    client.poll_task.return_value = VIDEO_RES
    kn.KlingDirect_ImageToVideo().generate(AUTH, IMG, "go from @image1", "", "kling-4.0", "5", "std", True, 0.5, image_tail=IMG)
    args = client.kling4_image_to_video.call_args[0]
    assert args[0] == "kling-4.0" and args[2] == "go from @image_1" and args[3] == "720p" and args[5] is not None


def test_video_omni_node_builds_kling4_contents(client, no_video_io):
    client.kling4_omni_video.return_value = "t"
    client.poll_task.return_value = VIDEO_RES
    kn.KlingDirect_VideoOmni().generate(AUTH, "use @image2 and @video1", "kling-4.0", "6", "adaptive", "pro", image_1=IMG, image_2=IMG,
                                        video_url="https://v/x.mp4", element_ids="7", video_refer_type="feature", keep_original_sound="yes")
    args, kwargs = client.kling4_omni_video.call_args
    contents = args[1]
    assert [c["type"] for c in contents] == ["prompt", "refer_image", "refer_image", "feature_video", "element"]
    assert contents[0]["text"] == "use @image_2 and @video_1"
    assert [c["id"] for c in contents[1:]] == ["image_1", "image_2", "video_1", "element_1"]
    assert contents[-1]["element_id"] == 7 and args[2:] == ("1080p", "adaptive", "6") and kwargs["audio"] == "original"


def test_image_nodes_route_kling4_and_map_1k_to_2k(client):
    client.kling4_image.return_value = "t"
    client.poll_task.return_value = {"task_result": {"images": [{"url": "https://x/i.png"}]}}
    with patch.object(kn, "download_to_tensor", return_value=torch.zeros((1, 4, 4, 3))):
        kn.KlingDirect_ImageGen().generate(AUTH, "p", "", "kling-4.0", "1:1", "1k", 0.5, 2)
        contents, resolution, aspect, n = client.kling4_image.call_args[0]
        assert contents == [{"type": "prompt", "text": "p"}] and (resolution, aspect, n) == ("2k", "1:1", 2)
        kn.KlingDirect_ImageOmni().generate(AUTH, "p @image1", IMG, "auto", "8k", model_name="kling-4.0")
        contents, resolution, aspect = client.kling4_image.call_args[0]
        assert contents[0]["text"] == "p @image_1" and contents[1]["id"] == "image_1" and (resolution, aspect) == ("8k", "auto")
    client.image_generation.assert_not_called()


def test_new_model_values_are_appended_to_combos():
    t2v = kn.KlingDirect_TextToVideo.INPUT_TYPES()["required"]
    assert t2v["model_name"][0][-2:] == ["kling-4.0", "kling-4.0-flash"]
    assert t2v["model_name"][0][:5] == ["kling-v3", "kling-v2-5-turbo", "kling-v2-6", "kling-v2-master", "kling-v1-6"]
    assert t2v["aspect_ratio"][0][-1] == "21:9" and t2v["duration"][0][-1] == "30"
    assert kn.KlingDirect_VideoOmni.INPUT_TYPES()["required"]["model_name"][0][:2] == ["kling-video-o1", "kling-v3-omni"]
    assert kn.KlingDirect_ImageGen.INPUT_TYPES()["required"]["model_name"][0] == ["kling-v3", "kling-v2-1", "kling-4.0"]
    assert kn.KlingDirect_ImageOmni.INPUT_TYPES()["required"]["resolution"][0] == ["1k", "2k", "4k", "8k"]
