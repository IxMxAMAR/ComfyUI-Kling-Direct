# Changelog

All notable changes to ComfyUI-Kling-Direct are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.4.0] — 2026-12-23

Adds Kling 4.5 Preview and limits downloads to Kling's own result files. Existing nodes keep
their names, inputs and outputs.

### Added

- **Kling 4.5 Preview** (`kling-4.5-preview`, API key) in Text to Video, Image to Video and
  Keyframe Video: 3-45 s, 1080p, or a 480p draft with mode `std`, with prompts up to 52,000 characters.
- **Draft to Video** node: turns a 4.5 Preview draft into the 1080p final video. Paste the
  `task_id` of the draft you reviewed, and mute or remove the Text / Image to Video node: it makes
  and bills a new draft on every queue.
- Keyframe Video offers durations from 3 to 45 s, like Image to Video (it had 5 and 10 s).
- `requirements.txt`, so `opencv-python` is installed with the pack.

### Changed

- A request that creates a task is no longer sent again after a read timeout, a dropped connection,
  HTTP 500 / 502 / 504 or Kling error 5000 / 5002, because Kling may already have accepted and billed
  it. The node stops and asks you to check the Kling console. It is still retried when Kling can't be
  reached, is busy (HTTP 429 / 503) or reports a rate limit or maintenance (1302, 1303, 5001).

### Fixed

- A failed DNS lookup is retried like other connection errors, so a finished result isn't lost.
  Raw File Saver now makes three attempts too.
- Behind a proxy, results download even when the PC itself can't resolve Kling's host names.
- An HTTP 408 or any 5xx answer while waiting for a task no longer ends the wait at once.
- Videos of 651 to 1199 frames (such as 45 s at 24 fps) lost their ending in the `video` output.
  Above 600 frames the whole clip is now thinned evenly, keeping at most 600 frames: 1080 frames
  become 540 at half the frame rate. `audio` keeps its full length, and the saved file is unchanged.
- Videos without a frame count, such as a WebM recorded in a browser, no longer lose everything after
  frame 600 or reserve memory for 600 frames.
- Video to File stops with an error when a linked `fps` is infinite, instead of hanging ComfyUI.
- Asset Upload labels a large image that is sent as JPEG as JPEG, not PNG.

### Security

- Video Loader and Raw File Loader no longer open a network path (`//host/share`) that reaches them through a link.
  On Windows that contacted the host.
- Video Loader only opens real video files. A playlist (HLS, DASH, ffconcat) saved under any name could
  make it read files outside ComfyUI's folders or contact a network share.
- Raw File Saver accepts only the listed `format` values. A linked value could write outside the
  output folder.
- The Authentication node hands the keys only to Kling nodes. Anything else it is linked to (a prompt, a file
  name, a preview) gets a placeholder text, so linking it there by mistake doesn't expose the
  key. Still, only type keys into workflows you trust. Kling nodes from API Toolkit that are
  connected to this node need API Toolkit 1.9.0.
- A malformed key is rejected without appearing in the error message.
- Kling result files are the only thing the pack downloads now. A URL must be on a Kling
  domain or on a host the Kling API returned a result from in this session. This applies to
  Raw File Saver, Fast Video Saver and the audio length check in Advanced Lip Sync.
  Files hosted elsewhere can still be sent to Kling as `video_url` / `audio_url`. In Advanced
  Lip Sync, set `sound_end_time` for such an `audio_url` (or connect the `audio` input), otherwise
  the node now stops with an error.
- The host name is looked up once and the download connects to that checked address, so a
  second DNS answer can no longer redirect it. TLS is still verified against the host name, and
  every redirect has to stay on those hosts.

## [2.3.0] — 2026-11-30

Adds Kling 4.0, Kling 4.0 Flash and Kling Image 4.0, and limits what the nodes
can read, download and connect to. Existing nodes keep their names, inputs and
outputs; new model values are added at the end of each model list.

### Added

- **Kling 4.0 and Kling 4.0 Flash** (`kling-4.0`, `kling-4.0-flash`) in Text to
  Video, Image to Video, Keyframe Video and Video Omni. They use the new
  path-based API and need an API key. `mode` picks the resolution (std = 720p,
  pro = 1080p, 4k = 4k; Flash is always 720p). Durations go up to 30 s (Flash 20 s),
  Text to Video and Video Omni accept `21:9`, and Video Omni accepts `adaptive`.
  In prompts, `@image1` / `@video1` are sent as `@image_1` / `@video_1`.
- **Kling Image 4.0** (`kling-4.0`) in Image Generation and Image Omni, with `4k`
  and `8k` resolutions (there is no 1k: it is sent as 2k).
- **Advanced Lip Sync `audio` input** (optional, last): connect an AUDIO from the
  workflow, such as TTS, and it is sent with the request, so it needs no public
  URL. `audio_url` still works when nothing is connected.

### Changed

- API keys left blank on the Kling AI Authentication node are no longer filled
  in by the node. The `KLING_API_KEY`, `KLING_ACCESS_KEY` and `KLING_SECRET_KEY`
  environment variables are read when a request is sent, and only requests to
  an official Kling gateway carry them.
- The Kling API is only contacted at the official gateways (singapore, china, us).
- Downloads (generated results and URLs you supply) must be public https URLs.
  Redirects are checked on every hop and downloads have a size limit.
- File inputs are limited to ComfyUI's input, output and temp folders: Video
  Loader, Raw File Loader, Raw File Saver (local files) and Asset Upload
  (`image_path`, `video_path`). Raw File Saver and Fast Video Saver only save
  plain file extensions.
- Advanced Lip Sync measures `audio_url` in ComfyUI's temp folder.
- Task Status only accepts the listed endpoints, and task IDs may only contain
  letters, digits, `_` and `-`.
- Kling API requests no longer follow redirects.
- Video to Audio no longer leaves the downloaded audio in the output folder.

### Removed

- **Kling AI Cloud Uploader** node. Host media yourself and pass its https URL to
  the nodes that take a URL.
- **Region Selector** `custom_base_url` input.
- Unused helper code in `shared/`.

## [2.2.0] — 2026-10-02

Brings the pack in line with the current Kling API reference: new models and
parameters, a Kling 3.0 Turbo path, and corrected request/response handling for
several nodes. Existing nodes keep their names, inputs and outputs; new inputs
are appended at the end of each node.

### Added

- **API key authentication.** The Kling AI Authentication node has an optional
  `api_key` input (or the `KLING_API_KEY` environment variable). When set it is
  sent instead of the access/secret key JWT, and the access/secret keys become
  optional.
- **Kling 3.0 Turbo** nodes: `Kling 3.0 Turbo Text to Video` and
  `Kling 3.0 Turbo Image to Video` (720p / 1080p, 3-15 s). Turbo uses the
  unified `/tasks` API, which requires an API key. The Task Status node can query it
  through the `/tasks` endpoint.
- **Kling Create Element** - create a multi-image element and get its
  `element_id`. Video Omni and Image Omni accept `element_ids` (comma separated).
- **Kling Subject Angles** - other-angle views of a subject from its frontal image.
- **Kling Multi-Image to Video** (kling-v1-6, up to 4 images) and
  **Kling Reference to Image** (kling-v2-1, subject / scene / style references).
- Text to Video, Image to Video and Video Omni: `4k` mode (kling-v3 / kling-v3-omni),
  every duration from 3 to 15 s, and multi-shot storyboards through the new
  `shot_list` input (one `seconds|prompt` shot per line). Text to Video `shot_type`
  also accepts `intelligence`.
- Video Omni: `sound`, `element_ids`, `video_refer_type` and `keep_original_sound`
  inputs.
- Image to Video / Keyframe Video: `kling-v2-5-turbo` model.
- Motion Control: `keep_original_sound` input.
- Image Generation: `kling-v2-1` model and the `21:9` aspect ratio.
- Image Omni: `model_name` (`kling-image-o1` / `kling-v3-omni`), `4k` resolution and
  `auto` / `21:9` aspect ratios.
- Virtual Try-On: `kolors-virtual-try-on-v1-5` model.
- Video to Audio: `sound_effect_prompt`, `bgm_prompt` and `asmr_mode` inputs.
- Advanced Lip Sync: `sound_start_time`, `sound_end_time` and `sound_insert_time` inputs.
- Image Extend: `up_expansion_ratio`, `down_expansion_ratio`,
  `left_expansion_ratio` and `right_expansion_ratio` inputs.
- Voice Clone: `voice_name` input.
- Task Status: endpoints for custom voices, elements, subject angles, multi-image
  video, reference-to-image and the unified `/tasks` API.

### Changed

- The `china` region now points to `https://api-beijing.klingai.com`.
- Motion Control `model_name` offers `kling-v2-6` (new default) and `kling-v3`.
- Video Effects default `effect_scene` is `hug_pro`: the plain `hug`, `kiss`,
  `fight`, `thumbs_up`, `tiger_hug`, `pet_lion` and `3d_cartoon_1` effects were
  discontinued. The effects API no longer takes a model, mode or duration, so those
  inputs are ignored.
- Audio Generation duration is limited to 3-10 s.
- Error handling follows the current Kling error table: invalid-parameter errors
  (1200-1203) fail immediately instead of being retried, and rate-limit,
  concurrency and server errors (1302, 1303, 5000-5002) are retried with backoff.
- API Health Check calls the free `/account/costs` endpoint.
- Camera Control: axis types now send `simple` with a single non-zero axis, and the
  predefined moves `down_back`, `forward_up`, `right_turn_forward` and
  `left_turn_forward` were added. Camera Preset sends `simple` for every preset.

### Fixed

- Image nodes read results from `task_result.images`, and audio nodes from
  `task_result.audios` (MP3 URL), so image and audio results are found.
- Text to Speech is synchronous: the audio comes straight from the create response
  instead of polling a task that does not exist.
- Video Omni sends reference images as `image_url`, and forces `sound` off when a
  reference video is used.
- Motion Control sends the reference image as `image_url`.
- Advanced Lip Sync sends the required sound times and a 0-2 volume (the volume
  input is divided by 10 and capped at 2).
- Avatar sends audio inline as `sound_file` instead of uploading it as a material.
- Image Extend sends the image and four expansion ratios; `aspect_ratio` is
  converted to ratios when none are set.
- Image Recognize uses the synchronous `/v1/videos/image-recognize` endpoint and
  returns the recognized regions as JSON.
- Voice Clone uses the custom-voice API, which takes an audio URL.
- Image Generation no longer sends the unsupported `fidelity` value.
- Text to Video no longer sends `shot_type` values outside `customize` /
  `intelligence`.
- Video Effects sends only the images, as in the effects API reference.
- Video Extend tooltip notes that only kling-v1 / v1-5 / v1-6 videos can be extended.

## [2.1.4] — 2026-05-17

Republish to resolve registry/local version drift. Prior publish attempts
shipped 2.1.1 → 2.1.3 to the Comfy Registry ahead of the GitHub tag, leaving
the local tree at v2.1.0 while the registry advertised 2.1.3. No source
changes vs the 2.1.3 registry build — this version exists so the GitHub tag
and registry version match again.

## [2.1.0] — 2026-05-17

Audit + hardening release following two parallel full-codebase reviews
(API/auth/HTTP/retries vs ComfyUI nodes/I/O/UX) plus first-party verification of
every critical finding. Three critical security/correctness bugs, six high-impact
fixes, ten new utility nodes, and a 49-test suite covering all hardened paths.

### Security — fix immediately

- **JWT / API-secret no longer leaks via exception tracebacks.** Pre-2.1, any
  `requests.exceptions.RequestException` raised inside `_request()` bubbled up
  carrying the original `Request` object — whose `headers["Authorization"]`
  contained the signed JWT (= identity for 30 min). A user pasting their
  ComfyUI console log into a GitHub issue would leak credentials. v2.1 wraps
  every network exception in a new `KlingAPIError` that carries only a safe
  message (`type(e).__name__`) and `raise ... from None` to detach the cause.
  Same fix applied to `upload_asset`. Regression test in
  `tests/test_jwt_and_secrets.py::test_secret_not_in_network_exception_traceback`.
- **Path-traversal block on `task_id`.** `poll_task` interpolated `task_id`
  directly into the request path. A malicious / corrupted workflow passing
  `"../materials/leak"` could pivot to a different endpoint. v2.1
  URL-percent-encodes `task_id` (and the new `get_task_status` helper).
- **SSRF + scheme guard on every download URL.** `download_to_output`,
  `download_to_tensor`, and `FastVideoSaver` previously accepted any URL the
  Kling API (or a user) supplied. A `file://` / `gopher://` URL, or a URL whose
  hostname resolved to `127.0.0.1` / RFC1918 / link-local, could exfiltrate
  local files or pivot into internal services. `_safe_url()` now rejects
  non-`http(s)` schemes and resolves the hostname to block loopback / private /
  link-local / reserved / multicast addresses.
- **`_strip_none` now recurses into lists of dicts.** Kling's `image_list` /
  `video_list` / `shots` / `multi_prompt` all carry dicts inside lists. The
  old function only descended into top-level dicts, so `None` values inside
  these lists reached Kling's strict JSON parser and got a `1000 Invalid
  Parameter` error blamed on the user.

### Fixed — Critical correctness

- **cv2 capture leak on early-fail path.** `load_video_to_tensor` opened the
  capture, checked `cap.isOpened()` *outside* the `try/finally`, and raised
  on failure. cv2 holds ffmpeg file descriptors even when `isOpened()`
  returns False — leaked until the next GC. Now wraps everything in
  `try/finally` with guaranteed `cap.release()`.
- **Memory blow-up on video load fixed.** Old code built a Python list of
  numpy arrays (~3.7 GB for 600 frames of 1080p), stacked it (+3.7 GB), then
  cast to `float32` (+15 GB). Total peak: >22 GB. v2.1 pre-allocates the
  final `[N, H, W, 3]` `torch.float32` tensor up front and fills it
  frame-by-frame — ~3× less peak RAM, no intermediate list, no `np.stack`
  copy.
- **`audio_to_base64_string` no longer crashes on empty waveform.** An empty
  waveform (`shape[-1] == 0`) used to hit `repeats = ceil(MIN / 0)` and
  `ZeroDivisionError`. Now raises a clean `ValueError`. Also handles
  `sample_rate=None` (was `TypeError`) and `sample_rate <= 0`.
- **`time.monotonic()` everywhere in `poll_task`.** Was `time.time()`, which
  drifts on NTP syncs — a 10-minute video generation could time out early or
  loop forever if the system clock jumped.
- **ComfyUI cancellation propagates within ~1 s.** `poll_task` now sleeps in
  1-second chunks and checks `comfy.model_management.throw_exception_if_processing_interrupted()`
  between chunks. Pre-2.1 a user clicking "Cancel" had to wait up to 30 s for
  the next poll interval to end. Also exposes the ComfyUI `ProgressBar` so the
  UI shows estimated progress instead of appearing frozen.
- **`1106 Task Failed` moved from transient to permanent.** Retrying just
  re-queries a known-failed task; net effect was wasted requests + delayed
  error report.
- **`Retry-After` header honored properly.** Was hard-capped at 60 s and
  silently fell back to 5 s on any non-integer value. Now parses
  RFC 7231 HTTP-date format (`Wed, 01 Jan 2099 00:00:00 GMT`) and caps at
  300 s (was 60 s).
- **LipSync `voice_speed` omitted in `audio2video` mode.** Was always set to
  `1.0`, risking a `1000 Invalid Parameter` from Kling for an unexpected
  field in the audio-driven flow. Now `None` unless mode is `text2video`.
- **`download_to_output`, `download_to_tensor`, `FastVideoSaver`: retries +
  partial-file cleanup.** Single-shot downloads used to die on the first
  flaky-CDN response and leave a half-written file in `output/`. Now retry
  3× with exponential backoff and `os.remove` the partial file on each
  failure.
- **`tensor_to_pil` / `tensor_to_base64_string` handles RGBA inputs.** Some
  ComfyUI nodes emit 4-channel images; the old code crashed in
  `Image.fromarray(arr, mode="RGB")` when alpha was present. Now drops alpha
  cleanly.
- **`EMPTY_AUDIO` no longer shared by reference.** `load_audio_to_tensor`'s
  fallback returned `dict(EMPTY_AUDIO)` — a *shallow* copy, so the waveform
  tensor was shared. In-place mutation downstream corrupted the singleton
  for every subsequent call in the worker. New `_empty_audio()` helper
  always clones.
- **Image base64 auto-downgrades to JPEG when >8 MB.** Lossless PNG for 4K
  images easily exceeds Kling's ~10 MB JSON payload limit. v2.1 tries PNG
  first, falls back to JPEG q95/90/85/75 until under the limit. Warns if
  still oversized.

### Fixed — Medium

- **High-quality audio resampling via `torchaudio.functional.resample`.**
  Pre-2.1 used `scipy.interp1d` (linear) or — if scipy was missing — a
  zero-order-hold via `np.linspace`. The latter produced audible aliasing.
  `torchaudio` is always present in a ComfyUI env, so v2.1 uses it first.
- **JWT `nbf` widened from -5 s to -60 s.** Tighter `nbf` rejected tokens
  when the user's local clock was even slightly ahead of Kling's gateway.
- **Polling backoff extended for long tasks + jitter.** Pre-2.1 capped at 8 s,
  so a 15-min video task hammered Kling ~110 times. v2.1 escalates to 15 s
  after 2 min and 30 s after 5 min, with `random.uniform(0, 2)` jitter to
  prevent thundering herds.
- **Token cached on instance for ~25 min.** Was re-HMACed on every request
  including every poll iteration.
- **Bounded LRU client cache + thread lock.** Old `_client_cache` was an
  unbounded module-global dict updated without a lock. v2.1 uses
  `OrderedDict` with `maxsize=8`, a `threading.Lock`, and closes the
  evicted client's `requests.Session` to release sockets. `KlingClient`
  also has a `close()` method and `__del__` fallback.
- **`upload_asset` MIME detection via `mimetypes.guess_type`.** Was a 3-entry
  hardcoded map (png/mp4/wav) that mis-labeled jpg/jpeg/mp3/m4a/etc.
- **`KlingDirect_TTS` exposes `voice_speed` and `voice_language`.** Pre-2.1
  hardcoded both, making it strictly less useful than `KlingDirect_TTSAdvanced`.
- **Filenames truncated to 200 chars.** Avoids Windows `MAX_PATH` (260)
  failures when a long URL or prompt-derived filename hits the limit.
- **Filename extension allow-list.** `download_to_output` now rejects
  URL-derived extensions that aren't `[a-z0-9]{1,8}`.
- **Exception chaining via `KlingAPIError`.** All error paths now raise a
  single typed exception with `code` and `status_code` attrs (was bare
  `Exception(f"...")`).
- **Added `1100 Invalid Video Duration` to the error-code map.**

### Added — New nodes (10)

- **`KlingDirect_RegionSelector`** (Config) — switch between
  Singapore (default) / China / US Kling endpoints, with a `custom_base_url`
  field for self-hosted proxies. Wraps an existing auth.
- **`KlingDirect_CameraPreset`** (Config) — 15 cinematic presets
  (`orbit_left`, `dolly_in`, `zoom_in`, `pan_right`, `tilt_up`, `crane_up`,
  `roll_cw`, etc.) emit a `KLING_CAMERA` dict ready to wire into
  text-to-video / image-to-video. Includes an `intensity` scaler.
- **`KlingDirect_AspectRatioPicker`** (Config) — given an IMAGE tensor,
  outputs the closest valid Kling `aspect_ratio` string. Perfect for I2V
  pipelines where you want the output ratio to match the input.
- **`KlingDirect_CostEstimator`** (Config) — pure local — no API call.
  Heuristic credit cost for text2video / image2video / image / TTS /
  upscale by model + duration + mode + n.
- **`KlingDirect_TaskStatus`** (Config) — one-shot status check (no
  polling, no download). Returns `status` string + raw `result_json` for
  asynchronous workflow chaining.
- **`KlingDirect_LipSyncFromUrl`** (Video) — convenience wrapper accepting
  `video_url` + `audio_url` directly. Skips the local download-and-reupload
  round-trip when both assets are already hosted.
- **`KlingDirect_KeyframeVideo`** (Video) — image-to-video with both
  **start** and **end** frame (Kling's `image_tail`). Smoothly interpolates.
- **`KlingDirect_VideoToFile`** (Config, OUTPUT_NODE) — write a ComfyUI
  IMAGE batch to a real `.mp4` via `cv2.VideoWriter`. Useful for exporting
  Kling output without VideoHelperSuite. Choice of `mp4v` / `avc1` / `MJPG`.
- **`KlingDirect_ApiHealthCheck`** (Config) — pings `/v1/videos/effect-templates`
  to verify auth + connectivity. Returns `is_healthy` (BOOLEAN) + status
  message. Great for debugging "why isn't my workflow running."
- **`KlingDirect_VoiceCatalog`** (Config) — pure local. Dumps the preset
  voice catalog as formatted JSON for browsing.

### Added — Tests (49)

- **`tests/test_jwt_and_secrets.py`** (10 tests) — JWT structure (HS256
  RFC 7519), bit-exact HMAC signature verification, token caching, the
  secret-leakage regression (mocked `RequestException` with an
  `Authorization` header attached), debug-log scrub, `_strip_none` list
  recursion, `Retry-After` parsing (seconds + HTTP-date + garbage + cap).
- **`tests/test_polling_and_retries.py`** (9 tests) — `1106` permanence,
  poll termination on `succeed`, raising on `fail`, URL-encoding of
  `task_id`, timeout, monotonic-clock assertion, transient HTTP retry,
  permanent Kling error fast-fail, ComfyUI interrupt propagation.
- **`tests/test_conversions_and_nodes.py`** (30 tests) — tensor↔base64
  roundtrip with RGB and RGBA, empty / None / negative `sample_rate`
  guards, `_empty_audio()` cloning, `_sanitize_filename` Windows
  reserved chars + length cap, `_safe_url` scheme guard + loopback block,
  cv2 cap-release-on-failed-open, `download_to_output` retry +
  no-partial-files, all 10 new nodes (camera preset axis values,
  aspect-ratio picker direction, cost estimator scaling, voice catalog
  JSON shape, MP4 writer round-trip).

Run: `python -m pytest tests/` — **49/49 passing**.

### Deferred to v2.2

- ComfyUI `ProgressBar` is wired but Kling has no real `%` field — we
  estimate from `elapsed / timeout`. Worth replacing if Kling adds a
  proper progress field.
- A real `KlingDirect_TaskCancel` node (Kling's cancel endpoint isn't
  publicly documented yet — verify before shipping).
- Async / non-blocking generation pair (`Submit` → `Receive`) — needs
  ComfyUI workflow-state plumbing.
- `KlingDirect_VoiceBrowser` dynamic dropdown that fetches voices via API
  (Kling's `voice/list` is undocumented).
- Auto-tweak prompt + retry on `1302 Content Policy` (UX risk — silently
  altering user input).

## [2.0.0] — 2026-04-26

Previous release. Notable fixes per git history:
- cv2 cap leak on MemoryError
- sample_rate guard
- LipSync text2video inputs
- Upscale shared empty-audio tensor
