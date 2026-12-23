# ComfyUI-Kling-Direct

Full-featured ComfyUI custom-node pack for [Kling AI](https://app.klingai.com/global/)'s direct API. Video generation (text-to-video, image-to-video, Kling 4.5 Preview, Kling 4.0 and 4.0 Flash, Kling 3.0 Turbo, lip-sync, advanced face-aware lip-sync, motion control, avatar, video extend, omni-video, multi-image-to-video, effects), image generation (text-to-image incl. Kling Image 4.0, image-omni, reference-to-image, image extend, virtual try-on, subject angles, recognize, upscale), elements, and audio (TTS, text-to-audio, voice cloning, video-to-audio).

48 nodes. Direct API — no third-party middleware.

## Install

ComfyUI Manager → **Install Custom Nodes** → search **"Kling Direct"** → Install. Restart ComfyUI.

Manual:
```
cd ComfyUI/custom_nodes
git clone https://github.com/IxMxAMAR/ComfyUI-Kling-Direct
pip install -r ComfyUI-Kling-Direct/requirements.txt
```

The pack needs `requests` and `opencv-python` (see `requirements.txt`). ComfyUI itself does not install `opencv-python`; everything else the pack uses comes with ComfyUI.

## Authentication

1. Get a Kling **access key** + **secret key**, or a single **API key**, from the Kling developer console at https://kling.ai/dev (requires KYC activation on a new account).
2. Drop in the **Kling AI Authentication** node, paste the keys (they're masked). Or set the env vars `KLING_ACCESS_KEY` / `KLING_SECRET_KEY` (or `KLING_API_KEY`) and leave the fields blank.
3. Wire the `auth` output into every other Kling node.

When an API key is set it is used instead of the access/secret key pair. **Kling 3.0 Turbo, Kling 4.0, Kling 4.5 Preview and Kling Image 4.0 require an API key.**

The Authentication node only passes on what you type into it. Blank fields are filled from the environment variables when a request is sent to Kling.

A new **Kling API Health Check** node verifies auth + connectivity in one click — `is_healthy` BOOLEAN + a status string. Use it to debug "why isn't my workflow running."

## Region

Optional **Kling Region Selector** node sits between Auth and the rest of the workflow and switches the API base URL:
- `singapore` — `https://api-singapore.klingai.com` (default; global accounts)
- `china` — `https://api-beijing.klingai.com`
- `us` — `https://api-us.klingai.com`

## Nodes

### Video
- **Text to Video** — Kling 4.5 Preview (API key, up to 45 s, `std` = 480p draft, `pro` / `4k` = 1080p), Kling 4.0 / 4.0 Flash (API key, durations up to 30 s / 20 s, 21:9) and Kling v3 / v2.5-turbo / v2.6 / v2-master / v1.6 with aspect ratio, duration, mode (pro/std/4k), sound, cfg_scale, optional camera control, and multi-shot storyboards (`shot_list`, or `shot_type = intelligence`).
- **Image to Video** — image-driven generation (incl. Kling 4.0 / 4.0 Flash / 4.5 Preview), optional `image_tail` for end frame, camera control, multi-shot `shot_list`.
- **Keyframe Video (Start+End)** *(v2.1 new)* — convenience wrapper for image-to-video that takes a start AND end image, 3-45 s depending on the model.
- **Kling 3.0 Turbo Text to Video / Image to Video** *(v2.2 new, API key required)* — 720p / 1080p, 3-15 s.
- **Draft to Video** *(API key required)* — turn a Kling 4.5 Preview draft (`std`) into a 1080p video from its `task_id`, within 14 days. Paste the `task_id` of the draft you reviewed, and mute or remove the Text / Image to Video node: it makes and bills a new draft on every queue.
- **Video Omni** — Kling Omni models (incl. Kling 4.0 / 4.0 Flash) with multi-image / video references via `@image1`, `@video1` prompt syntax, elements (`element_ids`), `sound`, multi-shot, and 4k.
- **Multi-Image to Video** *(v2.2 new)* — up to 4 subject reference images (kling-v1-6).
- **Video Extend** — append N more seconds to a previous Kling video by `video_id` (kling-v1 / v1-5 / v1-6 videos only).
- **Lip Sync** — standard lip-sync, `audio2video` or `text2video` (TTS) mode.
- **Lip Sync (URLs)** *(v2.1 new)* — convenience wrapper for the URL-only case.
- **Advanced Lip Sync** — face-aware lip-sync with explicit face_index + volume. Connect an AUDIO (e.g. TTS) to send it inline instead of an `audio_url`; the video still needs a public URL.
- **Motion Control** — apply motion from a reference video to a still image.
- **Avatar Generation** — digital-human animation from an image + optional audio.

### Image
- **Image Generation** — Kling v3 / v2.1 / Image 4.0 text-to-image, 1k / 2k (4k / 8k for Image 4.0), up to 21:9, batch up to 9.
- **Image Omni** — image-conditioned generation with reference images and elements; kling-image-o1, kling-v3-omni (4k) or kling-4.0 (up to 8k).
- **Reference to Image** *(v2.2 new)* — subject, scene and style references (kling-v2-1).
- **Image Extend** — outpainting by expansion ratios or to a target aspect ratio.
- **Virtual Try-On** — Kolors clothing transfer (v1 / v1-5).
- **Subject Angles** *(v2.2 new)* — other-angle views of a subject from its frontal image.
- **Multi-Shot** — legacy node; its endpoint is not part of the current Kling API reference, use Subject Angles instead.
- **Image Recognize** — segments subject, head, face and clothing regions; returns the result as JSON.

### Audio
- **Text to Audio** — ambient / SFX generation by text (3-10 s).
- **Text to Speech** *(v2.1: now exposes voice_speed + voice_language)* — quick TTS with a voice_id.
- **TTS Advanced** — full TTS with speed + language.
- **Voice Clone** — create a custom voice from an audio URL (5-30 s); returns a reusable `voice_id`.
- **Video to Audio** — generate sound effects / music for a video URL, with optional prompts and ASMR mode.

### Effects
- **Video Effects** — `hug_pro`, `kiss_pro`, `pet_dance`, etc. on one or two images (see the Kling Video Effects Center for the full list).
- **Effect Templates** — fetch available templates JSON.
- **AI Upscale** — image or video upscaling.

### Config / utilities
- **Kling AI Authentication** — access_key + secret_key (or api_key) + debug toggle.
- **Region Selector** *(v2.1)* — switch API endpoint.
- **Camera Control** — manual 6-axis camera input, or one of the predefined moves (`down_back`, `forward_up`, `right_turn_forward`, `left_turn_forward`).
- **Camera Preset** *(v2.1)* — 15 cinematic presets (`orbit_left`, `dolly_in`, `zoom_in`, `pan_right`, etc.) with intensity scaler.
- **Aspect Ratio Picker** *(v2.1)* — closest valid Kling ratio for a given IMAGE.
- **Cost Estimator** *(v2.1)* — local credit estimate by model + duration + mode.
- **Task Status** *(v2.1)* — one-shot status check (no polling, no download) for async chaining.
- **API Health Check** *(v2.1)* — verify auth + connectivity (calls the free `/account/costs` endpoint).
- **Voice Selector** — preset voice dropdown.
- **Voice Catalog** *(v2.1)* — dump the full preset catalog as JSON.
- **Create Element** *(v2.2 new)* — create a multi-image element and get its `element_id` for Video Omni / Image Omni.
- **Element / Asset Upload** — upload arbitrary assets to Kling materials API.
- **Video Loader / Raw File Loader / Raw File Saver** — local I/O helpers, limited to ComfyUI's input, output and temp folders.
- **Fast Video Saver** — stream-download a video URL to disk without loading into a tensor (OOM safe).
- **Video to File (MP4)** *(v2.1)* — write a ComfyUI IMAGE batch to `.mp4` via cv2.VideoWriter.

## v2.3 Highlights

- **Kling 4.0, Kling 4.0 Flash and Kling Image 4.0** through the existing generation nodes (new values at the end of each model list).
- File inputs are limited to ComfyUI's input, output and temp folders; downloads must be public https URLs; the API is only contacted at the official Kling gateways.
- The Cloud Uploader node and the Region Selector `custom_base_url` input were removed.

## v2.2 Highlights

- **Kling 3.0 Turbo** text-to-video and image-to-video, with API key authentication.
- **4k mode, 3-15 s durations and multi-shot storyboards** on Text to Video, Image to Video and Video Omni.
- **Elements**: create them with Create Element, use them in Video Omni and Image Omni.
- **New nodes**: Multi-Image to Video, Reference to Image, Subject Angles.
- **Request/response fixes** for image and audio results, Text to Speech, Video Omni, Motion Control, Advanced Lip Sync, Avatar, Image Extend, Image Recognize, Voice Clone and Video Effects.
- **Error handling** follows the current Kling error table.

See [`CHANGELOG.md`](CHANGELOG.md) for full details.

## v2.1 Highlights

- **Security:** JWT / API secret no longer leaks via exception tracebacks; SSRF + scheme guard on all downloads; path-traversal block on `task_id`.
- **Memory:** `load_video_to_tensor` pre-allocates the final tensor — ~3× less peak RAM (was OOM on 600-frame 1080p videos).
- **Correctness:** cv2 cap leak fixed on early-fail path; empty-waveform crash fixed; `time.monotonic()` everywhere; LipSync `voice_speed` omitted in `audio2video`; `1106` moved to permanent (was useless retries); high-quality `torchaudio` resampling.
- **UX:** ComfyUI cancellation propagates within ~1 s; `ProgressBar` wired; long-task polling backoff extended with jitter; `Retry-After` HTTP-date support.
- **+10 new nodes** (see "v2.1 new" tags above).
- **Tests** — `python -m pytest tests/` (all mocked, no real Kling calls).

See [`CHANGELOG.md`](CHANGELOG.md) for full details.

## Security & Privacy

- API keys are masked in the Auth node and never logged.
- v2.1 ensures the signed JWT never appears in tracebacks even when the network errors out — safe to share your ComfyUI console log when reporting a bug.
- Requests (and your key) only go to the official Kling gateways. The pack only downloads result files, over https, from Kling's own domains or hosts the Kling API returned.
- Local files are read and written only inside ComfyUI's input, output and temp folders.

## Tests

```
python -m pytest tests/
```

Every HTTP method is mocked — **no real Kling API calls are made**.

## License

MIT — see `LICENSE`.
