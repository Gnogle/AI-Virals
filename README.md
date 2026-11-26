# Clip Finder

Clip Finder is a Python 3.10+ command-line tool that transcribes long videos, finds strong short-form moments with an LLM, snaps timestamps to transcript boundaries, and saves ranked clips. It runs natively on Windows, macOS, and Linux; WSL and Docker are not required.

## Setup

1. Install Python 3.10 or newer.
2. Install FFmpeg and ensure both `ffmpeg` and `ffprobe` are on `PATH`. On Windows, download a static build from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) and add its `bin` folder to `PATH`, or place `ffmpeg.exe` and `ffprobe.exe` in this project's `bin/` folder.
3. Create and activate a virtual environment, then install the project dependencies:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   On macOS/Linux, activate with `source .venv/bin/activate`.
4. Copy `config.example.yaml` to `config.yaml` and set a model appropriate for your runtime. Copy `.env.example` to `.env` for API credentials.
5. For local transcription, install the optional backend with `python -m pip install "faster-whisper>=1.0" "av>=11,<19"`. The PyAV upper bound avoids an incompatible `av.open` API change. A CUDA-compatible PyTorch/CTranslate2 setup is optional; CPU mode works without it but is slower.
6. Google Trends is optional. Install its adapter with `python -m pip install ".[google-trends]"`; the package is lazily imported only when `trends.provider` is `google_trends`.

The standalone yt-dlp executable is fetched to `bin/` on first URL use. The installer checks the GitHub latest-release tag before replacing an existing executable. In the Windows GUI, Settings can download or update FFmpeg; the contents of the BtbN release archive's `bin/` directory are copied into the application's `bin/`, including `ffmpeg.exe`, `ffplay.exe`, `ffprobe.exe`, and their runtime dependencies. The application prefers its bundled tools over system `PATH` versions.

## Desktop GUI

Launch the native Qt desktop application with:

```powershell
python -m clipfinder.gui
```

The CLI also provides `python clipfinder.py gui`. Paste a URL or browse/drop a media file, optionally add context about the video or the moments to prioritize, then select **Analyze**. Analysis runs on a worker thread; progress and logs remain responsive, and **Cancel** requests cancellation between audio chunks, transcript windows, and model calls. Cached audio, transcripts, and map-window results are reused. The results table supports sorting and timestamp edits; edits are written immediately to JSON and SQLite. History is ordered by the clips JSON file's modification time.

GUI-entered provider credentials are stored in the operating system credential store through `keyring` (Windows Credential Manager on Windows). If Credential Manager rejects a save, Clip Finder falls back to a DPAPI-encrypted file scoped to the current Windows account. Credentials are never written in plaintext to YAML or `.env`. The CLI also supports provider API-key environment variables and `.env`.

For Google AI Studio transcription, add secondary keys in Settings using **Add Google API key**. Keys are stored in the OS credential store; configuration stores only opaque key-slot identifiers. Quota errors and request timeouts switch the current chunk to another key; the per-request timeout defaults to 300 seconds and can be changed in Settings or with `google_transcription_timeout_sec`. Progress reports the active key, timeout, and failover error. Each completed transcription chunk is cached locally so a later run can resume without retranscribing completed chunks. Use keys from separate Google Cloud projects when the quota is project-scoped; multiple keys in one project may share the same limit.

The media preview uses Qt Multimedia. Remote analysis downloads audio only; use **Download video for preview** or export to fetch the video when needed. Local media files remain in place and are used directly for preview/export.

### Build a Windows executable

Use Windows PowerShell from any directory to build a versioned portable application package and its standalone updater. The script uses `.venv` when present, installs the project requirements and PyInstaller, then builds both PyInstaller specs:

```powershell
.\build.ps1
```

To build only the standalone updater, without installing the application's heavier requirements or rebuilding the app package, run:

```powershell
.\build.ps1 -Updater
```

The version is maintained in `clipfinder/__init__.py` as `__version__`; increment it before each release. The build produces `dist/ClipFinder/ClipFinder.exe`, `dist/ClipFinder-v<version>-windows-x64.zip`, and `dist/ClipFinderUpdater.exe`. Publish the versioned ZIP at the URL in `latestversion.json` and publish `ClipFinderUpdater.exe` beside it in the same `builds/` directory. Existing user files not included in the new ZIP are left untouched. Use `-SkipDependencyInstall` when the selected environment already has all requirements and PyInstaller, or `-PythonPath` to select a specific Python executable. With PyInstaller 6, bundled `bin/` files are placed in `dist/ClipFinder/_internal/bin/`; the app resolves this bundled directory automatically. You can also create `dist/ClipFinder/bin/` after building for writable yt-dlp updates or additional tools. Test the executable on a clean Windows machine because Qt multimedia backends and system codec availability can vary.

The GUI checks the published release feed shortly after startup and provides a **Check for updates** button for manual checks. Choosing **Download update** downloads the updater from the release ZIP's `builds/` directory and starts it. The updater downloads the ZIP, waits five seconds, closes all `ClipFinder.exe` processes, and replaces or adds only the files listed in the ZIP. The feed is `https://s3.g.megas4.com/qoybymcwxuntnn3vooeiv5rvbye62bxeohq3m/ai-virals/latestversion.json`; its `version` is compared with `clipfinder.__version__`, and `[VERSION]` in its `link` or `release` URL is expanded.

## Local Models

Start an OpenAI-compatible server such as LM Studio and load a chat/instruct model. Then configure `llm_model` and `llm_base_url` in `config.yaml` (LM Studio commonly uses `http://localhost:1234/v1`). For example:

```yaml
transcriber: local
whisper_model: large-v3
device: auto
compute_type: default
vad_filter: true
llm_provider: local
llm_model: qwen2.5-14b-instruct
llm_base_url: http://localhost:1234/v1
llm_timeout_sec: 1800
llm_max_output_tokens: 32768
llm_reasoning_effort: low
```

Local chat completions are streamed so a slow model can keep the HTTP connection active while generating. `llm_timeout_sec` limits how long the client waits for data; `llm_max_output_tokens` is a hard cap on generated tokens, including reasoning tokens. The default is 32,768 tokens; for local GPT-OSS models, `llm_reasoning_effort` (low, medium, or high) adds the corresponding instruction to the system message and defaults to low. Map and ranking prompts request compact JSON and bound the number and size of clip descriptions. Timeouts are not automatically retried, avoiding a second long generation after a stalled request.

### Low-VRAM Preset and Context Sizing

For a GPU with about 6 GB of VRAM, start with a 7B instruct model quantized to `Q4_K_M` in LM Studio or Ollama. In the model server, set a context window of at least 12K tokens for the low-VRAM preset (13K or larger gives more headroom), and offload only as many layers as fit alongside the model's context/KV cache. Keep the server context setting and GPU offload controls in the model server; Clip Finder does not silently change them.

The preset uses a 5-minute transcript window with 45 seconds of overlap, minimum-size three-candidate trend batches, 320-character trend excerpts, at most 15 trend candidates/20 terms, `small` Whisper with `int8`, and at most five final clips. It preserves explicit YAML values, and command-line values take precedence over both:

```powershell
python clipfinder.py context-estimate
python clipfinder.py context-estimate --preset low_vram
python clipfinder.py analyze "F:\Media\interview.mp4" --preset low_vram
python clipfinder.py config-show --preset low_vram
```

`config-show` prints dotted setting names, effective values, and their source (`default`, `preset`, `config file`, or `CLI`). API-key-shaped values are redacted. In `config.example.yaml`, preset-controlled keys are commented out so copying the file does not silently override a selected preset.

Estimates use a documented heuristic of 150 spoken words per minute, 1.35 tokens per word, per-stage prompt/output reserves, and a 15% margin. They are planning guidance, not tokenizer measurements; dense speech, long instructions, model-specific tokenization, vision payloads, and server templates can change actual usage. The CLI estimates from the configured window duration and does not load the transcript. Set `local_llm.server_context_tokens` to the server's configured limit to receive a warning when the recommendation exceeds it. Context-overflow errors identify the failed stage, estimated requirement, configured limit, and reduction options; they are not retried.

The default fixture estimates about 13,312 tokens per request; `low_vram` estimates about 8,192. The reduce-stage output reserve scales with requested top-N (up to 4,096 tokens), reflecting the bounded number of clip objects. Smaller windows and batches lower peak memory but create more model calls and usually increase total runtime. The preset does not guarantee that a particular model or vision backend fits in 6 GB; reduce `frame_max_width`, `frames_per_request`, `max_candidates_for_trends`, or the window size further if the server still runs out of memory. When local Whisper is used, Clip Finder releases its transcriber and asks Torch to clear cached CUDA allocations before initializing the LLM provider.

Run:

```powershell
python clipfinder.py analyze "https://www.youtube.com/watch?v=VIDEO_ID" --top-n 10
python clipfinder.py analyze "F:\Media\interview.mp4" --window-min 8 --overlap-sec 75
python clipfinder.py analyze "F:\Media\interview.mp4" --context "Interview with a pediatrician; prioritize practical advice for new parents."
```

## API Providers

For OpenAI transcription, set `transcriber: api`; for Google AI Studio transcription, set `transcriber: google` and `transcription_model: gemini-3.5-transcribe`. Gemini transcription requests word-level timestamps and uses the same `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) credential as Google text and vision. The GUI reuses the Google key saved in the OS credential store. Install the `google-genai` dependency from `requirements.txt` to use this backend. For a local OpenAI-compatible Whisper server, set `transcriber: custom` and configure `transcription_base_url` (for example, `http://127.0.0.1:8000/v1`). After all audio chunks are transcribed successfully, Clip Finder posts to `/v1/models/unload` to release the server model. An unload error is logged but does not discard the transcript. For hosted OpenAI LLM analysis, set `llm_provider: openai`; for Claude, use `llm_provider: anthropic`; for Gemini through Google AI Studio, use `llm_provider: google`. Google AI Studio supports Gemini text and vision models in both provider selectors. Select model names supported by your account in `llm_model` or `visual_analysis.model`. Put credentials in `.env` or the process environment, never in YAML. Set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) for Google AI Studio:

```dotenv
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...
YOUTUBE_API_KEY=...
CUSTOM_WHISPER_API_KEY=...
```

Example:

```yaml
transcriber: api
llm_provider: anthropic
llm_model: claude-3-5-sonnet-latest
```

Google AI Studio example:

```yaml
llm_provider: google
llm_model: gemini-3.8-flash
visual_analysis:
    provider: google
    model: gemini-3.8-flash
```

Enter the model ID as shown in Google AI Studio (for example, `gemini-3.8-flash`), without the `models/` resource prefix. Older Gemini 2.5 models may return 404 for API keys that have not previously used them.

```powershell
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --transcriber api --llm-provider openai --llm-model gpt-4o-mini --download-video
```

The OpenAI and Google transcription backends split audio into overlapping chunks and restore source-relative timestamps. Gemini transcription uses 10-minute chunks and the dedicated `gemini-3.5-transcribe` model. Transcripts and per-window LLM responses are cached under `output/<video_id>/`, so successful stages are reused on reruns. API keys should not be committed; `.env` is ignored by git.

## AI Video Analysis

Visual analysis is disabled by default and does not download video or initialize a vision SDK unless enabled. Enable it in Settings, add `visual_analysis.enabled: true` to `config.yaml`, or pass `--visual` for a run. Use `--no-visual` to turn off a config-enabled run. Candidates mode samples only the transcript shortlist and its padded ranges; full mode samples the entire video and can add ffmpeg scene cuts. A configured `max_frames` is always enforced.

```yaml
visual_analysis:
    enabled: true
    mode: candidates
    frame_interval_sec: 5
    use_scene_detection: true
    max_frames: 600
    frame_max_width: 768
    frames_per_request: 6
    provider: local
    model: qwen2.5-vl-7b-instruct
    base_url: http://localhost:1234/v1
    video_quality_max_height: 480
    candidate_padding_sec: 10
    visual_weight: 0.3
```

Example run and overrides:

```powershell
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --visual --visual-mode candidates --visual-interval 5 --visual-model qwen2.5-vl-7b-instruct --visual-provider local --visual-max-frames 600
python clipfinder.py analyze "F:\Media\interview.mp4" --visual --visual-mode full --keep-frames
```

The local provider uses an OpenAI-compatible vision endpoint, such as LM Studio or Ollama; use a model and endpoint that accept image inputs. Qwen2.5-VL 7B is a practical local starting point; larger Qwen2.5-VL variants favor detail when VRAM allows, while LLaVA 1.6 is another widely supported choice. Verify the selected server exposes image input for the exact model. OpenAI, Anthropic, and Google AI Studio are also supported and may incur per-image/token charges. Before the GUI starts a paid-provider run, it asks for confirmation with a conservative upper-bound estimate based on `max_frames`: frames, batched requests, approximately 1,000 image tokens per frame, and a rough five seconds per request. Exact image tokenization and latency vary by provider and resolution. The CLI logs the planned frame/request estimate before model calls. For 1-4+ hour videos, `candidates` mode is recommended: frame count follows selected clip duration rather than total runtime. In `full` mode the adaptive interval widens as needed to stay under `max_frames`; scene detection may use additional frame slots. At 600 frames, expect up to 100 requests at six frames per call; elapsed time and paid cost vary substantially by model, endpoint throughput, image resizing, and provider pricing.

Visual frames and validated observations are cached in `output/<video_id>/visual.json`. Frame images are temporary by default and deleted after inference; pass `--keep-frames` to retain them under `visual-frames/` (the GUI retains them while visual analysis is enabled to show the selected clip's frame strip). A visual-stage error is logged and falls back to transcript-only ranking. Troubleshooting: install ffmpeg and ffprobe, verify the URL can be downloaded by yt-dlp, confirm the configured model accepts images, check the endpoint `/v1` URL and credentials, and lower `frame_max_width`, `frames_per_request`, or `max_frames` if the model server runs out of memory. Scene detection is provided by ffmpeg; no OpenCV or PySceneDetect dependency is required.

## Viewer Signals

Viewer and audio signals are disabled by default. With `signals.enabled: false`, analysis does not import or call signal providers, access signal caches, or add signal output. When enabled, yt-dlp metadata may provide YouTube's per-video heatmap, archived `live_chat` subtitles may provide chat activity, and the optional audio substage computes loudness, dead air, speech-rate, and (when explicitly enabled) YAMNet sound-event tracks. Positive signals can reorder analysis windows and add timestamped context; `signals.analysis.scoring` remains `legacy` by default. Signals are never allowed to change snapped clip start/end times.

```yaml
signals:
    enabled: true
    grid_sec: 1
    max_total_boost: null
    audio:
        enabled: true
        loudness: true
        silence: true
        speech_rate: true
        baseline_window_sec: 300
        dead_air_min_sec: 2.0
        dead_air_percentile: 15
        pause_gap_sec: 0.8
        sound_events:
            enabled: false
            laughter_classes: [Laughter, Baby laughter, Belly laugh]
            applause_cheer_classes: [Applause, Clapping, Cheering, Crowd]
            low_threshold: 0.1
            high_threshold: 0.5
            smoothing_sec: 1.0
    analysis:
        prefilter_mode: reorder       # reorder | skip (skip is opt-in)
        prefilter_skip_fraction: 0.5
        prompt_hints: true
        scoring: legacy               # legacy | signal_boost
        signal_boost_weight: 0.15
        signal_boost_cap: 5
        min_transcript_score_for_signal_boost: 50
        fusion_weights: {}
    viewer:
        enabled: true
        heatmap: true
        chat_replay: true
        chat_log_path: null
        keep_raw_chat: false
        reaction_tokens: [lol, lmao, kek, pog, omg, haha]
        baseline_window_sec: 600
```

Heatmap values are YouTube's relative engagement values, clamped to `0..1`; they are not absolute viewer counts and are not comparable between videos. The provider projects each native bucket onto the configured grid without filling gaps, and every projected cell retains its original bucket boundaries and width. Peak prominence is the positive difference between a bucket value and the rolling median in the configured baseline window; candidates must reach `0.12` prominence and are separated by at least 30 seconds. Upload age, audience size, video topic, and platform sampling can all affect the heatmap, so treat peaks as review cues rather than proof of a moment's quality.

Chat is bucketed on the same grid. `chat_rate` is normalized from the ratio of the current bucket's message count to the preceding rolling baseline: baseline-level activity is `0`, and a rate four times baseline or higher is `1`. If there is no preceding history, the video-wide average is used. `chat_reaction_share` is the share of messages in a bucket matching any configured `reaction_tokens`. These are simple activity indicators, not sentiment analysis. Replay timestamps are corrected when they appear to start at a trimmed-VOD offset; negative/pre-stream and out-of-duration messages are reported and excluded.

To inspect availability without downloading media, use `signals-probe`. It reports metadata heatmap bucket count/widths and whether yt-dlp lists archived chat; a private or unavailable video does not stop later URLs in the same command. After an enabled analysis, `signals-show` reads the aggregate cache:

```powershell
python clipfinder.py signals-probe "https://youtu.be/VIDEO_ID"
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --signals
python clipfinder.py signals-show VIDEO_ID
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --no-signals
```

You can also import an existing chat log with `--chat-log chat.csv` or configure `signals.viewer.chat_log_path`. CSV columns may be named `timestamp` (or `time`, `offset`, `seconds`) and `text` (or `message`, `chat`). JSON accepts an array of objects, an object with a `messages` array, or JSON Lines with the same fields. Timestamps may be seconds or `HH:MM:SS(.mmm)`. Rows outside the video duration and malformed rows are skipped and summarized in warnings.

Only time-bucket message/reaction counts and normalized tracks are written to `output/<video_id>/signals.json`; message text and usernames are not cached. Downloaded replay subtitles are deleted after parsing by default. Setting `signals.viewer.keep_raw_chat: true` retains the downloaded replay under `output/<video_id>/chat-replay/`; use this only when retaining raw chat is appropriate. Imported source files are read in place and are not copied into the cache.

### Audio Signals

With `signals.enabled: true`, `signals.audio.enabled` controls audio-only providers. `--no-audio-signals` disables those providers for one `analyze` run while leaving viewer signals enabled. ffmpeg decodes mono 16 kHz signed 16-bit PCM through a bounded pipe; the decoder retains only fixed-size PCM blocks plus one-second summaries, never the full audio waveform. The prepared audio cache is used when available; local video is extracted when needed. ffprobe validates the input before decoding. An ffmpeg error is reported as an optional signal warning and does not abort clip analysis.

Loudness uses one-second RMS dB values and a centered rolling-median local baseline. The energy-surge mapping is `clamp((level_db - baseline_db - 3) / 15, 0, 1)`: changes under 3 dB map to zero, and 18 dB or more above the local baseline maps to one. This adapts to both quiet speakers and consistently loud sources. Loud background music or game audio inflates loudness; this limitation is not corrected in this phase.

`dead_air` is a separate negative-role track. It marks runs at or below the configured RMS percentile that last at least `dead_air_min_sec`; a flat audible signal is not labeled dead air, while digital silence below -60 dBFS is. Dead air is boundary-refinement context, not positive evidence, and the score helper rejects negative-role boost requests.

When word timestamps exist, `speech_rate` uses words per second in a five-second trailing window and compares it with a rolling median. A rate at or below 1.25 times baseline maps to zero; three times baseline maps to one. `pause_density` is the share of adjacent word pairs whose end-to-next-start gap meets `pause_gap_sec`, summarized over five seconds. Without word timestamps, speech rate falls back to segment characters per second at five-second native resolution and lower confidence; pause density is unavailable. Without a transcript, both speech tracks are marked unavailable while audio energy tracks can still run.

YAMNet is a separately enabled, optional sound-event provider that emits `laughter` and `applause_cheer` tracks. It requires FFmpeg, the optional CPU runtime (`python -m pip install onnxruntime`), and a verified model download; the model is not bundled or downloaded automatically. Fetch the pinned Apache-2.0 model and class map with `python clipfinder.py signals-fetch-model yamnet`, review the displayed source and license, then confirm installation. The provider uses mono 16 kHz float PCM in fixed-size reads and 32-frame inference batches; it stores only track scores, not the waveform. Model and class-map SHA-256 values are pinned and checked. Track thresholds and smoothing are configurable under `signals.audio.sound_events`; signal cache keys include model and class-map hashes and provider settings. The class map derives from AudioSet labels; see [NOTICE.md](NOTICE.md) for attribution and license details.

`signals-show` can filter by track and time range. `signals-compute` computes selected tracks from a local media file, using its cached transcript for speech rate only when one exists:

```powershell
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --signals --no-audio-signals
python clipfinder.py signals-compute "F:\Media\interview.mp4" --from 00:20:00 --to 00:25:00 --tracks loudness,dead_air,speech_rate,laughter,applause_cheer
python clipfinder.py signals-fetch-model yamnet
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --signals --signal-scoring signal_boost
python clipfinder.py analyze "https://youtu.be/VIDEO_ID" --signals --signal-prefilter skip --signal-skip-fraction 0.5
python clipfinder.py signals-explain VIDEO_ID [CLIP_ID]
python clipfinder.py signals-show VIDEO_ID --track loudness --from 00:20:00 --to 00:25:00
python clipfinder.py signals-show VIDEO_ID --track dead_air --from 00:20:00 --to 00:25:00
```

To use the attached local Whisper FastAPI server, select `custom` as the transcription backend. Configure the OpenAI-compatible `/v1` base URL and model name; the default values match the server documented in `API.md`:

```yaml
transcriber: custom
transcription_base_url: http://127.0.0.1:8000/v1
transcription_model: large-v3-turbo
```

The model value is sent for OpenAI SDK compatibility; the server uses the model loaded at startup. Leave `CUSTOM_WHISPER_API_KEY` unset when server authentication is disabled, or set it when `API_KEY` is configured on the server. In the GUI, enter the optional key in Settings; it is stored in the OS keyring. Clip Finder continues to split audio into overlapping chunks for long recordings and converts each returned timestamp back to the full-video timeline.

## Commands

```text
python clipfinder.py analyze <url-or-file> [--transcriber local|api|custom|google] [--whisper-model large-v3]
    [--preset default|low_vram]
    [--transcription-model NAME] [--transcription-base-url URL]
    [--llm-provider local|openai|anthropic|google] [--llm-model NAME] [--llm-base-url URL]
    [--top-n 10] [--min-len 20] [--max-len 90] [--window-min 10] [--overlap-sec 90]
    [--language auto] [--context TEXT] [--download-video] [--visual|--no-visual]
    [--visual-mode candidates|full] [--visual-interval SECONDS] [--visual-model NAME]
    [--visual-provider local|openai|anthropic] [--visual-max-frames N] [--keep-frames]
    [--output-dir output]
python clipfinder.py list <video_id>
python clipfinder.py export <video_id> [--fast] [--source URL-or-file]
python clipfinder.py update-ytdlp
python clipfinder.py context-estimate [--preset default|low_vram] [--window-min N]
python clipfinder.py config-show [--preset default|low_vram]
python clipfinder.py signals-probe <url> [<url> ...]
python clipfinder.py signals-show <video_id> [--track NAME] [--from T] [--to T] [--output-dir output]
python clipfinder.py signals-compute <audio-or-video-file> [--from T] [--to T]
    [--tracks loudness,dead_air,speech_rate,laughter,applause_cheer] [--output-dir output]
python clipfinder.py signals-fetch-model yamnet [--yes]
python clipfinder.py signals-explain <video_id> [<clip_id>] [--output-dir output]
python clipfinder.py feedback-list [--video ID] [--type EVENT_TYPE] [--output-dir output]
python clipfinder.py feedback-summary [--video ID] [--output-dir output]
python clipfinder.py feedback-delete --video ID | --all [--yes] [--output-dir output]
python clipfinder.py feedback-export-labels OUT.json [--videos ID,...] [--include-exported]
    [--min-positives N] [--include-excerpts] [--output-dir output]
python clipfinder.py analyze <url-or-file> [--signals] [--no-audio-signals]
python clipfinder.py trends-lookup <term> [<term> ...] [--provider wikipedia|google_trends|youtube]
python clipfinder.py evaluate-init <source> [<source> ...]
python clipfinder.py evaluate <labels.json> [--variants NAME[,NAME...]] [--variants-file FILE]
    [--top-n 3,5,10] [--iou 0.3] [--repeats 1] [--output-dir output] [--dry-run] [--yes]
```

The `analyze --update-ytdlp` flag also forces an update before processing a URL. By default, only audio is downloaded. `--download-video` prepares video during analysis; otherwise, `export` downloads remote video on demand. Frame-accurate export re-encodes; `--fast` uses stream copy and may cut at nearby keyframes.

## Evaluation Harness

Create an annotation skeleton, then fill in `good_moments` with the human-labeled moments. Times accept seconds or `HH:MM:SS(.mmm)`; labels are validated and are never included in analysis or provider inputs.

```powershell
python clipfinder.py evaluate-init "https://youtu.be/VIDEO_ID" > labels.json
```

Example annotation:

```json
{
    "videos": [
        {
            "source": "https://youtu.be/VIDEO_ID",
            "context": "Interview about practical health advice",
            "good_moments": [
                {"start": "00:01:12", "end": "00:01:48", "note": "Complete answer with a clear payoff"}
            ]
        }
    ]
}
```

Run the built-in trend comparison. `--dry-run` only estimates calls and provider requests; it does not fetch metadata or invoke analysis. Actual paid-provider runs show a confirmation prompt unless `--yes` is supplied.

```powershell
python clipfinder.py evaluate labels.json --dry-run
python clipfinder.py evaluate labels.json --top-n 3,5,10 --iou 0.3 --repeats 3
python clipfinder.py evaluate labels.json --variants trends_off,trends_on --yes
python clipfinder.py evaluate labels.json --variants signals_off,signals_on,signal_boost --yes
```

## Feedback Labels

The GUI stores feedback locally in `output/clips.db`. The **Log feedback** setting is on by default and can be disabled at any time. Feedback is not sent anywhere. The **Feedback** tab lets you filter events, review derived labels and ranking agreement, delete selected events or all events, and export labels. The CLI provides the same review and deletion workflow. Deletion requires confirmation unless `--yes` is supplied.

Export labels for the existing evaluation harness with:

```powershell
python clipfinder.py feedback-summary
python clipfinder.py feedback-export-labels feedback-labels.json --include-exported
python clipfinder.py evaluate feedback-labels.json --dry-run
```

The exported main file keeps the existing `videos[].source/context/good_moments` schema. Explicit good ratings and opted-in manual additions are included; retimed clips use their corrected bounds; the latest explicit bad rating excludes a clip. Exported clips are included only with `--include-exported`. Titles and transcript excerpts are omitted unless `--include-excerpts` is requested. Rejected moments and skipped videos are written to `feedback-labels.rejected.json` beside the labels file. Unknown source URLs/paths are skipped because evaluation needs a source.

Feedback-derived labels have selection bias: most feedback concerns clips the current model already proposed, so evaluations measure agreement with acceptance of the current model's picks. Manual additions reduce this bias by recording moments the model missed, but hand-labeled videos remain the gold standard for `evaluate`. In B2, these labels will be subject to the leave-one-video-out rule so a video's own feedback cannot influence its evaluation run.

Custom variants can be supplied with `--variants-file` as YAML:

```yaml
variants:
    signal_skip:
        signals_enabled: true
        signal_prefilter: skip
        signal_skip_fraction: 0.4
    high_signal_weight:
        signals_enabled: true
        signal_scoring: signal_boost
        signal_boost_weight: 0.2
    short_windows:
        window_min: 5
        overlap_sec: 45
    stronger_trends:
        trends:
            enabled: true
            trend_weight: 0.25
    google_trends:
        trends:
            enabled: true
            provider: google_trends
            google_anchor_term: YouTube
    youtube_trends:
        trends:
            enabled: true
            provider: youtube
            youtube_max_units_per_run: 40
            youtube_max_units_per_day: 80
```

Select them with `--variants short_windows,stronger_trends --variants-file variants.yaml`. Variants with the same base-analysis settings share their map/reduce run; changes to model, context, windowing, or other base inputs run separately. Downloads and transcripts are shared with normal analysis, while evaluation results are isolated under `output/evaluations/<timestamp>/`. JSON and Markdown reports include per-video results, micro/macro metrics, repeat spread, paired descriptive differences, trend rank impacts, and redacted config snapshots. Fewer than 10 labeled videos is explicitly flagged; paired differences are not significance claims.

For example, a Markdown summary row may look like:

```text
| trends_on | 5 | 0.600 | 0.240 | 0.714 | 2.000 |
```

The JSON report retains the underlying per-video matches and repeat mean/min/max/standard deviation.

## Trend Lookup (Experimental)

Trend lookup is disabled by default. A run uses exactly one provider selected by `trends.provider`: `wikipedia`, `google_trends`, or `youtube`. Providers supply signals to the existing trend stage; they do not blend signals from multiple sources. To keep provider comparisons reproducible, configure the provider, geo, language, and timeframe in the same run settings.

Wikipedia pageviews remain the default. Before enabling it, replace `REPLACE_WITH_CONTACT` in `trends.user_agent` with a real contact address. Wikipedia does not support geographic filtering; `trends.language` selects the Wikipedia edition.

Google Trends uses the optional, unofficial `pytrends` integration. The upstream repository was archived in April 2025 and says it is looking for maintainers, so Google may change the endpoint or block requests without notice. Clip Finder paces requests, enforces `max_requests_per_run`, caches results, and reports block warnings. During video analysis, the configured LLM selects one concise topic-specific anchor from extracted terms by default (`trends.google_auto_anchor: true`). This adds one cached LLM completion for that topic/context/model; the LLM chooses semantic fit, not search popularity, so a relevant phrase may still be an imperfect scale reference. Set `google_auto_anchor: false` to use `trends.google_anchor_term` directly. That configured term is also used by standalone `trends-lookup`, which has no video context, and as a fallback if selection fails. Every batch includes the same anchor to calibrate Google's separate 0-100 scales; an overly popular anchor can flatten smaller terms, while an obscure one can make them saturate. The provider score combines 60% recent relative level and 40% recent surge; a 1x recent/baseline ratio maps to 0 surge points and 3x or higher maps to 100. Partial observations are omitted. These are relative-interest estimates, not search-volume counts.

YouTube Data API v3 requires a key from `YOUTUBE_API_KEY` or a key saved in GUI Settings (OS credential store). `trends.youtube_max_units_per_run` and `trends.youtube_max_units_per_day` impose conservative local caps; defaults are 40 and 80 units. `search.list` and `videos.list` calls each cost one unit in the current quota model. Google also documents a separate 100-call/day `search.list` bucket; `trends.youtube_max_search_calls_per_day` defaults to 100. The API's default 10,000-unit daily allocation is shared by other endpoints, and quotas reset at midnight Pacific Time. Clip Finder tracks its own usage in the existing trend cache and stops before exceeding its configured caps. Search result totals and sampled view counts are approximate indicators, not an exact measure of audience interest. A YouTube API key may have a project-specific quota lower than Google's documented defaults.

Trend lookup only writes `trends.json` unless the existing trend scoring option is enabled. It does not change the base clip scoring or ranking logic.

Run a lookup without analyzing a video:

```powershell
python clipfinder.py trends-lookup "term one" "term two" --provider wikipedia --geo US --language en --timeframe 7d
python clipfinder.py trends-lookup "term one" "term two" --provider google_trends --geo US --language en --timeframe 7d
python clipfinder.py trends-lookup "term one" "term two" --provider youtube --geo US --language en --timeframe 7d
```

Signals are cached in `output/clips.db`; successful results use a 24-hour TTL and no-confident-match results use a 6-hour TTL by default. Configure `max_candidates_for_trends`, `extraction_batch_size`, `excerpt_chars`, `max_terms`, `max_requests_per_run`, and `max_consecutive_failures` under `trends` to bound model context/provider traffic and stop repeated network failures (the breaker threshold defaults to three).
Signals are cached in `output/clips.db`; successful results use a 24-hour TTL and no-confident-match results use a 6-hour TTL by default. Google cache entries are scoped to their anchor term. Configure `max_candidates_for_trends`, `extraction_batch_size`, `excerpt_chars`, `max_terms`, `max_requests_per_run`, and `max_consecutive_failures` under `trends` to bound model context/provider traffic and stop repeated network failures (the breaker threshold defaults to three).

When trend lookup is enabled, Clip Finder asks the LLM to judge whether each extracted term is central to the candidate, then applies at most one capped relevance-weighted boost after the existing ranking, visual blend, and timestamp snapping. Terms must also be present in the clip's transcript range. `score` remains the final score; `base_score` records the pre-trend score. Use `trends.min_trend_relevance`, `trends.min_transcript_score_for_boost`, `trends.trend_weight`, and `trends.trend_max_boost` to configure the guardrails. Trend details are stored with each clip and in `trends.json`.

Audit stored results with:

```powershell
python clipfinder.py trends-explain <video_id>
```

The command prints each clip's base score, term signal and relevance, qualification outcome, trend contribution/boost, and final score.

Results are written to `output/<video_id>/clips.json`, `clips.csv`, and `clips.md`; `output/clips.db` indexes results across videos. Local files use a stable path-and-size hash as the video ID and have no timestamp URL. YouTube clips include `youtu.be` timestamp links.

## Troubleshooting

- **FFmpeg not found:** install FFmpeg and confirm `ffmpeg -version` and `ffprobe -version` work in the same terminal, or place both executables in `bin/`.
- **Local transcription says faster-whisper is missing:** run `python -m pip install faster-whisper` inside the active environment.
- **CUDA/model loading errors:** set `device: cpu` and an appropriate `compute_type` in `config.yaml`; the first local run downloads model weights.
- **Local LLM connection refused:** start the model server, check its base URL, and ensure the configured model name matches the loaded model.
- **API authentication/rate limits:** verify the corresponding environment variable and account access. Transient 429 and server errors are retried with exponential backoff.
- **Remote download failures:** update yt-dlp with `python clipfinder.py update-ytdlp`; some sites may require authentication or have region restrictions.
- **Export cannot find the source:** pass `--source` to `export`, or rerun analysis with the original URL/file available in saved metadata.

## Tests

Run unit tests without network calls or API keys:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -vv -s --tb=short
```
