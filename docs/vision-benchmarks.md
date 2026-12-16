# LocalDiveVision measurements

Measured December 15, 2026 on one Apple M5 Max MacBook Pro with 128 GiB unified memory, macOS 27.0 (26A428), Python 3.12.15 and Ollama 0.40.2. One active display. No customer data entry, communications, payments or production edits. The tests below exercise different parts of the assistant. None is an OSWorld run.

## Current release · F

Earlier sections below describe previous releases. Median / p95 times are in milliseconds. F summarizes 352 px previews in up to 18 tokens, keeps app and motion context, and samples substantial changes after 380 ms. Small changes can wait three seconds. Fine text may be missed.

| Warm run | E replay | F replay | E live | F live |
|---|---:|---:|---:|---:|
| Seconds | 20 | 20 | 30 | 30 |
| Captured / selected / summarized | 600 / 25 / 13 | 600 / 25 / 25 | 874 / 39 / 13 | 877 / 34 / 12 |
| Summaries per second | 0.65 | 1.25 | 0.43 | 0.40 |
| Inference | 239 / 354 | 53 / 87 | 380 / 471 | 199 / 331 |
| Frame to summary | 336 / 1011 | 57 / 226 | 469 / 1085 | 712 / 737 |
| Total inference seconds | 3.50 | 1.39 | 5.17 | 2.38 |
| Mean system GPU | 60.83% | 48.11% | 53.96% | 44.86% |
| Median system CPU | 11.45% | 9.10% | 19.15% | 10.30% |

Both replay modes matched the expected loading, 200 ms alert and dismissal labels in all four cycles. During progress animation, summary rate rose from 0.5 to 2 per second. Live runs saw different activity. Median live frame-to-summary time increased, including time waiting to group changes. There were no stale drops. GPU readings cover the whole Mac with 18 samples per replay and 28 per live run. The 35% goal remains open.

### Voice and interruptions

Three generated voices spoke eight commands with and without added noise at 15 dB signal-to-noise ratio. The comparison used four CPU threads and 200 ms padding. Scores count exact normalized word matches.

| Recognizer | Clean / 24 | Noisy / 24 | Inference ms, 48 trials |
|---|---:|---:|---:|
| Moonshine Base | 22 | 14 | 11 / 20 |
| Parakeet v3, selected | 24 | 22 | 32 / 49 |
| Parakeet v2 | 24 | 20 | 41 / 65 |
| Whisper Large v3 Turbo | 24 | 18 | 582 / 723 |

With 224 ms of silence, 12/12 routine phrases matched the direct route versus 7/12 with streaming alone. Speech onset to interruption took 161 / 298 ms. Speech end to decision took 342 / 391 ms, before dispatch. Reducing silence to 128 ms gave 246 / 319 ms but risks splitting natural pauses. Synthesis took 853 / 996 ms. The sub-100 ms interruption and sub-250 ms action goals remain open.

All 12 generated overlapping commands interrupted and matched. Three echo-only trials and 30 seconds of white noise caused no interruptions or commands. Through the Mac speakers and microphone all three guided engines matched 3/3 prompts. A polite launch brought Calculator forward. A longer question gave no response on one attempt and another was interrupted. With a static test window, Dive answered a screen question and accepted “Open Calculator” during the reply window. Speech detection followed the interrupting audio start by 282 ms. Dispatch followed recognition by 62 ms. Actual speaker cutoff was not measured. Double Escape stopped the worker in 239 ms. Human speech and room noise still need testing.

### Planning

On a rendered two-button task each engine matched 10/10 warm trials. Ollama Qwen 4B took 384 / 403 ms, 27B took 1381 / 1417 ms and standalone 4-bit MLX-VLM 4B took 341 / 344 ms. First calls took 441, 2776 and 3307 ms respectively with different cache states. Ollama also uses MLX here and prompt formats differ. Sharing the resident 4B model avoids a second copy. Complex requests retain 27B. Cancelling ten active 27B requests released the client in 23 / 27 ms. GPU completion and audible interruption are separate measurements.

[MiniCPM-o 4.5 on Metal](omni.md) processed all 20 generated one-second chunks and answered both fixture questions. Submission to decode took 150 / 238 ms, excluding audio accumulation and playback. The runner needs files on disk, so live screen and microphone data stay out of it.

Run these from the checkout after the setup described under Reproduce. Optional installers download additional models. Use generated media only for the separate MiniCPM experiment.

```sh
.venv/bin/python scripts/bench-vision.py EF 20 --synthetic
.venv/bin/python scripts/bench-vision.py FE 30
.venv/bin/python scripts/bench-asr.py --install
.venv/bin/python scripts/bench-barge.py
.venv/bin/python scripts/bench-voice.py
.venv/bin/python scripts/setup-ground.py --compare
.venv/bin/python scripts/bench-engines.py
.venv/bin/python scripts/bench-interrupt.py
```

## Live desktop

Times are median / p95 in milliseconds. The short live runs observed changing desktop content sequentially, including setup activity. No identical sequence of user activity is implied.

| Mode | Seconds | Frames | Capture fps | Capture or detection ms | Selected | Summaries | Summaries/s | Summary ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A · upstream MSS capture loop | 15 | 699 | 46.59 | 20.56 / 26.86 | — | — | — | — |
| B · ScreenCaptureKit and selection | 15 | 437 | 29.07 | 7.90 / 26.27 | 27 | — | — | — |
| C · temporal Qwen, 640 px, 60 tokens | 20 | 584 | 29.15 | 8.19 / 26.43 | 38 | 36 | 1.80 | 440.72 / 632.32 |
| D · temporal Qwen, 416 px, 32 tokens | 20 | 580 | 28.94 | 10.21 / 25.73 | 37 | 36 | 1.80 | 359.69 / 395.68 |

A uses the original LocalDive MSS capture method at its native size, polled as fast as possible. Its timing measures a blocking capture call. A does not exercise the full upstream agent. B–D use 1600 × 1034 frames and a 30 Hz cap. Their timing starts at the frame presentation timestamp and ends just after change detection, including unchanged frames. A higher polling rate can include duplicates. Only the button test below measures a known UI change. A and B have no continuous semantic inference. C and D use warm local Qwen 3.5 4B and count completed calls, including multi-frame inputs, before shutdown. One pending event per display can be replaced. The capture counter recorded zero stale drops in these completed short runs.

| Mode | Resource samples | CPU % | RSS MiB | System GPU % |
|---|---:|---:|---:|---:|
| A | 14 | 21 / 22 | 102 / 103 | 26.5 / 48 |
| B | 14 | 11 / 17 | 151 / 164 | 24.5 / 33 |
| C | 18 | 61 / 81 | 3817 / 3843 | 96 / 97 |
| D | 18 | 56 / 78 | 3835 / 3840 | 95 / 97 |

Roughly one sample per second. CPU uses one core as 100%. Short runs include the benchmark, its children and Ollama runners with full executable paths. The updated sampler also counts processes named simply ollama. RSS is summed resident process memory. It can double count shared pages and miss GPU allocations. Ollama separately reported 6.47 GB for the 4B runner early on and 12.64 GB for 4B plus 23.39 GB for 27B later. GPU is device-wide from IORegistry. Other applications and background downloads were active. macOS thermal state stayed nominal during the short runs. No reliable watts, die temperature or total attributable unified memory measurement was obtained.

The menu bar launcher awaiting microphone permission used 0.0% CPU at ps precision and 53.16 MiB RSS (median and p95, 15 one-second samples). This is a waiting state with no active microphone. It does not estimate the cost of active listening.

## Three-minute live run and recovery

An initial longer run lost its ScreenCaptureKit connection during a concurrent live fixture test. A shorter run had also disconnected. The feed now invalidates the affected display and cancels pending work before up to three reconnect attempts for this specific error. A simulated interruption test exercised invalidation and reconnection. The actual OS failure was not forced again.

The isolated capture rerun completed 180.04 s at 29.26 fps with 5,268 frames, 333 selections, 331 summaries (1.839/s), no stale drops and no reconnects. Detection took 7.60 / 25.59 ms and inference 321.39 / 392.93 ms. Across 168 samples, CPU was 51.6 / 69.4%, RSS 13,557 / 13,569 MiB and device GPU 94.5 / 96%. Thermal state remained nominal. Both Qwen models were resident. Tests and a synthetic recall request ran during this window. This was an observation workload, not an all-day stability test or a live microphone session.

In the initial run 371 non-integration tests passed and two integration tests were excluded from that run. The separate opt-in control suite passed all 12 checks. Only one physical display was available. Secondary mapping, physical-key handling and interruption recovery have automated coverage. Physical F8 and double Escape, audible feedback and optional login launch were outside the initial automated tests. See the follow-up for live microphone coverage.

## Controlled tasks

* **Synthetic replay with real inference.** A 1280 × 800 generated document list shows a loading bar, a 200 ms saved notification and a return to idle every five seconds. B selected 19 of 450 frames over 15 s, detection 2.18 / 3.60 ms. C and D each captured 600 frames at 30.03 fps over 20 s and summarized 25 of 25 selected frames. C inference took 368.55 / 493.68 ms and D took 322.51 / 357.62 ms. Both recognized progress and the brief notification. Summaries sometimes invented progress or repeated dismissed content. There is no validated semantic accuracy score for arbitrary desktop video.
* **Recall after dismissal.** In a separate five-second synthetic replay, the 27B planner received the final frame and recent 4B observations. Asked what the vanished notification said, it answered “Records saved” in 2.565 seconds (one trial). No action was dispatched.
* **Controlled live window.** An AppKit fixture changed background color. A pixel detector observed the change in 29.47 / 46.08 ms across 20 trials. From the fixture requesting the color change to receipt of its button callback, Accessibility took 138.62 / 159.04 ms (10/10) and direct coordinates took 34.05 / 50.71 ms (10/10). Preauthorized fixture only, no model, voice or F8 delay. Each task was a single button press.
* **Synthetic speech and live button.** Ten generated “Click counter” utterances from three voices were fed in real time to the local decoder. The test only allowed an exact matching instruction to press the named button in the test process. All ten reached the callback. Task time from speech onset was 1232.92 / 1303.01 ms and from speech end was 511.49 / 524.62 ms. The fixture supplied approval. The test omits the physical microphone, physical F8, speech playback and reasoning. Two earlier attempts stopped early, once after losing capture and once when input or focus changed. Their partial samples are excluded.
* **Synthetic voice decisions.** Three sets of 12 Kokoro clips across three voices covered scroll up/down, open Calculator and press Tab. The same clips yielded 20/36 correct direct decisions from streaming recognition and 30/36 after a Moonshine Base recheck. In the first paired set, speech onset to interruption callback was 155.58 / 298.39 ms (12), synthesis 862.23 / 992.51 ms (12), and end of speech to a correct decision 420.39 / 453.70 ms (11). This measures callback time, not audible silence. Runs vary with synthesis. No real-world accent or noise score is established.
* **Visual grounding and planning.** Ten generated two-button layouts, one target per layout. Deixis 4B in MLX returned a point inside Continue on 10/10 (582 / 10589 ms including first load). Qwen 3.5 27B selected the correct named action on 10/10 (1180 / 5515 ms including first generation). These are separate prediction tasks without desktop dispatch. The planner received both button labels. The samples are too simple to predict general task success.

Nearest-rank p95 for capture and model trials. NumPy linear interpolation for speech and live action trials. Small sample p95 estimates are unstable.

## Decisions

D reduced live median summary latency by about 18% and p95 by 37%. The smaller preview can lose small text, so action grounding uses the larger current frame. D was the initial default. The follow-up below measures the previous default E. The fast path bypasses the 27B planner. The main remaining costs are model startup, continual GPU use during motion, speech endpoint detection and planning. The voice pipeline lowered the minimum speech/silence windows from 96/380 ms to 64/320 ms and added a second pass on uncertain speech. Overlapping playback is deliberately cancelled and the utterance must be repeated.

The [OpenBMB demo](https://github.com/OpenBMB/MiniCPM-o-Demo) targets CUDA. [llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni) supports Metal and full-duplex MiniCPM-o 4.5. Its proactive decision loop and speech pipeline are promising, but separate speech and action control made interruption, approval and measurement independently testable. This was an implementation review, not a local MiniCPM speed test. Ollama selected its MLX runner for Qwen, so these are not independent Ollama versus MLX engine scores. The upstream Deixis Ollama package failed to load a required tensor. The [original weights](https://huggingface.co/eschatialabs/Deixis-4B) worked through [MLX-VLM](https://github.com/Blaizzy/mlx-vlm). This Homebrew Ollama installation lacked structured-output support. The planner requests JSON and rejects invalid responses locally.

[OpenAI’s Skydive evaluation](https://openai.com/index/meet-skydive/) uses OSWorld 2.1. These local tasks differ in scope, environment, permissions and scoring. No speed or success-rate equivalence is claimed.

## GPU tuning and live voice follow-up

E keeps full-speed capture, action invalidation and the same memory budget. It groups successive updates on each display. Changes with a bounding box covering at least 1.5% of the display can start a new summary after 850 ms, smaller ones after three seconds. A salient intervening frame can still appear in the next inference. This reduces background work. It can delay summaries, and some very brief changes can be missed. On-demand planning still gets the current screen.

Paired 25-second runs on the same Mac used a warm 4B model. Each row has 23 device-wide GPU samples. These estimates include other GPU clients. Live desktop changes varied and automated tests ran during part of the comparison. The deterministic replay is the better controlled workload. Inference seconds sum completed call durations, including CPU work. They do not measure GPU active time or energy.

| Input and mode | Frames / selected | Summaries | FPS | Inference seconds | Mean GPU | GPU median / p95 | CPU median / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Replay D | 750 / 31 | 31 | 30.02 | 9.17 | 73.30% | 90 / 96% | 30.0 / 65.8% |
| Replay E | 750 / 31 | 16 | 30.01 | 4.44 | 65.83% | 75 / 93% | 18.8 / 47.4% |
| Live D | 727 / 46 | 46 | 29.04 | 15.95 | 95.17% | 95 / 96% | 56.1 / 62.3% |
| Live E | 728 / 46 | 12 | 29.07 | 5.08 | 59.26% | 63 / 96% | 20.7 / 59.6% |

Live detection was 7.35 / 26.02 ms for D and 11.16 / 27.15 ms for E. Individual live summaries were slower at 415 / 522 ms for E versus 339 / 393 ms for D. There were no stale drops, reconnects or thermal warnings. GPU peaks remain high. E correctly recalled “Records saved” after dismissal in a separate synthetic trial (3.185 s). Replay inference was 295 / 359 ms for D and 272 / 399 ms for E.

All four app permissions passed. The app now waits for an actual microphone buffer before showing Listening. To check event categories without recording speech or screen contents, quit Dive and run `open -n build/LocalDiveVision.app --env DIVE_DIAGNOSTICS=1 --args --start`. Only this opt-in run writes monotonic timestamps and category names to `build/check-PID.log`. Relaunch normally to disable. While listening, `.venv/bin/python scripts/bench-stop.py --live-fixture` opens an isolated window and posts two Escape events 150 ms apart. The first live trial observed worker exit 221 ms after the second event. The feed and dedicated Ollama listener stopped too. This exercises the real event tap via generated key events.

The tuned build repeated the live emergency stop in 222 ms. Both runs left the menu open and stopped the worker, screen capture and private server. 374 non-integration tests passed on the tuned version, including startup without microphone data and privacy checks for diagnostic events.

The built-in MacBook microphone produced live partial and final recognition events in the signed launcher. Subsequent interruptions cancelled the pending instructions. That initial run did not verify a completed Calculator action through the microphone. The Mac speakers were muted and left unchanged. A separate controlled test injected a synthesized “Open Calculator” at the input callback, went through the real streaming listener, command worker and control layer, launched Calculator, verified its foreground state and requested a spoken response. Run it with `.venv/bin/python scripts/check-command.py --open-calculator` while Dive is stopped. It tests the software path with real desktop control. It cannot verify acoustic input or audible output.

## Live launch retest

After the speakers were unmuted, the signed launcher heard a low-amplitude, locally synthesized “Open Calculator” through the MacBook microphone and Calculator started. The original direct path matched only two-word launch commands. Longer requests could enter the slower planning path and be interrupted. The improved parser handles complete polite launch requests for the existing supported apps, preserves rejection of negated and compound requests from the direct path, and waits for focus to transfer before reporting success. The launcher now shows a cancellation notice when manual input or speech interrupts an active command.

With a separate test window in front, the revised launcher heard “Please open the calculator” over the same speaker-to-microphone path. Calculator became the foreground application. The dispatch notification arrived 61 ms after the instruction event and the response event arrived after 117 ms (one trial, excludes utterance and recognition time). No microphone recording or transcript was saved. This checks the acoustic path using generated speech. It does not establish accuracy for any particular human speaker. The revised worker exited 251 ms after the second generated Escape event. All 386 non-integration tests passed on this revision.

## Reproduce

After setup, stop the assistant for isolated runs. Start a dedicated server in one terminal, then use a second terminal in the checkout for the remaining commands. Close the dedicated server with Control-C afterward.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11439 ollama serve
```

```sh
.venv/bin/pytest -q -m 'not integration'
.venv/bin/python scripts/bench-vision.py AB 15
.venv/bin/python scripts/bench-vision.py B 15 --synthetic
.venv/bin/python scripts/bench-vision.py CD 20 --synthetic
.venv/bin/python scripts/bench-vision.py CD 20
.venv/bin/python scripts/bench-vision.py D 180
.venv/bin/python scripts/bench-vision.py DE 25 --synthetic
.venv/bin/python scripts/bench-vision.py DE 25
.venv/bin/python scripts/bench-recall.py
.venv/bin/python scripts/bench-ground.py
.venv/bin/python scripts/bench-ground.py --plan
.venv/bin/python scripts/bench-voice.py
```

The next two tests open a temporary window and operate its Counter button. Use a quiet desktop with screen and input permissions. Leave the mouse and keyboard alone until the fixture closes. Do not run simultaneous capture jobs.

```sh
VISION_LIVE_BUTTON=1 .venv/bin/pytest -s -q tests/test_vision_control.py
.venv/bin/python scripts/bench-button.py --live-fixture
```
