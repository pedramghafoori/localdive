# MiniCPM-o 4.5 duplex experiment

The optional evaluation uses the [OpenBMB native C++ engine](https://github.com/OpenBMB/llama.cpp-omni/tree/a64932ec615e1463158129feaf2f0752d0c07a2e) and [pinned public GGUF bundle](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf/tree/47eeee5b877167846601d816a192f9a2ee62fc25). It needs no server or account. The normal assistant does not launch this benchmark. Run only in the LocalDiveVision repository after the regular setup. The first install needs internet access and roughly 20 GB free for model assembly, dependencies and compilation. The download helper checks SHA-256 against the pinned model manifest.

```sh
uv venv --python 3.12 build/omni-env
uv pip install --python build/omni-env/bin/python cmake==4.5.1 ninja==1.13.2
git clone --depth 1 https://github.com/OpenBMB/llama.cpp-omni build/omni
git -C build/omni fetch --depth 1 origin a64932ec615e1463158129feaf2f0752d0c07a2e
git -C build/omni checkout --detach FETCH_HEAD
export PATH="$PWD/build/omni-env/bin:$PATH"
cmake -S build/omni -B build/omni/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build/omni/build --target llama-omni-test-duplex llama-omni-server llama-omni-cli -j 10
build/omni-env/bin/python scripts/setup-omni.py
```

To rerun offline, use the regular assistant environment for the synthetic input generator.

```sh
.venv/bin/python scripts/bench-omni.py
.venv/bin/python scripts/bench-omni.py --interval 0
```

## Protocol

The upstream duplex test keeps one native session and its attention cache for all 20 chunks. Each chunk has one 768 × 480 image and one second of mono 16 kHz PCM. The replay uses the same native generated Documents list, loading progress and Records saved toast as the other benchmarks. The first five frames sample replay indices 0, 30, 60, 90 and 120. Later frames hold the idle state. The synthetic 200 ms notification intentionally aligns with a sample. This does not test detection across arbitrary sampling phases.

The test injects two synthetic English questions via Kokoro starting at 4 and 12 seconds. They ask for the prior notification and current title respectively. The reference WAV is also generated locally. The benchmark does not record the microphone, capture real displays, play replies or execute actions. Temporary media under the ignored build directory is removed on exit. Synthetic timing logs remain there. Do not repurpose this file-based runner for personal media.

One-second spacing follows upstream's duplex cadence. Zero spacing stress-tests backpressure. Total latency measures submission to the end of the language-model decode call and includes queueing. It excludes the time needed to accumulate the input, speech synthesis completion, audio playback and action execution. The native test prints zeroes for separate encode and prefill fields that are not populated in this engine revision. Report only measured quantities. The harness uses NumPy linear quantiles.

## Measured results and deployment choice

December 15, 2026, Apple M5 Max, 128 GiB, macOS 27.0. Release build with Metal, 8192-token context, Q4_K_M language model, FP16 audio, vision and speech modules, seed 42. The ten model files passed SHA-256 validation. The native session completed 20 of 20 one-second chunks in 19.155 seconds measured from first push through session end. This follows the requested 1 Hz pacing, with the first frame submitted immediately. The frame submission to decode median was 150.40 ms and p95 was 238.33 ms (n = 20). Sixteen chunks were listening decisions, four were speaking decisions. The first response correctly recalled “records saved” at chunk 7. The second correctly identified “Documents” at chunk 15. Token2Wav logged five generated audio chunks, totaling 4.44 seconds. Audio quality was not auditioned.

The other local benchmark began partway through this run. These are shared-load numbers. An initial reporting script rejected a timing line when concurrent audio diagnostics split it. The native process exited successfully, and the revised parser recovered all 20 end-to-end timings from the original log. It separates stdout from stderr on subsequent runs. Only the 1000 ms Metal configuration was measured. The optional CoreML vision files were installed and validated with `scripts/setup-omni.py --coreml`, but no CoreML or zero-spacing performance claim is made.

The engine showed useful multimodal recall. Two simple answers are not a general accuracy score. This upstream runner exchanges media through paths on disk, and the measured protocol batches a second of audio per frame. Those properties conflict with the assistant’s in-memory screen and microphone handling and immediate interruption goals. Keep the runner isolated from user media and desktop control. Its timings cannot be treated as microphone-to-action measurements.
