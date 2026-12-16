# LocalDiveVision for Apple Silicon

This fork adds a native menu bar assistant to LocalDive. The original cross-platform guide follows below. **Use the Dive launcher for the local-only workflow.** The upstream CLI, MCP server, optional providers and setup wizard are separate entry points.

## Start on this Mac

In Finder, open the project’s `build/LocalDiveVision.app` and choose **Start / restart listening** from **○ Dive**. The filled circle means the service is starting or active. Open the menu for status, partial English transcripts and errors. Wait for **Listening** before speaking. Double Escape within 600 ms stops the assistant. Quit or Stop from the menu also works.

Try “Open Calculator”, then “Actually, Safari” and “What changed on this screen?” Watch the floating transcript near the bottom of the screen. Speak over a reply to interrupt. Dive checks overlapping speech against its own voice and asks you to repeat ambiguous requests. Headphones can reduce echo. It keeps up to six recent exchanges for two minutes in memory. Say “Clear conversation” to clear conversation context. Screen history expires separately.

* Anyone audible nearby can open Calculator, TextEdit, Safari, Finder, Notes or Calendar and scroll the front window. There is no wake word. Keep the pointer over the intended window. “Press Tab” can advance focus directly in supported read-only browsing contexts.
* Clicks, other keys and every model-planned action require a fresh physical F8 (often Fn+F8) within 12 seconds. Check the app, label or point first. Escape cancels. Plans stop after five steps. Small pointer movements pause work for 350 ms and Dive checks the target again. Movement during approval, deliberate mouse movement, typing or saying “cancel” interrupts work. Check the screen before retrying.
* There is no arbitrary typing, shell execution, purchasing or messaging tool. An approved click can still have consequences. Avoid sensitive workflows. A reported press confirms dispatch, not the business outcome.
* Visual memory can miss, misread or repeat a change. The assistant may decline an action on a busy screen. Retry once animations settle. If capture disconnects, restart. Check the actual screen before retrying an action.

## Installation and commands

On Apple Silicon with Xcode command line tools, Homebrew Ollama in /opt/homebrew/bin and uv, run these commands from the checkout. Setup downloads public models and dependencies. Reserve at least 50 GB for installation and temporary downloads.

```sh
./dive setup
./dive doctor
./dive start
./dive stop
./dive restart
```

For an optional three-phrase microphone comparison with desktop actions disabled, run `./dive voice-test`. Follow the menu prompts, then run `./dive restart` to resume normal listening. On a fresh install the comparison requires Whisper, so first run `.venv/bin/python scripts/bench-asr.py --install`.

Grant the built app Screen & System Audio Recording, Accessibility, Input Monitoring and Microphone under **System Settings → Privacy & Security** when asked. Restart after changing permissions. Doctor reports screen, ax and input as true and mic as 3 when allowed. A 0 means macOS has no microphone decision yet. Rebuilding this locally signed app can require reauthorization. Keep the app inside build. For optional automatic startup at the next login use `./dive login-on` and undo with `./dive login-off`. Leave this off on shared Macs. `./dive menu` opens without listening.

Use `./dive build` after native changes or `./script/build_and_run.sh` to rebuild and restart. If model startup fails, quit Dive, check for another server on port 11439 and rerun setup. Keep that port reserved for this assistant. For development, start the local server as shown in [the benchmark report](docs/vision-benchmarks.md). Use `.venv/bin/python -m localdive.vision` for foreground troubleshooting only with a trusted terminal and local permissions. It prints live status including transcripts. Do not redirect this to a file.

## How it works

ScreenCaptureKit requests 30 frames per second per active display, without audio or cursor. It streams BGRA pixels through pipes and uses the display’s logical bounds for Retina mapping. A reduced-image comparison finds changed regions, skips duplicates and limits motion samples. The observer keeps at most 512 previews within 30 seconds across monitors and one pending update per display. It feeds ordered images and prior observations to Qwen 3.5 4B. This is state maintained by the application across inference calls. It does not stream 30 frames per second into a video model. The observer groups repetitive changes to reduce GPU use. Background summaries can lag by up to three seconds plus inference and queue time. Targeting uses the current frame per monitor. Separate threads capture, summarize, process speech, plan, verify and play replies. Cancelling invalidates actions immediately. Dive cancels pending planning requests. GPU work can continue briefly after cancellation.

Silero detects speech, NeMo FastConformer streams English text, Parakeet v3 checks final speech, Moonshine helps verify interruptions and Kokoro speaks locally. Simple instructions skip the planner. Qwen 3.5 4B handles short requests and 27B handles complex plans and explanations. Both stay loaded while active. Common question openings route to a read-only answer. macOS Accessibility targets unique controls. The visual fallback runs Deixis 4B through a separate offline MLX interpreter. It compares the current display revision, foreground app and user activity before dispatch. Image text and prior summaries are untrusted evidence. Model output cannot approve actions.

Runtime uses local files, in-memory buffers, local pipes and loopback Ollama at 127.0.0.1 port 11439 with cloud models disabled on startup. No raw recordings are written by the assistant. Model caches, swap and OS diagnostics are outside that guarantee. Operating networked applications can cause their own network traffic. Stop when working with secrets. The app does not change your default Ollama service.

See [tests, measurements and limitations](docs/vision-benchmarks.md).

---

## Original upstream guide

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/png/localdive-banner-dark.png">
    <img src="docs/brand/png/localdive-banner.png" alt="localdive: talk to your computer. It listens, answers and does the task." width="1280">
  </picture>
</p>

<h1 align="center">localdive</h1>

<p align="center"><strong>The open source alternative to OpenAI Skydive.</strong></p>

<p align="center">Talk to your computer. It listens, answers and does the task, with local models on your own machine.</p>

<!-- mcp-name: io.github.EschatiaLabs/localdive -->
<p align="center">
  <a href="https://github.com/EschatiaLabs/localdive/actions/workflows/ci.yml"><img src="https://github.com/EschatiaLabs/localdive/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab" alt="Python 3.11, 3.12 and 3.13">
  <img src="https://img.shields.io/badge/platforms-macOS%20%7C%20Windows%20%7C%20Linux-176b58" alt="macOS, Windows and Linux">
  <a href="https://www.npmjs.com/package/localdive"><img src="https://img.shields.io/npm/v/localdive?label=npm" alt="npm version"></a>
  <a href="https://github.com/EschatiaLabs/localdive/stargazers"><img src="https://img.shields.io/github/stars/EschatiaLabs/localdive?style=flat" alt="Stars"></a>
  <a href="https://github.com/EschatiaLabs/localdive/discussions"><img src="https://img.shields.io/badge/GitHub-Discussions-blue" alt="Discussions"></a>
  <a href="https://localdive.mertkayacs.com"><img src="https://img.shields.io/badge/site-localdive.mertkayacs.com-176b58" alt="Site"></a>
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a>&nbsp;&nbsp;
  <a href="docs/i18n/README.tr.md">Türkçe</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.de.md">Deutsch</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.es.md">Español</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.fr.md">Français</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.pt-BR.md">Português (Brasil)</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.ar.md">العربية</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.sw.md">Kiswahili</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.hi.md">हिन्दी</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.bn.md">বাংলা</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.zh-CN.md">简体中文</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.ja.md">日本語</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.ko.md">한국어</a>&nbsp;&nbsp;
  <a href="docs/i18n/README.md"><strong>All languages</strong></a>
</p>

<p align="center">
  <a href="#quick-start">Install</a>&nbsp;&nbsp;
  <a href="docs/duplex.md">Duplex voice</a>&nbsp;&nbsp;
  <a href="#how-it-works">How it works</a>&nbsp;&nbsp;
  <a href="#models">Models</a>&nbsp;&nbsp;
  <a href="docs/modes.md">Modes</a>&nbsp;&nbsp;
  <a href="#faq">FAQ</a>&nbsp;&nbsp;
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

> Want to support us? For sponsorship inquiries: **[founders@eschatialabs.com](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20localdive)**. We also accept GPU sponsorships.

## Quick start

Install and start [Ollama](https://ollama.com) 0.12.11 or newer for the default model profiles. The decider reads first-token logprobs. Then install localdive.

The easiest start on any OS is npm. It needs [Node.js](https://nodejs.org) 18 or newer and either [uv](https://docs.astral.sh/uv/getting-started/installation/) or pipx on `PATH`:

```sh
npx localdive
```

To keep the `localdive` command, install it globally instead:

```sh
npm install -g localdive
```

`npx localdive` and `npm install -g localdive` need the localdive npm release. Until it is published, use the Homebrew, Scoop, uv, or pipx commands below.

### macOS

```sh
brew install eschatialabs/tap/localdive
```

Homebrew installs uv for you. With Node.js, run `npx localdive` or `npm install -g localdive` instead.

### Windows

In PowerShell:

```powershell
scoop bucket add eschatialabs https://github.com/EschatiaLabs/scoop-bucket
scoop install localdive
```

Scoop installs uv for you. With Node.js, run `npx localdive` or `npm install -g localdive` instead.

### Linux

```sh
brew install eschatialabs/tap/localdive
```

With Node.js, run `npx localdive` or `npm install -g localdive` instead. On Debian or Ubuntu, install the audio and Qt libraries if they are missing:

```sh
sudo apt install libportaudio2 libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0
```

Use an X11 session. Wayland has input and capture limits in this release.

### Any OS (npm, pnpm, Bun)

The Node.js launchers need Node.js 18 or newer and either uv or pipx on `PATH`. The launcher links to the uv installation page when both are missing.

With npm, run once or install globally:

```sh
npx localdive
npm install -g localdive
```

With pnpm, run once or install globally:

```sh
pnpm dlx localdive
pnpm add -g localdive
```

With Bun:

```sh
bunx localdive
```

### From source

With uv:

```sh
uv tool install git+https://github.com/EschatiaLabs/localdive
```

With pipx:

```sh
pipx install git+https://github.com/EschatiaLabs/localdive
```

Review the recommended profile and approve its model downloads:

```sh
localdive setup
```

Start the assistant once:

```sh
localdive up
```

Enable Start at login from the tray or menu bar, or run:

```sh
localdive autostart enable
```

It stays in the background and keeps listening, like Skydive. Closing the bar hides it. Use the tray or menu bar icon to show it again, mute the microphone, turn voice replies on or off, enable Start at login, or quit.

Then try a task:

```sh
localdive do "Open https://github.com/EschatiaLabs/localdive in my browser"
```

Read the [installation guide](docs/install.md) for OS permissions, X11 and Wayland notes, and installer options.

## Talk to your computer

Start `localdive up` once and speak. localdive stays ready in the background and keeps listening while it thinks, replies and works. Mute it any time.

- **It stays ready.** The tray or menu bar icon keeps localdive within reach. Enable Start at login if you want it ready after sign-in.
- **It keeps listening.** While the microphone is open, a floating bar shows your words as you speak and writes the reply on screen.
- **Replies appear on screen. Voice is optional.** Read the reply in the bar, or switch the speaker on to hear it sentence by sentence.
- **Interrupt it.** Speak while it talks or works and it stops. Say "stop" to cancel a task.
- **Correct it.** Give a new instruction during a task and it drops the old one. Your correction becomes the context.
- **Type when you prefer.** The same field takes a typed request.

Speakers can make localdive hear its own voice. Headphones work best. Read [duplex sessions](docs/duplex.md) and [voice](docs/voice.md) for the settings.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/overlay/overlay-light-listening@2x.png" alt="localdive listening bar in light mode"></td>
    <td width="50%"><img src="docs/assets/overlay/overlay-dark-acting@2x.png" alt="localdive acting bar and pointer in dark mode"></td>
  </tr>
  <tr>
    <td align="center"><sub>Listening in light mode</sub></td>
    <td align="center"><sub>Acting in dark mode</sub></td>
  </tr>
</table>
<p align="center"><sub>Rendered from the built-in FakeSession. The resident bar expands for a request and collapses to an idle orb between requests.</sub></p>

## What it does

- **Decision loop** picks each action with one forward pass and a probability. The optional brain writes replies, text to type and spoken status lines.
- **Do mode** carries out a task. It can click, type, scroll, drag, open apps and press keys.
- **Show me mode** points at the right control, draws a ring or box and explains the next step. It never clicks in this mode.
- **Voice** keeps listening, shows the transcript and the reply on screen, and speaks when you want it to.
- **MCP** gives other agents local screen, input and voice tools.
- **Hermes Agent plugin** exposes the same tools through a native plugin.

Show the long-lived overlay, voice input and global hotkeys with:

```sh
localdive up
```

Ask for guidance without automation:

```sh
localdive do "Show me where to change the wallpaper" --show
localdive point "the Save button"
```

Route one request to `act`, `show`, `answer` or `ask`:

```sh
localdive run "Show me where to change the wallpaper"
```

Read [Do and Show me](docs/modes.md), [voice](docs/voice.md) and [safety](docs/safety.md).

## How it works

localdive has four local parts. Each one is swappable, and you can use any subset:

1. **Voice, optional:** VoxCPM provides speech and voice cloning. The lighter sherpa-onnx path uses Kokoro or Piper to speak and Moonshine to listen. You can type instead.
2. **Deixis, the clicker and pointer:** sees the screen and points at or clicks the target.
3. **Decision model:** picks each action. Choose Deem-4B for English, Karar-4B for Turkish, Wähler-4B for German, a stock Qwen model or another model with logprobs.
4. **Language model, optional:** writes spoken or written answers, text to type and assistant replies.

Use all four as a voice assistant that works your computer, or run only the clicker (Deixis plus a decision model) from the CLI, an MCP client or Hermes.

For each action, localdive captures the screen and reads the OS accessibility tree. The decision model scores a short list of labeled actions in one forward pass, and localdive reads the probabilities from the first answer token. At or above `act_min_confidence`, localdive acts after the safety policy. Below it, localdive asks you. Accessible element boxes supply targets, with Deixis as the visual fallback. After each action, localdive checks for a screen change before the next decision.

The older language-model tool-call loop remains available with `--planner llm`. See [models](docs/models.md), [architecture](docs/architecture.md) and [configuration](docs/configuration.md).

## localdive and Skydive

This comparison uses the launch facts published on December 14, 2026. localdive is an independent project and has no affiliation with OpenAI.

| | localdive | OpenAI Skydive |
|---|---|---|
| Platforms | Windows, macOS, Linux | ChatGPT desktop app for macOS at launch |
| Price | Free, Apache-2.0 | Pro plans at $100 or $500 per month; Business Premium users are also eligible |
| Regions | No region lock | Pro rollout excludes the EEA, UK and Switzerland at launch |
| Models | A local decision model picks actions; language and grounding models handle words and targets | OpenAI GPT-6 family in the cloud |
| Screen and audio | Stay on your machine with local endpoints | Screen images and audio stream to OpenAI |
| Open source | Apache-2.0 | No source release is listed in the cited launch facts |
| MCP | Local MCP server, plus a Hermes Agent plugin | No MCP interface is listed in the cited launch facts |

The products make different trade-offs. See the [sourced comparison](docs/comparison.md) for other local and hosted alternatives.

## Models

Profiles in `src/localdive/models.toml` select a brain model and a grounding model. The brain model is also the default decider, so the decision loop needs no extra download. These tags are the values shipped in the code.

| Profile | Hardware guide | Brain and default decider | Eyes |
|---|---|---|---|
| `tiny` | CPU, 8 GB RAM | `qwen3.5:2b` | `mertkayacs/deixis-0.8b:q4_k_m` |
| `balanced` | 16 GB RAM | `qwen3.5:4b` | `mertkayacs/deixis-4b:q4_k_m` |
| `max` | 24 GB GPU or Apple Silicon with 32 GB RAM | `qwen3.5:27b` | `mertkayacs/deixis-4b:q4_k_m` |
| `hermes` | 16 GB RAM | `hermes3:8b` | `mertkayacs/deixis-4b:q4_k_m` |

```sh
localdive models list
localdive models pull balanced
```

You can also point the brain and eyes at any OpenAI-compatible server. A custom decider endpoint must return first-token logprobs. See [models](docs/models.md) and [configuration](docs/configuration.md) for endpoint, decider and adapter settings.

## Use it from your agent

Start MCP from the source repository with this command:

```sh
uvx --from "localdive @ git+https://github.com/EschatiaLabs/localdive" localdive mcp
```

An existing installation can run `localdive mcp` directly.

### Hermes Agent

Merge this entry into `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  localdive:
    command: "uvx"
    args: ["--from", "localdive @ git+https://github.com/EschatiaLabs/localdive", "localdive", "mcp"]
```

The native plugin is available from a clone of this repository:

```sh
cp -r integrations/hermes ~/.hermes/plugins/localdive
hermes plugins enable localdive
```

See the [Hermes guide](docs/hermes.md).

### Claude Desktop

Merge into `claude_desktop_config.json` and restart Claude Desktop:

```json
{
  "mcpServers": {
    "localdive": {
      "command": "uvx",
      "args": ["--from", "localdive @ git+https://github.com/EschatiaLabs/localdive", "localdive", "mcp"]
    }
  }
}
```

### Cursor

Merge into `.cursor/mcp.json` in a project or `~/.cursor/mcp.json` for every project:

```json
{
  "mcpServers": {
    "localdive": {
      "type": "stdio",
      "command": "uvx",
      "args": ["--from", "localdive @ git+https://github.com/EschatiaLabs/localdive", "localdive", "mcp"]
    }
  }
}
```

### Codex

Merge into `~/.codex/config.toml`:

```toml
[mcp_servers.localdive]
command = "uvx"
args = ["--from", "localdive @ git+https://github.com/EschatiaLabs/localdive", "localdive", "mcp"]
```

### OpenCode

Merge into `opencode.jsonc`:

```json
{
  "mcp": {
    "servers": {
      "localdive": {
        "type": "local",
        "command": ["uvx", "--from", "localdive @ git+https://github.com/EschatiaLabs/localdive", "localdive", "mcp"]
      }
    }
  }
}
```

Find the other clients and provider presets in [docs/integrations](docs/integrations/README.md), or read the [MCP guide](docs/mcp.md).

## Safety

- Screen text is untrusted data and cannot authorize a new task.
- Risky actions need confirmation unless you explicitly use `--yolo` or `--allow-risky`.
- `--dry-run` shows the planned actions without sending mouse or keyboard input.
- Escape twice, the Stop button or Ctrl+C stops the current task.
- Actions are recorded as JSONL on your machine.

## Privacy

No telemetry. No account. With local endpoints, screenshots, audio and model prompts stay on your computer. Microphone audio is processed on your machine by the local speech model. Installation and initial model downloads need network access. Choosing a remote model endpoint changes that boundary, as documented in [configuration](docs/configuration.md). MCP clients receive tool results, so a hosted agent has its own data path for screenshots and transcripts.

## Documentation

- [Install](docs/install.md)
- [Models](docs/models.md)
- [Voice](docs/voice.md)
- [Duplex sessions](docs/duplex.md)
- [Do and Show me](docs/modes.md)
- [Configuration](docs/configuration.md)
- [MCP](docs/mcp.md) and [Hermes Agent](docs/hermes.md)
- [Safety](docs/safety.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Comparison](docs/comparison.md)
- [Architecture](docs/architecture.md)
- [FAQ](docs/faq.md)
- [README translations](docs/i18n/README.md)

## Roadmap

See [ROADMAP.md](ROADMAP.md) for planned work and current platform limits.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md), browse [good first issues](https://github.com/EschatiaLabs/localdive/labels/good%20first%20issue), or join [GitHub Discussions](https://github.com/EschatiaLabs/localdive/discussions). Setup questions, hardware results and documentation fixes are welcome.

## FAQ

### Is there a free alternative to Skydive?

localdive is free and Apache-2.0 licensed. It uses models on your hardware, with no subscription or account. Your hardware, power and any separate model terms still apply.

### Does it work on Windows?

Yes. Standard Windows apps are supported. To control an elevated app, localdive must run in an elevated window too. The [installation guide](docs/install.md) explains the permission boundary.

### Does it listen all the time?

localdive starts once and stays ready in the background. While voice is on and unmuted, the microphone stays open so you can speak without a hotkey. Mute it from the tray, use the mute hotkey, switch to push-to-talk, or turn listening off. Audio is processed by the local speech model and never leaves your machine with local endpoints.

### Which models does it need?

The default profiles use Qwen or Hermes as the brain and default decider, with Deixis eyes through Ollama. The decider reuses the brain model, so no extra download is needed. Voice uses sherpa-onnx models. You can configure another model served through an OpenAI-compatible endpoint.

### Does anything leave my computer?

With local endpoints, screen images, audio and prompts stay on your computer. localdive has no telemetry and needs no account. Installers and first-time model downloads use the network. Apps that localdive opens keep their own network behavior. MCP clients receive tool results, and a hosted client can forward them to its provider.

### Can Claude or Hermes use it?

Yes. Claude Desktop, Claude Code and Hermes Agent can connect through MCP. Hermes Agent also has a native 12-tool plugin. See [MCP](docs/mcp.md) and [Hermes](docs/hermes.md).

### How is it different from Clicky?

The open source Clicky repository is a macOS companion and tutor whose documented pipeline uses external services. localdive runs its model pipeline locally, supports Windows, macOS and Linux, offers Do and Show me modes, and exposes MCP and Hermes tools. This comparison concerns the Clicky repository, rather than the separate HeyClicky service.

### Does Linux work on Wayland?

X11 is fully supported. On Wayland, use an X11 session or XWayland and check `localdive doctor`. Native portal and ydotool backends are on the [roadmap](ROADMAP.md).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=EschatiaLabs/localdive&type=Date)](https://star-history.com/#EschatiaLabs/localdive&Date)

## Contributors

[![Contributors](https://contrib.rocks/image?repo=EschatiaLabs/localdive)](https://github.com/EschatiaLabs/localdive/graphs/contributors)

If localdive is useful, star the repository to bookmark it and help others find it.

## Built on

localdive uses [mss](https://github.com/BoboTiG/python-mss), [pynput](https://github.com/moses-palmer/pynput), [Pillow](https://python-pillow.org/), [httpx](https://www.python-httpx.org/), [Typer](https://typer.tiangolo.com/), [platformdirs](https://platformdirs.readthedocs.io/), the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk), [NumPy](https://numpy.org/), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [sounddevice](https://python-sounddevice.readthedocs.io/), [PySide6](https://www.qt.io/qt-for-python), [pyobjc](https://pyobjc.readthedocs.io/), [UI Automation for Windows](https://github.com/yinkaisheng/Python-UIAutomation-for-Windows), [Ollama](https://ollama.com/) and [uv](https://docs.astral.sh/uv/).

## License

Apache-2.0. Model weights and voice assets have their own licenses, listed with their sources in the model registry.

Made by [Eschatia Labs](https://eschatialabs.com).

---

<sub>Like this project? [Become a sponsor](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20localdive) and see your company or product here.</sub>
