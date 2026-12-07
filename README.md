# Dovetail

**Turn hours of build footage into a rough cut.**

<!-- GIF here: Match footage filling in the cards -->

<img src="footage_tool/assets/dovetail.png" alt="Dovetail icon" width="96">

## What it does

- Indexes and transcribes footage, making video and audio searchable.
- Optionally renames whole footage libraries automatically, with custom filename formats.
- Creates a rough cut from your own script or one generated from your footage.
- Includes presets for montages, tool-hit cuts and timelapses using visual and audio cues.
- Identifies missing shots and creates a pickup list, with placeholders for footage, photos and graphics.
- Lets you swap, trim and delete clips in a timeline editor with undo and redo.
- Exports an MP4 and editable OTIO timeline for Kdenlive, DaVinci Resolve, FilmCraft and other compatible editors.

## Who it's for

Makers, renovators, tradies, van builders and anyone filming a long project who wants
to spend less time looking through footage. You can also use Dovetail just to index,
search and rename your clips without making a video.

**Status:** Early days. Windows only for now, built around my own build videos.
Ideas, bug reports and pull requests are welcome.

## Requirements

- Windows 10 or 11.
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/). You can get a key for free; Gemini usage may incur charges.
- Optional: an NVIDIA graphics card for Full mode. Lite does not need one.

## Install

1. **Download:** go to [Releases](https://github.com/cebenestelli-miti/Dovetail/releases/latest),
   download **Source code (zip)**, and extract it somewhere permanent, like
   `Documents\Dovetail`. Not your Downloads folder, and not inside your footage folder.
2. Double-click **Install.bat**. It installs Python and FFmpeg if you don't have them,
   sets up Dovetail (Lite) and puts a shortcut on your desktop. Safe to run again.
3. Open Dovetail, paste your Gemini key in **Settings**, and click **Apply**.
   The key is stored on this computer only.
4. Optional, NVIDIA cards only: **Settings > Local AI models > Download** adds the
   on-computer models (about 8 GB). Reopen the app, select Full mode and click **Apply**.

**Updating:** download the new release and extract it over the old folder. Your projects and
settings are kept (they aren't in the zip).

## Quick start

Double-click **Dovetail.bat** or the desktop shortcut. It opens in your browser.

1. **Projects** — create a new project and choose your footage folder. Projects save themselves as you work.
2. **Library** — press **Process** to index and describe your clips.
3. **Script** — paste your own script, or use **AI help > Curate original** to prepare a prompt for an AI to write one from your footage.
4. **Match footage** — fill in the cards. Use *Wrong*, *Choose clip*, other matches or + to add a shot. Change a shot's type and press **Update timeline** to rebuild just that shot.
5. **Editor** — swap clips, adjust in and out points, delete individual cuts and undo or redo your changes.
6. **Make the cut** — export the MP4 and OTIO timeline. Open the timeline in your usual editor for the finishing touches.

**Settings** (bottom left) controls renaming, cut lengths, Gemini spending and pre-checks.
Close the black window to stop Dovetail.

## Cost

In a Lite test of 35 clips covering about 1.9 hours of footage, descriptions cost
about **US$0.25 per footage hour**, calculated from the app's own usage log, not a
Google invoice. Costs vary by clip, model and settings.

By default, Dovetail sends a low-resolution copy, with one frame every two seconds.
It skips junk clips, trims idle stretches and reuses saved descriptions rather than
sending the same clip again. A retry or a deliberate re-description may cost extra.

Editing and exporting are free and local. Full mode uses a local text matcher; Lite
uses Gemini text embeddings, and either mode can ask Gemini to check matches.
Those calls cost a little extra and are recorded in the project ledger. Embeddings
are cached so repeated matches can reuse them.

## Privacy

- **Sent to Google:** low-resolution copies of clips for descriptions (including sound),
  occasional stills for orientation checks, and the text needed for Gemini matching.
  A project's script can be supplied as context.
- **Stays on your computer:** original footage, project files, working proxies, saved
  descriptions, transcripts, edits and exports. Local-only projects require Full mode
  and do not send their footage or text to Gemini.
- Your Gemini key is stored in your Windows user profile under
  `LocalAppData/FootageTool`, outside the project folder. Settings only shows whether a
  key is set. Existing `GEMINI_API_KEY` or `GOOGLE_API_KEY` environment variables also work.
- Automatic renaming of original files is off unless you turn it on. Every rename
  is logged and the original name is kept in the project.

Don't share your API key or upload client footage.

## Lite and Full modes

Open **Settings > AI on this computer**.

- **Lite (Gemini only):** no Torch, Whisper, sentence-transformers, AST, CLIP or NVIDIA GPU needed. Gemini supplies transcripts and text embeddings; FFmpeg handles indexing and exporting.
- **Full:** uses local AI models for speech, sound and matching. Gemini still describes clips and can check matches, unless you enable local-only mode.

### What's in the Full download?

- **Whisper** (`large-v3-turbo`, via faster-whisper) — speech-to-text with timestamps.
- **Sentence Transformers** (`all-mpnet-base-v2`) — matches script text to footage descriptions.
- **Audio Spectrogram Transformer (AST)** (`MIT/ast-finetuned-audioset-10-10-0.4593`) — recognises and compares tool sounds.
- **OpenCLIP** (`ViT-L-14-quickgelu`, DFN2B weights) — visual similarity and pre-checks.

The download also includes PyTorch. These are the default models; the Whisper model can be changed in Settings. For local-only clip descriptions, Dovetail supports Qwen2.5-VL through Ollama, which is a separate setup and not part of this download.

Both modes can rename newly processed clips. Existing indexes and transcripts are
kept when switching modes; Lite uses separate pre-check, tool-sound and embedding caches.
Its text vectors are cached by model and text in each project's `embeddings.npz`.
Embedding usage is calculated from token counts and the model's configured rate.
The ledger records description, orientation, matching and embedding usage.

Install.bat sets up Lite. To install manually:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Mode lite
```

Use `-Mode full` for Full or `-Mode auto` to detect NVIDIA. Lite creates
`.venv-lite` using `requirements-lite.txt`; Full uses `.venv`,
`requirements-full.txt` and CUDA Torch.

If both environments are installed, the launcher prefers Full's environment, but
Lite mode does not load its local models. To launch directly in the Lite environment:

```powershell
.\.venv-lite\Scripts\python.exe -m footage_tool ui
```

Without an explicit mode, Dovetail uses Full if CUDA Torch is available and Lite
otherwise. The selected mode is saved in Settings.

## Command line (optional)

| Command | What it does |
| --- | --- |
| `.\ft ui` | Same as Dovetail.bat |
| `.\ft run` | Index new footage, then describe it with Gemini (shows the cost and asks first) |
| `.\ft vision gemini --redo --now --clips "name*"` | Describe chosen clips again |
| `.\ft script my-script.txt` | A script in, a rough cut out (see [SCRIPT_FORMAT.md](SCRIPT_FORMAT.md)) |
| `.\ft script --instructions` | Copy the instruction for an AI that writes or converts your script |
| `.\ft montage "what" --clips "name*"` | A one-off montage (`--style trim\|speed\|mixed\|toolcuts`) |
| `.\ft shots --copy` | Copy what every clip shows as text for an AI |
| `.\ft hits "name*" --list` | Find tool sounds in a clip |
| `.\ft rotate "name*" --by 90` | Turn a clip by hand |
| `.\ft precheck` | See which clips will be sent whole, trimmed, described from transcripts or skipped |
| `.\ft status` | Progress and Gemini spend |
| `.\ft check` | Check the setup |

Press Ctrl+C to stop a command. Most processing can resume where it left off.

## Files

- `config.toml` — personal settings, including the open project. Created from
  `config.example.toml` on first run and ignored by Git.
- `footage/` — clips for the first project. New projects can have their own folders.
- `projects/<name>/` — per-project proxies, frames, audio, transcripts and descriptions,
  script, choices, saved cut list, timeline edits, usage ledger and `exports/`.

## File name format

Enable **Rename clips to what Gemini sees** in **Settings > Library**. Pick the
filename parts in the order you want, check the preview and click **Apply**.

The default order is what happens, filmed date, time and original name. You can
also include the camera when known. Already renamed clips are left alone. To
rename a clip manually, use **Library > Info > Edit**.

## Help wanted

- Mac and Linux support.
- Other AI providers for describing clips.
- Better footage matching.
- A footage log export.
- Testing Install.bat on fresh Windows PCs.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to report bugs or send a pull request.

Run the regression tests with the Lite dependencies:

```powershell
.\.venv-lite\Scripts\python.exe -m unittest discover -s tests -v
```

## Licence

[GPL-3.0](LICENSE). Free to use, change and share under the licence; if you
distribute a changed version, share its source code too.

## Credits

FFmpeg, Google Gemini, OpenTimelineIO and FastAPI.
Full mode also uses faster-whisper, sentence-transformers, AST and OpenCLIP.

## Made for

<!-- YouTube link -->
