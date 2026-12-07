# Contributing

Thanks for helping. Dovetail is a side project, so keep changes small and focused.

## Ideas and bugs
Open an issue. For a bug, say what you did, what happened, and paste the black window's
output. **Delete your Gemini key from anything you paste.** Don't attach client footage.

## Code
1. Fork the repo and make a branch.
2. Run `Install.bat` (Lite is enough for most changes; Full only if you touch the local models).
3. Make the change, then check it end to end: Process a few clips, Match, Make the cut.
4. Open a pull request saying what it fixes and how you tested it.

Ground rules:
- Never rely on clip file names. Everything works from what's in the footage.
- Keep it working in Lite mode (Gemini + FFmpeg only, no NVIDIA card).
- No keys, footage or personal projects in commits (`.gitignore` covers the usual folders).
- Plain words in the app. It's for people filming builds, not programmers.

By contributing you agree your work is shared under the same licence (GPL-3.0, see LICENSE).
