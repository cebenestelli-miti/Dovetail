# Script format for the footage tool

`ft script my-script.txt` turns a script in this format into a rough cut: footage for each
line, in order, with placeholders and a pickup list for anything not found. Any AI can write
or convert a script into it: paste the instruction below into the chat.

---------------------------------------------------------------------------------------------
INSTRUCTION FOR THE AI (copy everything between the lines)
---------------------------------------------------------------------------------------------

You are formatting a video script for an automatic editing tool. The tool reads it line by
line, so follow this format exactly.

ONE THING PER LINE. Each line is one of:

  CHAPTER: <title>                 starts a chapter
  <shot>                           what we SEE on screen, as one plain sentence
  + <shot>                         another shot in the same step as the line above; the
                                   step's voiceover plays across all its shots
  VO: <words>                      voiceover, spoken over the shot line(s) above it
  FILLER: <words>                  voiceover with no particular shot; the tool lays it over
                                   a montage of that chapter's work
  NOTE: <anything>                 a note for the editor; the tool ignores it
  USE: <clip file> @ m:ss-m:ss     the exact footage for the shot line above (only when you
                                   have the tool's footage list); several USE lines under one
                                   shot play one after another

A shot line can start with any of these, in this order, all optional:

  [mm:ss]        where the line should land in the finished video
  (suggested)    a shot that would be nice but may not have been filmed
  TAGS           one or more of the words below, then an optional length, then a colon

  SOUND          keep this shot's own sound at full volume (tools, road, reactions)
  TALK           someone speaking on camera; the tool finds it by what they say
  MONTAGE        several quick cuts of this activity, at normal speed
  FAST           with MONTAGE: speed every cut up
  TOOLCUTS       quick cuts that each start as a tool bites (drill, saw, grinder, sander),
                 with the tool's own sound; name the tool in the text if it matters
  TIMELAPSE      a time-lapse of this activity (a recorded one, or the footage sped up)
  GRAPHIC        not filmed: a drawing, CAD render, title or animation (placeholder).
                 A screen recording is NOT a graphic: it is ordinary footage (no tag)
  PHOTO          not filmed: a still photo (placeholder)
  OTHER          not filmed in this project: footage from somewhere else (placeholder)
  30s            a length in seconds, e.g. MONTAGE 30s:

  Fictional format examples only (not your script or available footage). Do not
  copy these shots into your answer:
    [02:18] Setting up the camera.
    VO: Everything was ready for the next step.
    SOUND: The door opening.
    TALK: Explaining what happens next.
    MONTAGE SOUND 30s: Preparing the materials, with close-ups.
    TOOLCUTS 10s: Drilling holes in a panel.
    (suggested) Wide shot of the location.
    GRAPHIC: Diagram of the layout.

A line with no tag is an ordinary shot. Shots with voiceover have their own sound turned
down under it; use SOUND to keep it up.

IF YOU ARE WRITING A NEW SCRIPT: write each shot as what the camera shows (who, doing what,
with what), not what it means. Give each voiceover line its own shot line above it. When a
step shows more than one thing, give each its own line: the first as a normal shot line,
the rest starting with + (for example "Setting up the equipment." then "+ Checking the
settings.").

IF YOU ARE CONVERTING A SCRIPT OR SHOT LIST SOMEONE ALREADY WROTE:
- Do not change, add, remove, reorder, shorten or improve ANY of their words. Copy every
  word exactly, including spelling and punctuation.
- Only: put each item on its own line, add VO: in front of spoken lines, add CHAPTER: in
  front of headings, and add tags, [mm:ss] times, (suggested) and lengths that the original
  ALREADY says. For example "with natural sound" can become SOUND, "about 30 seconds" can
  become 30s, and a shot that starts at "about 02:20 to 02:42" can become [02:20] ... 22s.
  Leave the original words in the line as well.
- Do not invent shots, voiceover, times, lengths or tags the original does not state.
- Do not split their lines into + shots; keep each of their lines as one line. (The person
  can split a step into several shots in the tool.)
- Voiceover the original says to place over a general stretch of work, with no shot of its
  own, becomes FILLER: lines (each sentence unchanged).
- Directions to write something later ("narration to be written...") become NOTE: lines.
- Directions that are not something to show, such as a pause, a beat, a music or sound cue,
  or "narration stops", become NOTE: lines (words unchanged), not shot lines.
- If something is unclear, keep it as it is and add a NOTE: line saying what is unclear.

Reply with the formatted script only.

---------------------------------------------------------------------------------------------

## Script as background

Put the project's script in `projects\<name>\script.txt` (or set `script = "<file>"` under
`[project]` in config.toml). When Gemini describes clips it gets the script as background,
used only to NAME what it sees ("the 50 mm flute pipe", "the switchboard"), never to assume
something happened because the script says so. Any format works for this, even a rough
plan written before filming.

## How the tool reads it

| Line | What happens |
|---|---|
| Shot (no tag) | The best matching footage, as long as its voiceover (or about 4 s) |
| SOUND | As a shot, with its own sound kept at full volume |
| TALK | Found by what was said (Whisper), starting where the talking starts; sound kept |
| MONTAGE | Quick cuts at normal speed; with FAST, every cut sped up |
| TOOLCUTS | One short cut per tool bite, with its sound (the drill-hits engine), from the footage that matched; a normal montage if no tool sounds |
| TIMELAPSE | The recorded time-lapse running during that work, if there is one; otherwise the matching footage sped up 8x |
| GRAPHIC / PHOTO / OTHER | A labelled placeholder card for you to replace in the editor |
| (suggested) | Used only if a good match is found; otherwise a placeholder + pickup list |
| [mm:ss] | Lines between two times are stretched or squeezed to fit, within reason |
| 30s | That line's length |
| FILLER | Its voiceover over a montage of that chapter's work (checked by Gemini) |
| NOTE | Ignored |

Output, in `projects\<name>\exports`: `<script>-cut.mp4`, `.otio` (V1 picture, A1 sound to
keep, A2 sound under voiceover), `-cut.txt` (the cut list: what was used for each line and
how well it matched), `-pickups.txt` (shots still to film, and graphics/photos to make).
