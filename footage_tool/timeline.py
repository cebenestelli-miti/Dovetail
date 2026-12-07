"""Non-destructive, persistent edits to individual cuts on the Editor timeline."""
from __future__ import annotations

from copy import deepcopy
from .project import read_json, write_json

def identity(n, key):
    return f"{n}:{key}"

def state(pr):
    return read_json(pr.dir / "timeline_edits.json") or {"edits": {}, "undo": [], "redo": []}

def cuts_for(edits, it, key):
    return edits.get(identity(it["n"], key))

def clear_line(pr, key):
    """An explicit new choice/rematch for this line supersedes its cut edit."""
    st = state(pr)
    for k in list(st["edits"]):
        if k.split(":", 1)[1] == key:
            del st["edits"][k]
    for name in ("undo", "redo"):
        st[name] = [e for e in st[name] if e["key"] != key]
    write_json(pr.dir / "timeline_edits.json", st)

def _refresh_row(row, cuts):
    row["cuts"] = deepcopy(cuts)
    row["pieces"] = len(cuts)
    row["spans"] = [[c["clip"], c["start"], c["start"] + c["dur"]] for c in cuts]
    row["on_screen"] = round(sum(c["dur"] / c["speed"] for c in cuts), 3)
    row["status"] = "chosen" if cuts else "removed"
    row["verdict"] = "chosen by you" if cuts else "Removed in Editor"
    row["how"] = "edited in timeline"
    row["used"] = (cuts[0]["file"] + (f" @ {cuts[0]['start']:.0f}s" if len(cuts) == 1
                        else f" +{len(cuts)-1} more")) if cuts else "Removed in Editor"
    row["thumb"] = {"clip": cuts[0]["clip"], "t": cuts[0]["start"]} if cuts else None

def refresh_result(result):
    rows = result["rows"]
    start = (rows[0].get("starts_at", 0) or 0) if rows else 0
    t = start
    for r in rows:
        r["starts_at"] = round(t, 3)
        t += r.get("on_screen", 0) or 0
    result["total"] = round(t - start, 3)
    result["count"] = {k: sum(r["status"] == k for r in rows)
                       for k in ("yes","chosen","maybe","film","graphic","removed")}

def pickups_text(rows):
    missing = [r for r in rows if r["status"] == "film"]
    return "\n".join([f"Pickup list: {len(missing)} shots not found in the footage", "",
                      *(f"- [{r.get('chapter','')}] {r.get('shot','')}" for r in missing)])

def history(pr):
    st=state(pr)
    return {"can_undo": bool(st["undo"]), "can_redo": bool(st["redo"])}

def apply(pr, action, n=None, key=None, index=None, expected=None):
    lm = read_json(pr.dir / "last_match.json") or {}
    result = lm.get("result") or {}
    rows = result.get("rows") or []
    st = state(pr)
    def find(n, key):
        return next((r for r in rows if r["n"] == n and r.get("key") == key), None)
    if action == "delete":
        row = find(n, key)
        if not row or not isinstance(index, int) or not 0 <= index < len(row.get("cuts") or []):
            raise ValueError("Select a video cut first.")
        if expected != row["cuts"][index]:
            raise ValueError("The timeline changed. Refresh and try again.")
        before = deepcopy(row)
        cuts = deepcopy(row["cuts"])
        cuts.pop(index)
        _refresh_row(row, cuts)
        event = {"n": n, "key": key, "before": before, "after": deepcopy(row)}
        st["undo"].append(event)
        st["redo"] = []
    elif action in ("undo", "redo"):
        if not st[action]:
            raise ValueError("Nothing to undo." if action == "undo" else "Nothing to redo.")
        event = st[action][-1]
        row = find(event["n"], event["key"])
        if not row:
            raise ValueError("The script changed. This edit cannot be restored.")
        source, target = ("after", "before") if action == "undo" else ("before", "after")
        if row.get("cuts") != event[source]["cuts"]:
            raise ValueError("The timeline changed. This edit cannot be restored.")
        # Restore the original status/thumbnail/notes as well as the video cuts.
        row.update(deepcopy(event[target]))
        st[action].pop()
        st["redo" if action == "undo" else "undo"].append(event)
    else:
        raise ValueError("Unknown timeline edit.")
    st["edits"][identity(row["n"], row["key"])] = deepcopy(row["cuts"])
    refresh_result(result)
    result["pickups"] = pickups_text(rows)
    write_json(pr.dir / "timeline_edits.json", st)
    write_json(pr.dir / "last_match.json", lm)
    return {"result": result, "can_undo": bool(st["undo"]), "can_redo": bool(st["redo"])}
