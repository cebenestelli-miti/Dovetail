// Shared by Library and Script: the Settings panel behind the gear in the sidebar.
(() => {
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  const dlg = document.createElement("dialog");
  dlg.id = "settings";
  dlg.innerHTML = `<header><strong>Settings</strong><span class="saved" id="setSaved" aria-live="polite"></span>
    <button id="setClose" aria-label="Cancel settings">×</button></header><div class="body" id="setBody">Loading…</div><footer class="setFooter"><button id="setCancel">Cancel</button><button id="setApply" disabled>Apply</button></footer>`;
  document.body.appendChild(dlg);
  let baseline = {}, draft = {}, applying = false, previewSeq = 0;
  const $s = id => document.getElementById(id);
  function syncApply() {
    $s("setApply").disabled = applying || Object.keys(draft).length === 0;
    $s("setCancel").disabled = $s("setClose").disabled = applying;
    $s("setBody").inert = applying;
  }
  function stage(id,value) {
    if (id === "gemini.api_key" ? !value : JSON.stringify(value) === JSON.stringify(baseline[id])) delete draft[id];
    else draft[id] = value;
    syncApply();
    $s("setSaved").style.color = "";
    $s("setSaved").textContent = Object.keys(draft).length ? "Unsaved changes" : "";
  }
  function cancel() { if (!applying) dlg.close(); }
  $s("setClose").onclick = $s("setCancel").onclick = cancel;
  dlg.addEventListener("cancel", e => { if (applying) e.preventDefault(); });
  dlg.addEventListener("close", () => {
    draft = {}; baseline = {}; previewSeq++;
    $s("setBody").textContent = "Loading…"; // discard password input as well
    syncApply();
  });
  $s("setApply").onclick = async () => {
    if (applying || !Object.keys(draft).length) return;
    applying = true; syncApply();
    try {
      const r = await fetch("/api/settings", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(draft)});
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Couldn't apply settings.");
      for (const [id,v] of Object.entries(draft)) {
        if (id === "gemini.api_key") {
          const el = dlg.querySelector('[data-id="gemini.api_key"]'); el.value = ""; el.placeholder = "key set";
        } else baseline[id] = v;
      }
      draft = {}; previewSeq++;
      namePreview = d.name_preview || namePreview;
      renderNames();
      $s("setSaved").style.color = ""; $s("setSaved").textContent = "Applied";
    } catch (e) { $s("setSaved").style.color = "#B91C1C"; $s("setSaved").textContent = e.message || "Couldn't apply settings."; }
    finally { applying = false; syncApply(); }
  };
  async function open() {
    dlg.showModal();
    const [g, st] = await Promise.all([fetch("/api/settings").then(r => r.json()), fetch("/api/status").then(r => r.json())]);
    if (!dlg.open) return;
    baseline = {"_footage_folder":st.folder}; draft = {};
    $s("setSaved").textContent = ""; syncApply();
    namePreview = g.name_preview || "";
    let html = `<h3>Footage folder · ${esc(st.title || st.project)}</h3><div class="set"><div class="lab" style="flex:1">
      <input type="text" id="footPath" value="${esc(st.folder)}" aria-label="Footage folder" style="font:inherit; font-size:13px; padding:7px 9px; border:1px solid var(--line2); border-radius:8px; width:100%">
      <span class="help">This project's clips (subfolders count too). Choose another folder or paste a path, then press Process in Library.</span></div>
      <div style="display:flex; flex-direction:column; gap:6px"><button id="pickFootage">Choose…</button><button id="openFootage">Open</button></div></div>`;
    for (const grp of g.groups) {
      html += `<h3>${esc(grp.group)}</h3>`;
      for (const f of grp.fields) {
        const id = esc(f.id);
        baseline[f.id] = f.kind === "bool" || f.kind === "list" ? f.value : f.kind === "secret" ? "" : String(f.value);
        if (f.kind === "list") {
          nameParts = [...f.value]; nameChoices = f.choices;
          html += `<div class="set" id="nameBuilder" style="display:block"><div class="lab"><span>${esc(f.label)}</span><span class="help">${esc(f.help)}</span></div><div id="nameChosen" class="namePills" aria-label="Chosen name parts"></div><div id="nameAvailable" class="namePills" aria-label="Available name parts"></div><div class="help" style="margin-top:8px;overflow-wrap:anywhere">Preview: <strong id="namePreview"></strong></div><div id="nameMessage" class="help" role="status" style="color:#B91C1C;margin-top:4px"></div></div>`;
          continue;
        }
        const ctl = f.kind === "secret"
          ? `<input type="password" autocomplete="new-password" data-id="${id}" placeholder="${esc(f.value)}" aria-label="${esc(f.label)}">`
          : f.kind === "bool"
          ? `<label class="switch"><input type="checkbox" role="switch" data-id="${id}" ${f.value ? "checked" : ""} aria-label="${esc(f.label)}"><span></span></label>`
          : f.kind === "number"
          ? `<input type="number" step="any" min="0" data-id="${id}" value="${esc(f.value)}" aria-label="${esc(f.label)}">`
          : `<select data-id="${id}" aria-label="${esc(f.label)}">${f.choices.map(c => `<option value="${esc(c.value)}" ${String(c.value) === String(f.value) ? "selected" : ""}>${esc(c.label)}</option>`).join("")}</select>`;
        html += `<div class="set"><div class="lab"><span>${esc(f.label)}</span><span class="help">${esc(f.help)}</span></div>${ctl}</div>`;
      }
      if (grp.group === "AI on this computer") html += `<div class="set" id="modelsBox"><div class="lab"><span>Local AI models</span><span class="help">Checking…</span></div></div>`;
    }
    document.getElementById("setBody").innerHTML = html;
    renderNames();
    models();
    document.getElementById("openFootage").onclick = () => fetch("/api/open-footage", {method: "POST"});
    const fp = document.getElementById("footPath"), out = () => document.getElementById("setSaved");
    function setFolder(path) { fp.value = path; stage("_footage_folder",path); }
    fp.addEventListener("input", () => stage("_footage_folder",fp.value));
    document.getElementById("pickFootage").onclick = async () => {
      out().textContent = "Choose a folder in the window that opened…";
      const d = await (await fetch("/api/pick-folder", {method: "POST"})).json().catch(() => ({}));
      if (d.path) setFolder(d.path); else out().textContent = d.detail || "";
    };
  }
  let nameParts = [], nameChoices = [], namePreview = "", nameBusy = false;
  const style = document.createElement("style");
  style.textContent = `#settings .namePills{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
    #settings .namePills button{display:inline-flex;align-items:center;gap:7px;border-radius:999px;padding:5px 10px;font:inherit;font-size:12px;background:#e5e7eb;color:#374151;border:1px solid #d1d5db;cursor:pointer}
    #settings .namePills button span{display:inline-grid;place-items:center;width:17px;height:17px;border-radius:50%;background:#cbd0d7;font-weight:bold}
    #settings #nameAvailable button{background:transparent;border-style:dashed;color:inherit}
    #settings .namePills button:disabled{opacity:.5;cursor:wait}
    #settings .setFooter{position:sticky;bottom:0;display:flex;justify-content:flex-end;gap:8px;padding:12px 18px;border-top:1px solid var(--line);background:var(--card);z-index:2}
    #settings #setApply{background:var(--blue);border-color:var(--blue);color:white;font-weight:600}
    #settings #setApply:disabled{opacity:.45;cursor:default}`;
  document.head.appendChild(style);
  function renderNames() {
    const box = document.getElementById("nameBuilder");
    if (!box) return;
    box.hidden = !dlg.querySelector('[data-id="library.rename_clips"]').checked;
    // Existing settings CSS uses display; explicitly hide the row.
    box.style.display = box.hidden ? "none" : "block";
    const chosen = document.getElementById("nameChosen"), available = document.getElementById("nameAvailable");
    const label = key => nameChoices.find(c => c.value === key)?.label || key;
    chosen.innerHTML = nameParts.map(k => `<button type="button" data-remove="${esc(k)}" aria-label="Remove ${esc(label(k))}" ${nameBusy ? "disabled" : ""}>${esc(label(k))}<span aria-hidden="true">×</span></button>`).join("");
    available.innerHTML = nameChoices.filter(c => !nameParts.includes(c.value)).map(c => `<button type="button" data-add="${esc(c.value)}" ${nameBusy ? "disabled" : ""}>+ ${esc(c.label)}</button>`).join("");
    document.getElementById("namePreview").textContent = namePreview;
    chosen.querySelectorAll("button").forEach(b => b.onclick = () => {
      if (nameParts.length === 1) {
        document.getElementById("nameMessage").textContent = "Keep at least one name part.";
        return;
      }
      saveNames(nameParts.filter(k => k !== b.dataset.remove));
    });
    available.querySelectorAll("button").forEach(b => b.onclick = () => saveNames([...nameParts, b.dataset.add]));
  }
  async function saveNames(parts) {
    if (applying) return;
    nameParts = parts; stage("library.name_parts",parts);
    const msg = $s("nameMessage"); msg.textContent = "";
    renderNames();
    const seq = ++previewSeq;
    try {
      const r = await fetch("/api/settings/preview-name", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({parts})});
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "Couldn't preview");
      if (seq === previewSeq && dlg.open) { namePreview = d.name_preview || ""; $s("namePreview").textContent = namePreview; }
    } catch(e) { if (seq === previewSeq && dlg.open) msg.textContent = e.message || "Couldn't preview"; }
  }
  let modelsTimer = null;
  async function models() {
    const box = document.getElementById("modelsBox"); if (!box || !dlg.open) return;
    const d = await fetch("/api/models").then(r => r.json()).catch(() => null); if (!d) return;
    const j = d.job, busy = j && j.running, p = j && j.progress;
    let help, btn = "";
    if (busy) {
      const last = (j.lines || []).filter(l => l.trim()).slice(-1)[0] || "";
      help = `${esc(p ? p.stage : "Working")}${p && p.total ? ` (step ${p.done + 1} of ${p.total})` : ""}…<br><span style="opacity:.7">${esc(last.slice(0, 120))}</span>`;
    } else if (d.active) {
      help = `Installed and available in Full mode${d.gpu ? ` on ${esc(d.gpu)}` : ""}.`;
    } else if (d.installed) {
      help = "Downloaded. Close Dovetail and open it again, then set Mode to Full.";
    } else if (!d.gpu) {
      help = "Needs an NVIDIA graphics card, and none was found. Lite works fine without them.";
    } else {
      const last = j && !j.running ? (j.lines || []).filter(l => l.trim()).slice(-1)[0] : "";
      help = `Speech, sound and picture matching on your ${esc(d.gpu)}, so Gemini does less. Download is ${esc(d.size)}; it runs in the background and you can keep working.`
        + (last ? `<br><span style="color:#B91C1C">${esc(last)}</span>` : "");
      btn = `<button id="modelsGo">Download</button>`;
    }
    const expanded = !!box.querySelector("details[open]");
    const list = (d.models || []).map(m => `<div style="margin:8px 0"><strong>${esc(m.name)}</strong><br><span style="overflow-wrap:anywhere">${esc(m.model)}</span><br>${esc(m.purpose)}</div>`).join("");
    const details = list ? `<details class="help" style="margin-top:6px" ${expanded ? "open" : ""}><summary style="cursor:pointer;font-weight:600">Which models are included?</summary>${list}<div style="margin-top:8px">The download includes PyTorch and these four models. Full still uses Gemini for clip descriptions and can check matches with it. Local-only descriptions require separate Ollama/Qwen setup.</div></details>` : "";
    box.innerHTML = `<div class="lab"><span>Local AI models</span><span class="help">${help}</span>${details}</div>${btn}`;
    const go = document.getElementById("modelsGo");
    if (go) go.onclick = async () => {
      go.disabled = true;
      const r = await fetch("/api/models/install", {method: "POST"});
      if (!r.ok) { const out = document.getElementById("setSaved"); out.style.color = "#B91C1C"; out.textContent = (await r.json()).detail || "Couldn't start"; }
      models();
    };
    clearTimeout(modelsTimer);
    if (busy) modelsTimer = setTimeout(models, 1500);
  }
  function changed(e) {
    const el = e.target, id = el.dataset && el.dataset.id; if (!id || applying) return;
    stage(id, el.type === "checkbox" ? el.checked : el.value);
    if (id === "library.rename_clips") renderNames();
  }
  dlg.addEventListener("input", changed);
  dlg.addEventListener("change", changed);
  document.getElementById("settingsBtn").onclick = open;
})();
