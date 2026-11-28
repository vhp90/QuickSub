const projects = document.querySelector("#projects");
const notice = document.querySelector("#notice");
const search = document.querySelector("#search");
let jobs = [],
  names = {};
const selected = new Set();
const all = document.querySelector("#all");
const remove = document.querySelector("#delete-selected");
const result = document.querySelector("#result");
const dialog = document.querySelector("#confirm-delete");
const visible = () => jobs.filter(j => j.name.toLowerCase().includes(search.value.toLowerCase()));
let deleting = false;
let revision = 0;
function controls() {
  const choices = visible();
  const n = choices.filter(j => selected.has(j.id)).length;
  all.checked = n > 0 && n === choices.length;
  all.indeterminate = n > 0 && n < choices.length;
  all.disabled = deleting || !choices.length;
  remove.disabled = deleting || !selected.size;
  search.disabled = deleting;
  document.querySelector("#selection").textContent = selected.size + " selected";
}
function link(text, href, cls) {
  const a = document.createElement("a");
  a.textContent = text;
  a.href = href;
  a.className = cls;
  return a;
}
function render() {
  projects.replaceChildren();
  const items = visible();
  controls();
  notice.textContent = items.length
    ? ""
    : jobs.length
      ? "No matching projects."
      : "No projects yet.";
  for (const j of items) {
    const row = document.createElement("article"),
      summary = document.createElement("div"),
      actions = document.createElement("div");
    row.className = "library-row";
    actions.className = "exports";
    const date = document.createElement("small");
    date.textContent = [
      new Date(j.created * 1000).toLocaleString(),
      j.progress.stage,
      j.original && j.original.count + " cues",
    ]
      .filter(Boolean)
      .join(" · ");
    summary.append(link(j.name, "/#" + j.id, "project-name"), date);
    const base = "/api/jobs/" + j.id + "/export/";
    if (j.isolatedReady)
      actions.append(link("Isolated MP3", "/api/jobs/" + j.id + "/media?isolated=true&download=true&compact=true", "export"), link("Isolated WAV", "/api/jobs/" + j.id + "/media?isolated=true&download=true", "export"));
    if (j.original)
      actions.append(link("Original SRT", base + "original", "export"));
    for (const tr of j.tracks) {
      const query = new URLSearchParams({source: tr.source, target: tr.target});
      actions.append(
        link(
          (names[tr.target] || tr.target) + (tr.untranslated ? " partial SRT · " : " SRT · ") + tr.source,
          base + "translated?" + query,
          "export",
        ),
      );
    }
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = selected.has(j.id);
    box.disabled = deleting;
    box.setAttribute("aria-label", "Select " + j.name);
    box.onchange = () => {
      if (box.checked) selected.add(j.id); else selected.delete(j.id);
      controls();
    };
    row.append(box, summary, actions);
    projects.append(row);
  }
}
async function refresh() {
  if (deleting || dialog.open) return;
  const version = ++revision;
  try {
    const response = await fetch("/api/jobs");
    if (response.status === 401) {
      location.replace("/login?next=history");
      return;
    }
    if (!response.ok) throw new Error("Could not load project history.");
    const latest = await response.json();
    if (version !== revision || deleting || dialog.open) return;
    jobs = latest;
    const available = new Set(jobs.map(j => j.id));
    for (const id of selected) if (!available.has(id)) selected.delete(id);
    render();
  } catch (e) {
    notice.textContent = e.message;
  }
}
search.addEventListener("input", () => { selected.clear(); render(); });
all.onchange = () => {
  for (const j of visible()) {
    if (all.checked) selected.add(j.id); else selected.delete(j.id);
  }
  render();
};
remove.onclick = () => {
  document.querySelector("#confirm-title").textContent =
    "Delete " + selected.size + (selected.size === 1 ? " project?" : " projects?");
  dialog.showModal();
};
document.querySelector("#cancel").onclick = () => dialog.close();
document.querySelector("#confirm").onclick = async () => {
  if (deleting) return;
  deleting = true;
  revision++;
  dialog.close();
  const queue = [...selected];
  const errors = [];
  const completed = new Set();
  render();
  try {
    for (const [index, id] of queue.entries()) {
      result.textContent = "Deleting project " + (index + 1) + " of " + queue.length + "…";
      try {
        const response = await fetch("/api/jobs/" + id, {
          method: "DELETE", headers: {"x-quicksub": "studio"}
        });
        if (!response.ok && response.status !== 404) {
          const problem = await response.json().catch(() => ({}));
          throw new Error(problem.detail || response.statusText);
        }
        selected.delete(id);
        completed.add(id);
      } catch (error) {
        errors.push((jobs.find(j => j.id === id)?.name || id) + " — " + error.message);
      }
    }
  } finally {
    jobs = jobs.filter(j => !completed.has(j.id));
    deleting = false;
    render();
    result.textContent = completed.size + " deleted." +
      (errors.length ? " " + errors.length + " could not be deleted. " + errors.slice(0, 3).join("; ") : "");
    await refresh();
  }
};
const config = await fetch("/api/config");
if (config.ok) names = (await config.json()).languages;
await refresh();
setInterval(() => {
  if (!document.hidden) refresh();
}, 15000);
