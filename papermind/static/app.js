"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  chat: "M21 11a9 9 0 0 1-13 8l-5 1 1-5A9 9 0 1 1 21 11Z M8 10h8 M8 14h5",
  library: "M4 4v16 M8 4v16 M12 4v16 M16 5l4 14",
  bookmark: "M6 4q0-1 1-1h10q1 0 1 1v17l-6-4-6 4Z",
  history: "M3 12a9 9 0 1 0 2-6L3 9m0-5v5h5 M12 7v5l4 2",
  layers: "m2 8 10-5 10 5-10 5Z M2 12l10 5 10-5 M2 16l10 5 10-5",
  down: "m6 9 6 6 6-6",
  sliders: "M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7ZM13 15h4v4h-4Z",
  spark: "M10 4Q11 12 19 13Q11 14 10 22Q9 14 1 13Q9 12 10 4ZM19 2v6m-3-3h6",
  search: "M18 10a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0Zm-2 6 6 6",
  arrow: "M12 20V4m-7 7 7-7 7 7",
  link: "M5 19 19 5M6 5h13v13",
  refresh: "M4 10A8 8 0 0 1 19 7l1 2m0-5v5h-5M20 14A8 8 0 0 1 5 17l-1-2m0 5v-5h5",
  x: "m6 6 12 12M6 18 18 6",
  book: "M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14",
  chart: "M4 3v17h17M9 15V9m5 6V5m5 10v-3",
  network:
    "M10 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M4 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0M16 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0M12 7v5H6v4m6-4h6v4",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML =
    '<path stroke="currentColor" fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" d="' +
    paths[name] +
    '"/>';
  return svg;
}
document.querySelectorAll("[data-icon]").forEach((i) => i.replaceWith(icon(i.dataset.icon)));
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function button(label, fn, cls) {
  const e = node("button", label, cls);
  e.onclick = fn;
  return e;
}
function load(key) {
  try {
    return JSON.parse(localStorage.getItem("papermind." + key)) || [];
  } catch {
    return [];
  }
}
function store(key, list) {
  try {
    localStorage.setItem("papermind." + key, JSON.stringify(list));
  } catch {
    $("stats").textContent = "Browser storage unavailable. Changes are temporary.";
  }
}
const saved = load("saved");
let historyList = load("history").map((item) =>
    typeof item === "string" ? { question: item, paper_id: null } : item,
  ),
  papers = [],
  view = "ask",
  mode = "ask",
  busy = false,
  offset = 0;
const examples = [
  ["1808.10059", "Why is launching a slot tagger for a new assistant domain expensive?"],
  [
    "1906.00424",
    "What proportion of reference contract summary words was absent from the original text?",
  ],
  [
    "1906.05685",
    "Why did the African translation researchers remove duplicate Autshumato sentences?",
  ],
  [
    "2004.02401",
    "Why can a very small gradient descent step size be costly in neural translation?",
  ],
  ["2002.12699", "How many obituaries were annotated?"],
  [
    "1809.05807",
    "How might the dual memory team extend its sentiment work beyond overall predictions?",
  ],
];
function fill(question) {
  setView("ask");
  $("question").value = question;
  $("question").focus();
}
function suggestions() {
  let choices = examples
    .filter(
      ([id]) =>
        papers.some((p) => p.paper_id === id) && (!$("paper").value || $("paper").value === id),
    )
    .map((x) => x[1]);
  if (choices.length < 3)
    choices.push(
      "What datasets were used in the experiments?",
      "How did the authors evaluate their approach?",
      "What limitations did the authors identify?",
      "Which baselines did the study compare?",
    );
  const cards = document.querySelector(".cards");
  cards.replaceChildren();
  for (let i = 0; i < 3; i++) {
    const text = choices[(i + offset) % choices.length];
    const b = button("", () => fill(text)),
      row = node("span", null, "row"),
      badge = node("b");
    badge.append(icon(["network", "chart", "book"][i]));
    row.append(badge, icon("link"));
    b.append(row, node("span", text));
    cards.append(b);
  }
}
function scope(id) {
  $("paper").value = id;
  $("scopeText").textContent = $("paper").selectedOptions[0]?.textContent || "All papers";
  offset = 0;
  suggestions();
}
function setView(next) {
  view = next;
  document
    .querySelectorAll("nav button")
    .forEach((b) => b.classList.toggle("active", b.dataset.view === next));
  $("ask").hidden = next !== "ask";
  $("collection").hidden = next === "ask";
  if (next === "ask") {
    if (!busy) {
      $("ask").classList.remove("compact");
      $("result").replaceChildren();
      $("question").value = "";
    }
  } else {
    $("filter").value = "";
    renderCollection();
  }
  window.scrollTo(0, 0);
}
function pin(hit) {
  const b = button(
    "",
    () => {
      const i = saved.findIndex((x) => x.chunk_id === hit.chunk_id);
      if (i < 0) saved.unshift(hit);
      else saved.splice(i, 1);
      store("saved", saved);
      update();
      if (view === "saved") renderCollection();
    },
    "pin",
  );
  function update() {
    const active = saved.some((x) => x.chunk_id === hit.chunk_id);
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", active);
    b.title = active ? "Remove from saved" : "Save passage";
    b.setAttribute("aria-label", b.title);
  }
  b.append(icon("bookmark"));
  update();
  return b;
}
function source(hit, library = false) {
  const item = node("article"),
    top = node("div", null, "row"),
    meta = node("div");
  const pages = hit.page_start
    ? "p. " + hit.page_start + (hit.page_end > hit.page_start ? "–" + hit.page_end : "")
    : "";
  meta.append(
    node("h3", hit.title),
    node(
      "small",
      [hit.paper_id, hit.year, hit.section, pages, library ? hit.passages + " passages" : ""]
        .filter(Boolean)
        .join(" · "),
    ),
  );
  top.append(meta);
  if (!library) top.append(pin(hit));
  item.append(top);
  if (hit.text) item.append(node("p", hit.text));
  const row = node("div", null, "row");
  if (hit.source_url && /^https?:\/\//i.test(hit.source_url)) {
    const a = node("a", "Open paper");
    a.href = hit.source_url;
    a.target = "_blank";
    a.rel = "noreferrer";
    a.append(icon("link"));
    row.append(a);
  }
  row.classList.add("bar");
  if (hasPDF(hit)) row.append(button(library ? "Read PDF" : "View passage", () => readPDF(hit)));
  if (library) {
    const bib = node("a", "BibTeX");
    bib.href = "/api/bibtex?" + new URLSearchParams({ paper_id: hit.paper_id });
    bib.download = "papermind.bib";
    row.append(bib, membership(hit));
    row.append(
      button(
        "Ask this paper",
        () => {
          setMode("ask");
          scope(hit.paper_id);
          fill("");
        },
        "primary",
      ),
    );
  }
  item.append(row);
  return item;
}
function renderCollection() {
  const library = view === "library",
    items = library ? members() : saved;
  $("libraryTools").hidden = !library;
  document.querySelector("#collection h1").textContent = library
    ? "Paper library"
    : "Saved passages";
  const q = $("filter").value.toLowerCase();
  const shown = items.filter((x) =>
    [x.title, x.paper_id, x.section, x.text].join(" ").toLowerCase().includes(q),
  );
  $("count").textContent =
    shown.length +
    " of " +
    items.length +
    (library ? " papers" : " passages · Stored in this browser");
  $("items").replaceChildren(...shown.map((h) => source(h, library)));
  if (!shown.length)
    $("items").append(
      node(
        "p",
        q
          ? "No matches."
          : library
            ? folder()
              ? "Add papers from All papers using the collection menu."
              : "Upload a PDF to begin."
            : "Use the bookmark icon on a passage to save it here.",
        "notice",
      ),
    );
}
function setMode(next) {
  mode = next;
  $("answerMode").classList.toggle("active", mode === "ask");
  $("searchMode").classList.toggle("active", mode === "search");
  $("question").placeholder =
    mode === "ask" ? "What would you like to know?" : "Search passages by topic or keyword…";
}
function answerTitle(data) {
  if (data.reason === "select_paper") return "Choose a paper";
  if (data.synthesized) return "Explanation";
  if (data.method === "overview") return "Main idea · From the paper";
  if (data.partial) return "Partial answer · Only the supported part is shown";
  if (data.extractive) return "From the paper";
  if (!data.abstained) return "Answer";
  if (data.reason === "ambiguous_quote") return "Multiple possible sources";
  if (["unverified_answer", "unsupported_number", "invalid_response"].includes(data.reason))
    return "Couldn’t verify the answer";
  return "Insufficient evidence";
}

function answerText(data) {
  if (!data.abstained || data.reason === "select_paper") return data.answer;
  if (data.reason === "ambiguous_quote")
    return "More than one paper matched. Select one paper and ask again.";
  if (data.reason === "context_budget")
    return "The retrieved passages were too long to check. Try a more specific question.";
  if (!data.passages.length)
    return "No matching passages. Try different keywords or a wider paper selection.";
  if (data.reason === "insufficient_evidence")
    return "The retrieved passages didn’t give a clear answer. Review them below or try a more specific question.";
  return "I found relevant passages but couldn’t confirm the generated wording against a single source sentence. Review the passages below.";
}

function showResult(data) {
  const out = $("result");
  out.replaceChildren();
  const row = node("div", null, "row");
  row.append(
    node(
      "small",
      data.method + " · " + (data.cached ? "Cache hit · " : "") + data.elapsed_ms + " ms",
    ),
    button("New question", () => fill("")),
  );
  out.append(row, node("h2", data.question));
  if (data.query !== data.question) out.append(node("small", "Searched for “" + data.query + "”"));
  if (data.mode === "ask") {
    const answer = node("div", null, "answer");
    answer.append(node("h2", answerTitle(data)), node("p", answerText(data)));
    for (const c of data.citations) {
      if (
        data.extractive &&
        !hasPDF(c) &&
        data.citations.find((x) => x.chunk_id === c.chunk_id) !== c
      )
        continue;
      const quote = node("blockquote", data.extractive ? "" : "“" + c.quote + "”");
      const a = node("a", c.title + " · " + c.section);
      a.href = "#source-" + c.chunk_id;
      quote.append(a);
      if (hasPDF(c)) quote.append(button("View citation in PDF", () => readPDF(c)));
      answer.append(quote);
    }
    out.append(answer);
  }
  if (data.reason === "select_paper") return;
  out.append(node("h2", "Passages (" + data.passages.length + ")"));
  if (!data.passages.length)
    out.append(node("p", "No results. Try a broader query or choose all papers."));
  for (const hit of data.passages) {
    const entry = source(hit);
    entry.id = "source-" + hit.chunk_id;
    out.append(entry);
  }
}
async function submit(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || busy) return;
  const payload = {
    question,
    mode,
    method: $("method").value,
    paper_id: $("paper").value || null,
    limit: Number($("limit").value),
    rewrite: $("rewrite").checked,
  };
  busy = true;
  $("send").disabled = true;
  $("ask").classList.add("compact");
  $("result").replaceChildren(
    node(
      "p",
      mode === "ask"
        ? "Checking the papers for evidence… First use can take a minute."
        : "Searching the library…",
      "notice",
    ),
  );
  try {
    const data = await runQuery(payload, $("result"));
    const entry = { question, paper_id: payload.paper_id };
    historyList = [
      entry,
      ...historyList.filter((q) => q.question !== question || q.paper_id !== entry.paper_id),
    ].slice(0, 30);
    store("history", historyList);
    showResult(data);
  } catch (err) {
    $("result").replaceChildren(
      node("p", err.message, "notice"),
      button("Back", () => fill(question)),
    );
  } finally {
    busy = false;
    $("send").disabled = false;
  }
}
$("composer").onsubmit = submit;
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
};
$("answerMode").onclick = () => setMode("ask");
$("searchMode").onclick = () => setMode("search");
$("shuffle").onclick = () => {
  offset += 2;
  suggestions();
};
$("paper").onchange = (e) => scope(e.target.value);
$("filter").oninput = renderCollection;
$("settings").onclick = () => $("options").showModal();
$("history").onclick = () => {
  $("queries").replaceChildren(
    ...historyList.map(({ question, paper_id }) => {
      const paper = papers.find((p) => p.paper_id === paper_id);
      const label = paper_id ? question + " · " + (paper?.title || "Paper unavailable") : question;
      const entry = button(label, () => {
        $("past").close();
        scope(paper_id || "");
        fill(question);
      });
      entry.disabled = Boolean(paper_id && !paper);
      return entry;
    }),
  );
  if (!historyList.length)
    $("queries").append(node("p", "Your recent questions will appear here."));
  $("clear").hidden = !historyList.length;
  $("past").showModal();
};
$("clear").onclick = () => {
  historyList = [];
  store("history", historyList);
  $("past").close();
};
document
  .querySelectorAll("[data-close]")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
document
  .querySelectorAll("[data-view]")
  .forEach((b) => (b.onclick = () => setView(b.dataset.view)));
async function init() {
  suggestions();
  try {
    const [status, library] = await Promise.all(
      ["/api/status", "/api/papers"].map(async (url) => (await fetch(url)).json()),
    );
    papers = library;
    const current = $("paper").value;
    $("paper").length = 1;
    for (const p of papers) $("paper").add(new Option(p.title, p.paper_id));
    scope(current);
    refreshFolders();
    $("status").textContent = status.ready ? "Local workspace" : "No index";
    $("status").classList.toggle("ready", status.ready);
    $("stats").textContent = status.ready
      ? status.papers + " papers   ·   " + status.passages.toLocaleString() + " passages indexed"
      : "Upload a PDF in Library to get started.";
    if (!status.vectors) {
      $("method").value = "keyword";
      for (const option of $("method").options) option.disabled = option.value !== "keyword";
      if (!status.ready || !current) setMode("search");
    }
    suggestions();
    if (view !== "ask") renderCollection();
  } catch {
    $("status").textContent = "Offline";
    $("stats").textContent = "Could not connect to PaperMind.";
  }
}
// An ink landscape, generated once from a fixed seed so reloads keep the same skyline.
function landscape() {
  const svg = $("landscape");
  let seed = 8051;
  function rand() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  let art =
    '<defs><linearGradient id="sky" x2="0" y2="1"><stop stop-color="#f2f6f0"/><stop offset=".6" stop-color="#fff8ea"/><stop offset="1" stop-color="#faf9f5"/></linearGradient><linearGradient id="fog" x2="0" y2="1"><stop offset=".5" stop-color="#faf9f5" stop-opacity="0"/><stop offset=".87" stop-color="#faf9f5" stop-opacity=".72"/><stop offset="1" stop-color="#faf9f5"/></linearGradient><radialGradient id="light"><stop stop-color="#faf9f5"/><stop offset="1" stop-color="#faf9f5" stop-opacity="0"/></radialGradient></defs><rect width="1440" height="510" fill="url(#sky)"/><ellipse cx="720" cy="180" rx="615" ry="337" fill="url(#light)"/><ellipse id="sun" cx="1178" cy="126" rx="53" ry="53" fill="#efab74" opacity=".85"/>';
  for (let i = 0; i < 34; i++) {
    const x = rand() * 1440,
      y = 80 + rand() * 170;
    art +=
      '<path d="M' +
      x +
      " " +
      y +
      "h" +
      rand() * 126 +
      '" stroke="#fffdf5" stroke-width="' +
      (rand() * 4 + 1) +
      '" opacity=".55"/>';
  }
  const shapes = [
    [140, 175, 143, 182, 176, 225, 254, 258, 282, 251, 220, 195, 169, 125, 161, 102, 135],
    [213, 175, 202, 228, 268, 284, 298, 322, 311, 313, 265, 234, 217, 183, 151, 190, 158],
    [174, 217, 235, 276, 272, 312, 339, 343, 350, 341, 315, 309, 260, 242, 211, 226, 184],
    [236, 252, 298, 327, 352, 367, 378, 395, 386, 377, 354, 339, 321, 288, 261, 242, 258],
    [294, 320, 357, 384, 407, 434, 444, 448, 460, 432, 412, 397, 383, 345, 330, 295, 279],
    [352, 383, 410, 442, 471, 489, 502, 512, 512, 502, 491, 467, 453, 421, 392, 372, 344],
  ];
  const palette = ["#d9e5dc", "#bfd8cd", "#95bfaf", "#66a192", "#387f75", "#185752"];
  shapes.forEach((peaks, k) => {
    let heights = peaks;
    for (let step = 0; step < 6; step++) {
      const h = [];
      for (let i = 1; i < heights.length; i++)
        h.push(
          heights[i - 1],
          (heights[i - 1] + heights[i]) / 2 + (rand() - 0.5) * 34 * Math.pow(0.58, step),
        );
      h.push(heights.at(-1));
      heights = h;
    }
    const points = heights.map(
      (h, i) => ((i * 1440) / (heights.length - 1)).toFixed(1) + "," + h.toFixed(1),
    );
    art += '<path d="M' + points.join(" ") + ' V510H0Z" fill="' + palette[k] + '"/>';
    let strokes = "";
    for (let i = 0; i < heights.length; i += 1) {
      const x = (i * 1440) / (heights.length - 1),
        y = heights[i],
        len = rand() * 57 + 7;
      strokes +=
        "M" +
        x.toFixed(1) +
        " " +
        y.toFixed(1) +
        "l" +
        ((x < 720 ? -1 : 1) * len * 0.45).toFixed(1) +
        " " +
        len.toFixed(1);
    }
    art += '<path d="' + strokes + '" stroke="#295f54" opacity=".10" stroke-width=".85"/>';
    if (k >= 3) {
      let trees = "";
      for (let j = 0; j < 410; j++) {
        const i = Math.floor(rand() * 1024),
          x = (i * 1440) / 1024,
          y = heights[i] + 3;
        if (x > 374 && x < 1066) continue;
        const h = (3 + rand() ** 2 * (k - 2) * 21) * (0.3 + Math.abs(x - 720) / 800);
        trees += "M" + x.toFixed(1) + " " + (y - h).toFixed(1);
        for (let b = 1; b <= 4; b++) {
          const w = h * b * 0.032;
          trees +=
            "l" +
            (-w).toFixed(1) +
            " " +
            (h * 0.35).toFixed(1) +
            "h" +
            (2 * w).toFixed(1) +
            "l" +
            (-w).toFixed(1) +
            " " +
            (-h * 0.115).toFixed(1);
        }
      }
      art += '<path d="' + trees + '" fill="' + palette[k] + '"/>';
    }
  });
  art += '<rect width="1440" height="510" fill="url(#fog)"/>';
  for (const [x, y, s] of [
    [259, 108, 1.1],
    [296, 85, 0.75],
    [319, 106, 0.54],
    [1108, 110, 0.75],
    [1134, 89, 0.52],
  ]) {
    art +=
      '<path transform="translate(' +
      x +
      " " +
      y +
      ") scale(" +
      s +
      ')" fill="#345951" d="M-13-4Q-4-4 0 0Q4-7 14-7Q5-5 0 3Q-6-2-13-4Z"/>';
  }
  svg.innerHTML = art;
  const sun = $("sun");
  function resize() {
    const width = svg.clientWidth;
    if (!width) return;
    const small = width < 780;
    sun.setAttribute("cx", small ? 1235 : 1178);
    sun.setAttribute("cy", small ? 76 : 126);
    sun.setAttribute("ry", small ? 34 : 53);
    sun.setAttribute("rx", ((small ? 34 : 53) * 1440 * svg.clientHeight) / (510 * width));
  }
  new ResizeObserver(resize).observe(svg);
  resize();
}
landscape();

async function runQuery(payload, out) {
  const streaming = payload.mode === "ask";
  const r = await fetch(streaming ? "/api/stream" : "/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) {
    const { detail } = await r.json();
    throw Error(typeof detail === "string" ? detail : "Enter a question with 1–64 search terms.");
  }
  if (!streaming) return r.json();
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  const preview = $("preview").checked;
  const draft = node("p");
  let pending = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) throw Error("Stream interrupted. Please retry.");
    const lines = (pending + value).split("\n");
    pending = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (event.error) throw Error(event.error);
      if (event.result) return event.result;
      if (!preview) {
        if (!draft.isConnected) {
          draft.textContent = "Checking the answer against the retrieved passages…";
          out.replaceChildren(draft);
        }
        continue;
      }
      if (!draft.isConnected)
        out.replaceChildren(
          node("small", "Draft · Checking citations before publishing the answer"),
          draft,
        );
      draft.append(event.draft);
    }
  }
}

const folders = load("collections");
const folder = () => folders.find((f) => f.name === $("folder").value);
const members = () => (folder() ? papers.filter((p) => folder().ids.includes(p.paper_id)) : papers);
function refreshFolders(name = $("folder").value) {
  store("collections", folders);
  $("folder").replaceChildren(
    new Option("All papers", ""),
    ...folders.map((f) => new Option(f.name, f.name)),
  );
  $("folder").value = folders.some((f) => f.name === name) ? name : "";
  $("rename").hidden = $("remove").hidden = !folder();
  $("compare").disabled = members().length < 2;
  if (view === "library") renderCollection();
}
function createFolder(existing, pid) {
  const name = prompt("Collection name", existing?.name || "")?.trim();
  if (!name) return;
  if (
    folders.some((f) => f !== existing && f.name.toLowerCase() === name.toLowerCase()) ||
    name.toLowerCase() === "all papers"
  )
    return alert("Choose a unique collection name.");
  if (existing) existing.name = name;
  else folders.push({ name, ids: pid ? [pid] : [] });
  refreshFolders(pid ? $("folder").value : name);
}
$("folder").onchange = () => refreshFolders();
$("create").onclick = () => createFolder();
$("rename").onclick = () => createFolder(folder());
$("remove").onclick = () => {
  if (confirm("Delete this collection? Papers will stay in the library.")) {
    folders.splice(folders.indexOf(folder()), 1);
    refreshFolders("");
  }
};
function membership(paper) {
  const menu = node("select");
  menu.setAttribute("aria-label", "Organize " + paper.title);
  const active = (f) => f.ids.includes(paper.paper_id);
  menu.add(new Option("Collections (" + folders.filter(active).length + ")", ""));
  folders.forEach((f, i) =>
    menu.add(new Option((active(f) ? "Remove from " : "Add to ") + f.name, String(i))),
  );
  menu.add(new Option("New collection…", "new"));
  menu.onchange = () => {
    const key = menu.value;
    menu.value = "";
    if (!key) return;
    if (key === "new") return createFolder(null, paper.paper_id);
    const f = folders[Number(key)];
    if (active(f)) f.ids.splice(f.ids.indexOf(paper.paper_id), 1);
    else f.ids.push(paper.paper_id);
    refreshFolders();
  };
  return menu;
}
$("upload").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  $("file").value = "";
  if (file.size > 25 * 1024 * 1024)
    return ($("progress").textContent = "Choose a PDF under 25 MiB.");
  $("upload").disabled = true;
  $("progress").textContent = "Parsing and indexing " + file.name + "…";
  const target = folder();
  try {
    const r = await fetch("/api/upload?" + new URLSearchParams({ name: file.name }), {
      method: "POST",
      headers: { "Content-Type": "application/pdf" },
      body: file,
    });
    const data = await r.json();
    if (!r.ok)
      throw Error(typeof data.detail === "string" ? data.detail : "Could not import this PDF.");
    if (target) target.ids.push(data.paper_id);
    $("filter").value = "";
    await init();
    $("progress").textContent = "Indexed " + data.title + " · " + data.passages + " passages";
  } catch (e) {
    $("progress").textContent = e.message;
  } finally {
    $("upload").disabled = false;
  }
};

const hasPDF = (hit) =>
  papers.some((p) => p.paper_id === hit.paper_id && p.version === hit.version && p.pdf);
let pageURL, pageRequest;
$("reader").onclose = () => {
  pageRequest?.abort();
  if (pageURL) URL.revokeObjectURL(pageURL);
};
function readPDF(hit) {
  let number = hit.quote_page || hit.page_start || 1;
  const image = $("pageImage");
  $("pdfTitle").textContent = hit.title;
  $("excerpt").textContent = hit.quote || hit.text || "";
  image.classList.remove("large");
  $("zoom").textContent = "Zoom in";
  $("zoom").onclick = () => {
    $("zoom").textContent = image.classList.toggle("large") ? "Fit page" : "Zoom in";
  };
  $("next").onclick = () => display(number + 1);
  $("prev").onclick = () => display(number - 1);
  async function display(n) {
    pageRequest?.abort();
    pageRequest = new AbortController();
    $("pageNumber").textContent = "Loading…";
    $("prev").disabled = $("next").disabled = true;
    image.hidden = true;
    const params = new URLSearchParams({ paper_id: hit.paper_id, number: n });
    if (hit.chunk_id) params.set("chunk_id", hit.chunk_id);
    if (hit.sentence != null) params.set("sentence", hit.sentence);
    try {
      const r = await fetch("/api/page?" + params, { signal: pageRequest.signal });
      if (!r.ok) throw Error("Page unavailable");
      const blob = await r.blob();
      if (pageURL) URL.revokeObjectURL(pageURL);
      image.src = pageURL = URL.createObjectURL(blob);
      image.hidden = false;
      $("canvas").scrollTo(0, 0);
      number = n;
      const total = Number(r.headers.get("X-Pages"));
      $("pageNumber").textContent =
        n +
        " / " +
        total +
        (hit.chunk_id && n >= hit.page_start && n <= hit.page_end
          ? r.headers.get("X-Quote-Match") === "1"
            ? " · Quote"
            : " · Passage"
          : "");
      $("prev").disabled = n === 1;
      $("next").disabled = n === total;
    } catch (e) {
      if (e.name !== "AbortError") $("pageNumber").textContent = e.message;
    }
  }
  $("reader").showModal();
  display(number);
}

$("compare").onclick = () => {
  ["left", "right"].forEach((id, i) => {
    $(id).replaceChildren(...members().map((p) => new Option(p.title, p.paper_id)));
    $(id).selectedIndex = i;
  });
  $("sides").replaceChildren();
  $("comparison").showModal();
};
$("compareForm").onsubmit = async (e) => {
  e.preventDefault();
  const ids = [$("left").value, $("right").value];
  if (ids[0] === ids[1]) return ($("sides").textContent = "Choose two different papers.");
  const question = $("topic").value.trim();
  const panels = ids.map(() => node("div", "Finding evidence…"));
  $("sides").replaceChildren(...panels);
  const options = {
    question,
    method: $("method").value,
    rewrite: $("rewrite").checked,
    limit: 3,
    mode: "ask",
  };
  const controls = [...$("compareForm").elements];
  controls.forEach((el) => (el.disabled = true));
  try {
    for (const [i, paper_id] of ids.entries()) {
      const panel = panels[i];
      try {
        const data = await runQuery({ ...options, paper_id }, panel);
        panel.replaceChildren(
          node("h3", papers.find((p) => p.paper_id === paper_id).title),
          node("small", answerTitle(data)),
          node("p", answerText(data), "answer"),
        );
        for (const c of data.citations) {
          if (
            data.extractive &&
            !hasPDF(c) &&
            data.citations.find((x) => x.chunk_id === c.chunk_id) !== c
          )
            continue;
          const quote = node("blockquote", data.extractive ? c.section : c.quote);
          if (hasPDF(c)) quote.append(button("View citation in PDF", () => readPDF(c)));
          panel.append(quote);
        }
        for (const hit of data.passages) panel.append(source(hit));
      } catch (err) {
        panel.textContent = err.message;
      }
    }
  } finally {
    controls.forEach((el) => (el.disabled = false));
  }
};
init();
