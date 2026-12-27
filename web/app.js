import { REPOS, describe, esc, highlight, renderMarkdown, splitSources } from "./text.js";

const local = ["localhost", "127.0.0.1"].includes(location.hostname);
const API = local ? "http://127.0.0.1:8000" : "https://api.tusharyadav.dev";

const $ = (selector, root = document) => root.querySelector(selector);
const title = $("#title");
const homeTitle = title.innerHTML;
const pageTitle = document.title;
const result = $("#result");
const input = $("#question");
let routed = null; // the address the page is showing
let latest = 0; // the newest request, so a slow older one can't replace it

async function post(path, query) {
  let response;
  try {
    response = await fetch(API + path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query }),
      signal: AbortSignal.timeout(90_000),
    });
  } catch {
    throw new Error("The service isn't responding. Try again in a minute.");
  }
  if (response.ok) return response.json();
  const body = await response.json().catch(() => null);
  if (body?.error?.message) throw new Error(body.error.message); // written for visitors
  if (response.status === 429) throw new Error("That's a lot of questions at once. Wait a minute and try again.");
  if (response.status === 503) throw new Error("The service is still starting up. Try again in a minute.");
  throw new Error("Something went wrong on our side. Try again in a minute.");
}

function card(doc, i, id = "") {
  const source = describe(doc);
  return `<article class="source ${doc.repo}" ${id && `id="${id}"`} style="--i:${i}">
    <header><h3>${esc(source.name)}</h3>
    <p>${esc(source.path)}${source.lines && `, ${source.lines}`} · <a href="${esc(source.url)}" target="_blank" rel="noopener">Open on GitHub</a></p></header>
    <pre tabindex="0"><code>${doc.language === "python" ? highlight(source.code) : esc(source.code)}</code></pre></article>`;
}

/** Both project columns. `used` gets cards, `rest` is folded away. */
function sides(used, rest, foldLabel) {
  return Object.entries(REPOS)
    .map(([repo, { name }]) => {
      const mine = used.filter((doc) => doc.repo === repo);
      const more = rest.filter((doc) => doc.repo === repo);
      return `<div class="side ${repo}"><h2>${name}</h2>
        ${mine.map((doc, i) => card(doc, i, `source-${used.indexOf(doc)}`)).join("") || `<p>No ${name} code was used here.</p>`}
        ${more.length ? `<details><summary>${foldLabel(more.length)}</summary>${more.map((doc) => card(doc, 0)).join("")}</details>` : ""}</div>`;
    })
    .join("");
}

const topFew = (docs, n) =>
  Object.keys(REPOS).flatMap((repo) => docs.filter((doc) => doc.repo === repo).slice(0, n));

function showMatches(docs, waiting) {
  const used = topFew(docs, waiting ? 2 : 5);
  const files = new Set(docs.map((doc) => doc.file_path)).size;
  const found = docs.length ? `Found ${docs.length} pieces of code in ${files} files` : "Nothing matched";
  const middle = waiting
    ? `<div class="wait"><h2>${found}</h2><p>Reading them and writing your answer. This usually takes 5 to 10 seconds.</p>
       <div class="meet"><i class="fastapi"></i><i class="qdrant-client"></i></div></div>`
    : `<h2>${found}</h2>${docs.length ? "" : "<p>Try naming the function or class you have in mind.</p>"}`;
  const rest = waiting ? [] : docs.filter((doc) => !used.includes(doc));
  result.innerHTML = `<div class="stage ${waiting ? "" : "code-only"}"><div class="middle">${middle}</div>
    ${docs.length ? sides(used, rest, (n) => `${n} weaker matches`) : ""}</div>`;
}

function showAnswer(data) {
  const { used, rest } = splitSources(data.answer, data.used_documents);
  const model = data.model_name.split("/").pop().replace(/^[a-z]+\./, "");
  const gaps = data.limitations.length
    ? `<div class="gaps"><h3>What the code didn't show</h3><ul>${data.limitations.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div>`
    : "";
  result.innerHTML = `<div class="stage"><svg class="threads" aria-hidden="true"></svg>
    <div class="middle answer">${renderMarkdown(data.answer, used)}${gaps}
    <p class="meta">Written by ${esc(model)} in ${(data.total_pipeline_latency_ms / 1000).toFixed(1)} seconds. AI can make mistakes, so check it against the code.</p></div>
    ${sides(used, rest, (n) => `${n} more ${n === 1 ? "piece" : "pieces"} it read`)}</div>`;

  for (const pre of result.querySelectorAll(".answer pre")) {
    const box = document.createElement("div");
    box.className = "codebox";
    pre.replaceWith(box);
    box.innerHTML = '<button type="button">Copy</button>';
    box.append(pre);
    $("button", box).onclick = async (event) => {
      await navigator.clipboard.writeText(pre.textContent);
      event.target.textContent = "Copied";
      setTimeout(() => (event.target.textContent = "Copy"), 1500);
    };
  }
  for (const cite of result.querySelectorAll(".cite")) {
    const id = cite.hash.slice(1);
    const light = (on) => () => {
      for (const el of result.querySelectorAll(`#${id}, [href="#${id}"], [data-to="${id}"]`)) el.classList.toggle("on", on);
    };
    cite.onmouseenter = cite.onfocus = light(true);
    cite.onmouseleave = cite.onblur = light(false);
    // Not a real jump: the address holds the question.
    cite.onclick = (event) => {
      event.preventDefault();
      $(`#${id}`).scrollIntoView({ block: "nearest" });
    };
  }
  drawThreads();
  // Draw them in once, then only move them when the layout changes.
  setTimeout(() => $(".threads", result)?.classList.add("drawn"), 900);
  new ResizeObserver(drawThreads).observe($(".stage", result));
}

const curve = (x1, y1, x2, y2) => `M${x1} ${y1}C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}`;

/** Lines in the gutters, from where a file is first cited to its card. */
function drawThreads() {
  const svg = $(".threads", result);
  if (!svg) return;
  const stage = svg.parentElement.getBoundingClientRect();
  const middle = $(".middle", result).getBoundingClientRect();
  const drawn = new Set();
  let html = "";
  for (const cite of result.querySelectorAll(".cite")) {
    const id = cite.hash.slice(1);
    if (drawn.has(id)) continue;
    drawn.add(id);
    const repo = cite.classList.contains("fastapi") ? "fastapi" : "qdrant-client";
    const left = repo === "fastapi";
    const from = cite.getBoundingClientRect();
    const to = $(`#${id}`).getBoundingClientRect();
    html += `<path class="${repo}" data-to="${id}" pathLength="1" d="${curve(
      (left ? middle.left - 8 : middle.right + 8) - stage.left,
      from.top + from.height / 2 - stage.top,
      (left ? to.right : to.left) - stage.left,
      to.top + 24 - stage.top,
    )}"/>`;
  }
  svg.innerHTML = html;
}

const lerp = (from, to, p) => from + (to - from) * p;
const still = matchMedia("(prefers-reduced-motion: reduce)");
let hero = null; // sizes that only change with the window, so scrolling measures nothing

/**
 * The home page's scroll moment. The two highlighted lines start apart, joined by a
 * curved thread, and slide until they meet across the seam as the band comes to rest.
 */
function measureHero() {
  if (document.body.dataset.view !== "home") return;
  const band = $(".band");
  const panes = [...band.querySelectorAll(".excerpts pre")];
  const range = document.createRange();
  range.selectNodeContents($("#hit-from"));
  const height = panes[0].clientHeight;
  const sideBySide = panes[1].offsetTop === panes[0].offsetTop;
  hero = {
    band,
    travel: Math.max(1, band.offsetHeight - innerHeight),
    seam: panes[0].clientWidth,
    textEnd: range.getBoundingClientRect().right,
    lines: panes.map((pane, i) => {
      const code = $("code", pane);
      const hit = $(".hit", pane).getBoundingClientRect();
      return {
        code,
        at: hit.top + hit.height / 2 - code.getBoundingClientRect().top,
        from: sideBySide ? [190, 90][i] : height * [0.75, 0.25][i],
        to: height * 0.5,
      };
    }),
  };
  band.style.setProperty("--band", `${band.offsetHeight}px`);
  // On a phone, put the seam behind the middle of the question box.
  const form = $("#ask");
  band.style.setProperty("--seam", `${form.offsetTop + form.offsetHeight / 2}px`);
  moveHero();
}

function moveHero() {
  if (!hero || document.body.dataset.view !== "home") return;
  const p = still.matches ? 0 : Math.min(1, Math.max(0, scrollY / hero.travel));
  hero.band.style.setProperty("--p", p);
  const [left, right] = hero.lines.map(({ code, at, from, to }) => {
    const y = lerp(from, to, p);
    code.style.transform = `translateY(${y - at}px)`;
    return y;
  });
  $("#hero-thread").setAttribute("d", curve(Math.min(hero.textEnd + 20, hero.seam - 48), left, hero.seam + 24, right));
}

/** Shows whatever the address says: a question, a code search, or the home page. */
async function route() {
  const request = ++latest;
  routed = location.search;
  const params = new URLSearchParams(location.search);
  const query = params.get("q")?.trim().slice(0, 1000);
  const codeOnly = params.get("mode") === "code";
  document.body.dataset.view = query ? "result" : "home";
  result.hidden = !query;
  if (!query) {
    title.innerHTML = homeTitle;
    document.title = pageTitle;
    measureHero();
    return;
  }
  title.textContent = query;
  document.title = `${query} · Cross-Repo RAG`;
  input.value = "";
  input.placeholder = "Ask another question";
  result.innerHTML = '<div class="stage"><div class="middle wait"><h2>Searching both projects</h2></div></div>';
  scrollTo({ top: 0, behavior: "instant" });
  title.focus({ preventScroll: true });
  try {
    const answer = codeOnly ? null : post("/query", query);
    answer?.catch(() => {}); // reported below, once the search is on screen
    let answered = false;
    answer?.then(() => (answered = true), () => {});
    const { documents } = await post("/retrieve", query);
    if (request !== latest) return;
    if (!answered) showMatches(documents, !codeOnly);
    if (answer) {
      const data = await answer;
      if (request === latest) showAnswer(data);
    }
  } catch (error) {
    if (request === latest) result.innerHTML = `<p class="error" role="alert">${esc(error.message)}</p>`;
  }
}

function go(url) {
  history.pushState(null, "", url);
  route();
}

$("#ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;
  const mode = event.submitter?.value === "code" ? "&mode=code" : "";
  go(`?q=${encodeURIComponent(query)}${mode}`);
});
document.addEventListener("click", (event) => {
  const link = event.target.closest(".examples a, [data-home]");
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  go(link.matches("[data-home]") ? location.pathname : link.getAttribute("href"));
});
// The sections live on the home page, so leave the answer first.
for (const link of document.querySelectorAll('.links a[href^="#"]')) {
  link.addEventListener("click", () => {
    if (document.body.dataset.view === "home") return;
    history.pushState(null, "", location.pathname);
    route();
  });
}
addEventListener("popstate", () => {
  if (location.search !== routed) route(); // not for jumps to a section
});
addEventListener("resize", measureHero);
addEventListener("scroll", () => requestAnimationFrame(moveHero), { passive: true });
document.fonts.ready.then(measureHero);
// The band is parked behind the page once you scroll, so bring it back for keyboard users.
$(".band").addEventListener("focusin", () => {
  if (document.body.dataset.view === "home" && scrollY > innerHeight / 2) scrollTo({ top: 0 });
});
route();
