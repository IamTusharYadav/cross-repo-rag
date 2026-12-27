// Turns API data into safe HTML. Pure functions, tested in text.test.mjs.

export const REPOS = {
  // Links point at the indexed commit, so the lines always match.
  "saleor-dashboard": { name: "Dashboard", url: "https://github.com/saleor/saleor-dashboard/blob/8c99bf172c21abf86785fa2b9e5829d0deef21ba" },
  saleor: { name: "Backend", url: "https://github.com/saleor/saleor/blob/30e96205b5ec2045a8f298aea62f831a296eecfe" },
};

export const esc = (text) =>
  text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

/** What a reader needs from a stored chunk: name, path, link and code. */
export function describe(doc) {
  const path = doc.file_path.split("/").slice(1).join("/");
  const name = (doc.symbol_name ?? "")
    .replace(/\s*\{\s*#.*?\}/, "")
    .replaceAll("`", "")
    .replaceAll("::", ".")
    .trim();
  return {
    name: name || path.split("/").pop(),
    path,
    lines: doc.start_line == null ? "" : doc.start_line === doc.end_line ? `line ${doc.start_line}` : `lines ${doc.start_line}–${doc.end_line}`,
    url: `${REPOS[doc.repo].url}/${path}${doc.start_line == null ? "" : `#L${doc.start_line}-L${doc.end_line}`}`,
    // Chunks open with an embedding header and a dashed rule.
    code: (doc.chunk_text ?? "").split(/^-{40}\s*\n/m).pop().replace(/^\n+|\n+$/g, ""),
  };
}

/**
 * Splits what the model read into what the answer relies on, and the rest: one piece
 * per cited file, the one with most of the names the answer mentions. If the answer cites
 * nothing, the best match from each project.
 */
export function splitSources(answer, docs) {
  const best = new Map();
  // Names in backticks, without paths: `notify_customer`, `send_update()`.
  const mentioned = [...answer.matchAll(/`([\w.]+)(?:\([^`]*\))?`/g)].map((m) => m[1].split(".").pop());
  for (const doc of docs) {
    const { path, name } = describe(doc);
    if (!answer.includes(path)) continue;
    const score = mentioned.filter((word) => doc.chunk_text.includes(word)).length + (answer.includes(name.split(".").pop()) ? 0.5 : 0);
    if (!best.has(path) || score > best.get(path).score) best.set(path, { doc, score });
  }
  let used = [...best]
    .sort(([a], [b]) => answer.indexOf(a) - answer.indexOf(b))
    .map(([, { doc }]) => doc);
  if (!used.length) {
    used = Object.keys(REPOS).map((repo) => docs.find((d) => d.repo === repo)).filter(Boolean);
  }
  return { used, rest: docs.filter((doc) => !used.includes(doc)) };
}

const TOKENS =
  /("""[\s\S]*?(?:"""|$)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#[^\n]*)|\b(async|await|def|class|return|yield|from|import|with|as|if|elif|else|for|in|try|except|finally|raise|not|and|or|is|None|True|False|pass|lambda|assert)\b|(@[\w.]+)/g;

const TS_TOKENS =
  /("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)|(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|\b(async|await|function|return|import|export|from|const|let|if|else|for|of|in|new|try|catch|throw|type|interface|enum|as|null|undefined|true|false)\b|(@[\w./-]+)/g;

/** Light highlighting for Python and TypeScript. Everything is escaped, matched or not. */
export function highlight(code, language = "python") {
  let html = "";
  let end = 0;
  for (const m of code.matchAll(/^(ts|tsx|typescript|js|javascript|graphql)$/.test(language) ? TS_TOKENS : TOKENS)) {
    const kind = m[1] ? "s" : m[2] ? "c" : m[3] ? "k" : "d";
    html += `${esc(code.slice(end, m.index))}<span class="${kind}">${esc(m[0])}</span>`;
    end = m.index + m[0].length;
  }
  return html + esc(code.slice(end));
}

function inline(text, sources) {
  return text
    .split(/(`[^`]+`)/)
    .map((part, i) => {
      if (i % 2 === 0) {
        return esc(part)
          .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
          .replace(/\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g, '<a href="$2" rel="noopener">$1</a>');
      }
      const code = part.slice(1, -1);
      const index = sources.findIndex((d) => d.file_path === code || describe(d).path === code);
      if (index < 0) return `<code>${esc(code)}</code>`;
      const parts = code.split("/");
      // "index.tsx" says nothing without its folder.
      const label = parts.slice(/^(index\.(md|tsx?)|__init__\.py)$/.test(parts.at(-1)) ? -2 : -1).join("/");
      return `<a class="cite ${sources[index].repo}" href="#source-${index}" title="${esc(code)}">${esc(label)}</a>`;
    })
    .join("");
}

/** The small part of Markdown that answers use. */
export function renderMarkdown(markdown, sources) {
  const out = [];
  let paragraph = [];
  let list = null;
  let fence = null;
  const flush = () => {
    if (paragraph.length) out.push(`<p>${inline(paragraph.join(" "), sources)}</p>`);
    if (list) out.push(`<${list.tag}>${list.items.map((t) => `<li>${inline(t, sources)}</li>`).join("")}</${list.tag}>`);
    paragraph = [];
    list = null;
  };
  const closeFence = () => {
    out.push(`<pre tabindex="0"><code>${highlight(fence.lines.join("\n"), fence.language)}</code></pre>`);
    fence = null;
  };
  for (const line of markdown.trim().split("\n")) {
    if (/^\s*```/.test(line)) {
      if (fence) closeFence();
      else { flush(); fence = { language: line.trim().slice(3).toLowerCase(), lines: [] }; }
      continue;
    }
    if (fence) { fence.lines.push(line); continue; }
    const item = line.match(/^\s*(?:([-*])|\d+\.)\s+(.*)/);
    const heading = line.match(/^#{1,6}\s+(.*)/);
    if (item) {
      const tag = item[1] ? "ul" : "ol";
      if (list?.tag !== tag) { flush(); list = { tag, items: [] }; }
      list.items.push(item[2]);
    } else if (heading) {
      flush();
      out.push(`<h3>${inline(heading[1], sources)}</h3>`);
    } else if (!line.trim()) {
      if (paragraph.length) flush();
    } else if (list) {
      list.items[list.items.length - 1] += ` ${line.trim()}`;
    } else {
      paragraph.push(line.trim());
    }
  }
  if (fence) closeFence();
  flush();
  return out.join("");
}
