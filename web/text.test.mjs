import assert from "node:assert/strict";
import { test } from "node:test";
import { describe, renderMarkdown, splitSources } from "./text.js";

const CLOSE = {
  repo: "qdrant-client",
  file_path: "qdrant-client/qdrant_client/async_qdrant_client.py",
  symbol_name: "AsyncQdrantClient::close",
  start_line: 158,
  end_line: 165,
  chunk_text: `File: x\nMethod: close\n${"-".repeat(40)}\n\nasync def close(self): ...`,
};
const doc = (file_path, symbol_name) => ({ ...CLOSE, repo: file_path.split("/")[0], file_path, symbol_name });

test("a source is described the way a reader needs it", () => {
  const source = describe(CLOSE);
  assert.equal(source.name, "AsyncQdrantClient.close");
  assert.equal(source.path, "qdrant_client/async_qdrant_client.py");
  assert.equal(source.code, "async def close(self): ...");
  assert.equal(source.url, "https://github.com/qdrant/qdrant-client/blob/HEAD/qdrant_client/async_qdrant_client.py");
  assert.equal(describe(doc("fastapi/a.md", "`shutdown` event { #shutdown-event }")).name, "shutdown event");
});

test("HTML in an answer is shown as text, never run", () => {
  const evil = '<img src=x onerror=alert(1)> `<b>` **<i>**\n```html\n<script>x</script>\n```\n[a](javascript:alert(1))';
  const html = renderMarkdown(evil, []);
  assert.doesNotMatch(html, /<(img|script|i>|b>)/);
  assert.doesNotMatch(html, /href="javascript/);
});

test("paragraphs, lists, bold, code and links render", () => {
  const html = renderMarkdown("Use **this**\nnow.\n\n- one `x`\n- two\n\n1. first\n\n```python\n# hi\nx = 1\n```\n[docs](https://a.b)", []);
  assert.match(html, /<p>Use <strong>this<\/strong> now\.<\/p>/);
  assert.match(html, /<ul><li>one <code>x<\/code><\/li><li>two<\/li><\/ul>/);
  assert.match(html, /<ol><li>first<\/li><\/ol>/);
  assert.match(html, /<pre[^>]*><code>.*hi.*\nx = 1<\/code><\/pre>/);
  assert.match(html, /<a href="https:\/\/a\.b"/);
});

test("an unfinished code block still renders", () => {
  assert.match(renderMarkdown("```python\nx = 1", []), /<pre[^>]*><code>x = 1/);
});

test("a cited file becomes a link to its source card", () => {
  const html = renderMarkdown("Await it `qdrant-client/qdrant_client/async_qdrant_client.py`.", [CLOSE]);
  assert.match(html, /<a class="cite qdrant-client" href="#source-0"[^>]*>async_qdrant_client\.py<\/a>/);
});

test("cited sources come in the order the answer names them, one per file", () => {
  const http = doc(CLOSE.file_path, "AsyncQdrantClient::http");
  const events = doc("fastapi/docs/events.md", "Lifespan");
  const unused = doc("fastapi/docs/testing.md", "Testing");
  const answer = "See `fastapi/docs/events.md`, then close() in `qdrant-client/qdrant_client/async_qdrant_client.py`.";
  assert.deepEqual(splitSources(answer, [unused, http, CLOSE, events]), { used: [events, CLOSE], rest: [unused, http] });
});

test("an answer that names no file shows the best match from each project", () => {
  const [a, b] = [doc("fastapi/a.py", "a"), doc("fastapi/b.py", "b")];
  assert.deepEqual(splitSources("Nothing named.", [a, b, CLOSE]), { used: [a, CLOSE], rest: [b] });
});

test("a one-line match says line, not lines", () => {
  const doc = { repo: "qdrant-client", file_path: "a.py", chunk_text: "x", start_line: 13, end_line: 13, symbol_name: "X", metadata: {} };
  assert.equal(describe(doc).lines, "line 13");
});
