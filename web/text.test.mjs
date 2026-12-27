import assert from "node:assert/strict";
import { test } from "node:test";
import { describe, highlight, renderMarkdown, splitSources } from "./text.js";

const CLOSE = {
  repo: "saleor",
  file_path: "saleor/saleor/order/actions.py",
  symbol_name: "OrderCancel::perform",
  start_line: 158,
  end_line: 165,
  chunk_text: `File: x\nMethod: close\n${"-".repeat(40)}\n\nasync def close(self): ...`,
};
const doc = (file_path, symbol_name) => ({ ...CLOSE, repo: file_path.split("/")[0], file_path, symbol_name });

test("a source is described the way a reader needs it", () => {
  const source = describe(CLOSE);
  assert.equal(source.name, "OrderCancel.perform");
  assert.equal(source.path, "saleor/order/actions.py");
  assert.equal(source.code, "async def close(self): ...");
  assert.equal(source.url, "https://github.com/saleor/saleor/blob/30e96205b5ec2045a8f298aea62f831a296eecfe/saleor/order/actions.py#L158-L165");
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
  const html = renderMarkdown("Await it `saleor/saleor/order/actions.py`.", [CLOSE]);
  assert.match(html, /<a class="cite saleor" href="#source-0"[^>]*>actions\.py<\/a>/);
});

test("cited sources come in the order the answer names them, one per file", () => {
  const http = doc(CLOSE.file_path, "OrderCancel::check");
  const events = doc("saleor-dashboard/src/orders/Cancel.tsx", "CancelDialog");
  const unused = doc("saleor-dashboard/src/orders/List.tsx", "List");
  const answer = "See `saleor-dashboard/src/orders/Cancel.tsx`, then perform() in `saleor/saleor/order/actions.py`.";
  assert.deepEqual(splitSources(answer, [unused, http, CLOSE, events]), { used: [events, CLOSE], rest: [unused, http] });
});

test("an answer that names no file shows the best match from each project", () => {
  const [a, b] = [doc("saleor-dashboard/a.ts", "a"), doc("saleor-dashboard/b.ts", "b")];
  assert.deepEqual(splitSources("Nothing named.", [a, b, CLOSE]), { used: [a, CLOSE], rest: [b] });
});

test("a one-line match says line, not lines", () => {
  const doc = { repo: "saleor", file_path: "a.py", chunk_text: "x", start_line: 13, end_line: 13, symbol_name: "X", metadata: {} };
  assert.equal(describe(doc).lines, "line 13");
});

test("TypeScript is coloured by its own rules, and still escaped", () => {
  const html = highlight('const a = "<b>"; // note', "typescript");
  assert.equal(html, '<span class="k">const</span> a = <span class="s">&#34;&#60;b&#62;&#34;</span>; <span class="c">// note</span>');
  assert.match(renderMarkdown("```ts\n// hi\n```", []), /<span class="c">\/\/ hi<\/span>/);
});

test("the piece shown for a file is the one that has what the answer talks about", () => {
  const header = { ...doc("saleor/a.py", "Tracking"), chunk_text: "class Tracking: ..." };
  const method = { ...doc("saleor/a.py", "Tracking::run"), chunk_text: "if notify_customer: send_update()" };
  const answer = "`Tracking` checks `notify_customer`, then calls `send_update()` `saleor/a.py`.";
  assert.deepEqual(splitSources(answer, [header, method]).used, [method]);
});
