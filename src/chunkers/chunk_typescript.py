"""Splits TypeScript and TSX into named chunks: one per top-level declaration, long ones split by statement."""
import hashlib
from pathlib import Path

import tiktoken
import tree_sitter_typescript
from tree_sitter import Language, Parser

from src.chunkers.operations import used_operations

LANGUAGES = {
    ".ts": Language(tree_sitter_typescript.language_typescript()),
    ".tsx": Language(tree_sitter_typescript.language_tsx()),
}


class TypeScriptChunker:
    def __init__(self, operations: dict[str, list[str]] | None = None, max_tokens: int = 512):
        self.operations = operations or {}
        self.max_tokens = max_tokens
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def chunk_file(self, file_path: str, state_manager=None) -> list[dict]:
        path = Path(file_path)
        source = path.read_bytes().decode("utf-8", errors="replace")
        lines = source.splitlines()
        parts = path.parts
        shown = "/".join(parts[len(parts) - parts[::-1].index("data") :]) if "data" in parts else path.name
        tree = Parser(LANGUAGES[path.suffix]).parse(source.encode("utf-8"))

        chunks = []
        for name, kind, node in self._declarations(tree.root_node):
            for index, (start, end) in enumerate(self._split(node, lines)):
                body = "\n".join(lines[start : end + 1])
                if not body.strip():
                    continue
                operations = used_operations(body, self.operations)
                header = f"File: {shown}\n{kind}: {name}\n"
                if operations:
                    header += f"Backend operations: {', '.join(operations)}\n"
                chunks.append(self._chunk(path, shown, name, kind, index, start, end, header + "-" * 40 + "\n\n" + body, operations))
        return chunks

    def _chunk(self, path, shown, name, kind, index, start, end, text, operations):
        repo = shown.split("/")[0]
        return {
            "text": text,
            "metadata": {
                "repo_name": repo,
                "file_path": shown,
                "filename": path.name,
                "module_name": path.stem,
                "language": "typescript",
                "extension": path.suffix,
                "chunking_strategy": "TreeSitter",
                "chunk_type": kind.lower(),
                "name": name,
                "symbol_path": f"{shown}::{name}@{start + 1}",
                "chunk_index": index,
                "chunk_id": hashlib.sha256(f"{shown}:{start}:{text}".encode()).hexdigest(),
                "chunk_start_line": start + 1,
                "chunk_end_line": end + 1,
                "token_count": len(self.tokenizer.encode(text, disallowed_special=())),
                "operations": operations,
            },
        }

    @staticmethod
    def _declarations(root):
        for node in root.named_children:
            if node.type in {"import_statement", "comment", "empty_statement"}:
                continue
            inner = node.child_by_field_name("declaration") or node if node.type == "export_statement" else node
            named = next((c for c in inner.named_children if c.type == "variable_declarator"), inner)
            name = named.child_by_field_name("name")
            kind = inner.type.removesuffix("_declaration").removesuffix("_statement")
            kind = {"lexical": "Constant", "type_alias": "Type"}.get(kind, kind.capitalize())
            yield (name.text.decode() if name else "module"), kind, node

    def _split(self, node, lines) -> list[tuple[int, int]]:
        """Line ranges of at most max_tokens, cut between statements where possible."""
        start, end = node.start_point[0], node.end_point[0]
        if self._size(lines, start, end) <= self.max_tokens or start == end:
            return [(start, end)]
        cuts = sorted({c.start_point[0] for c in self._breaks(node, lines) if start < c.start_point[0] <= end})
        pieces, begin = [], start
        for this, following in zip(cuts, [*cuts[1:], end + 1]):
            if self._size(lines, begin, following - 1) > self.max_tokens and this > begin:
                pieces.append((begin, this - 1))
                begin = this
        return [*pieces, (begin, end)]

    def _breaks(self, node, lines):
        """Places to cut: every child, and the children of any child that is itself too long."""
        for child in node.named_children:
            yield child
            if self._size(lines, child.start_point[0], child.end_point[0]) > self.max_tokens:
                yield from self._breaks(child, lines)

    def _size(self, lines, start, end) -> int:
        return len(self.tokenizer.encode("\n".join(lines[start : end + 1]), disallowed_special=()))
