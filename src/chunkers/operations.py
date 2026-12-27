"""The GraphQL operations that join a dashboard to its backend.

The dashboard names an operation once (`mutation OrderCancel { orderCancel(...) }`) and components call
the hook generated from it (`useOrderCancelMutation`). The backend maps the same field to a class
(`order_cancel = OrderCancel.Field()`).
"""
import ast
import re
from pathlib import Path

DOCUMENT = re.compile(r"gql(?:\(\s*)?(?:/\*.*?\*/\s*)?`(.*?)`", re.S)
OPERATION = re.compile(r"\b(?:query|mutation|subscription)\s+(\w+)")
HOOK = re.compile(r"\buse([A-Z]\w*?)(?:Lazy)?(?:Mutation|Query)\b(?!\s*[,}])")
SKIPPED = {"node_modules", "__tests__", "tests"}


def fields(document: str) -> dict[str, list[str]]:
    """Operation name -> the backend fields it asks for."""
    found = {}
    for match in OPERATION.finditer(document):
        braces = parens = 0
        top = ""
        for char in document[match.end() :]:
            if char in "()":
                parens += 1 if char == "(" else -1
            elif parens == 0 and char == "{":
                braces += 1
                top += " "
            elif parens == 0 and char == "}":
                braces -= 1
                top += " "
                if braces == 0:
                    break
            elif parens == 0 and braces == 1:
                top += char
        names = re.sub(r"\w+\s*:\s*|@\w+|\.\.\.\s*\w+|#.*", " ", top).split()
        found[match[1]] = list(dict.fromkeys(names))
    return found


def dashboard_operations(root) -> dict[str, list[str]]:
    found = {}
    for path in sorted(Path(root).rglob("*.ts*")):
        if path.suffix in {".ts", ".tsx"} and ".generated." not in path.name and not SKIPPED & set(path.parts):
            for document in DOCUMENT.findall(path.read_text(encoding="utf-8", errors="replace")):
                found.update(fields(document))
    return found


def used_operations(source: str, known: dict[str, list[str]]) -> list[str]:
    """Backend fields a piece of dashboard code sends, through hooks or its own documents."""
    names = [n for hook in HOOK.findall(source) for n in known.get(hook, [])]
    names += [n for document in DOCUMENT.findall(source) for group in fields(document).values() for n in group]
    return list(dict.fromkeys(names))


def backend_operations(root) -> dict[str, list[str]]:
    """Class name -> the fields it handles, from `field = Class.Field()` in the schema files."""
    found: dict[str, list[str]] = {}
    for path in sorted(Path(root).rglob("schema.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
                continue
            call, target = node.value.func, node.targets[0]
            if isinstance(call, ast.Attribute) and call.attr == "Field" and isinstance(target, ast.Name):
                owner = call.value.attr if isinstance(call.value, ast.Attribute) else getattr(call.value, "id", None)
                if owner and owner != "graphene":
                    first, *rest = target.id.split("_")
                    found.setdefault(owner, []).append(first + "".join(part.title() for part in rest))
    return found
