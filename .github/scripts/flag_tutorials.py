"""Flag PyleoTutorials notebooks that may be affected by a Pyleoclim change.

Compares two commits of Pyleoclim_util and lists the public functions, methods
and classes whose code changed (docstring-only edits are ignored), plus string
literals that were removed, e.g. a log key such as 'previous_trend'. It then
searches the code cells of the tutorial notebooks for them and writes a markdown
report. Nothing is executed: the Pyleoclim code is only parsed with ast.

Usage:
    python flag_tutorials.py --old SHA --new SHA --notebooks DIR [--pr URL] [--out FILE]

Writes the report to --out (or stdout) and exits 0. If no notebook matches,
nothing is written.
"""

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path

SRC = "pyleoclim"
SKIP = ("pyleoclim/tests/",)
MAX_LINES = 3  # matching lines shown per notebook and name


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def changed_lines(old, new):
    """{path: (removed line numbers in old, added line numbers in new)}"""
    diff = git("diff", "--unified=0", "--no-renames", old, new, "--", SRC)
    out, path = {}, None
    for line in diff.splitlines():
        if line.startswith("--- "):
            path = line[6:] if line != "--- /dev/null" else None  # a/<path>
        elif line.startswith("+++ ") and line != "+++ /dev/null":
            path = line[6:]  # b/<path>; for a deleted file, keep the old path
        elif line.startswith("@@") and path:
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            o, on, n, nn = int(m[1]), int(m[2] or 1), int(m[3]), int(m[4] or 1)
            rem, add = out.setdefault(path, (set(), set()))
            rem.update(range(o, o + on))
            add.update(range(n, n + nn))
    return {p: v for p, v in out.items() if p.endswith(".py") and not p.startswith(SKIP)}


def read(commit, path):
    try:
        return git("show", f"{commit}:{path}")
    except subprocess.CalledProcessError:
        return ""  # file added or deleted


def functions(source):
    """[(public name, node, docstring line range)] for every function in source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [], None
    found = []

    def visit(node, cls=None):
        # functions nested in a function are part of it, so they are not visited
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = cls if child.name == "__init__" and cls else child.name
                doc = range(0)
                if (child.body and isinstance(child.body[0], ast.Expr)
                        and isinstance(child.body[0].value, ast.Constant)
                        and isinstance(child.body[0].value.value, str)):
                    doc = range(child.body[0].lineno, child.body[0].end_lineno + 1)
                found.append((name, child, doc))
    visit(tree)
    return found, tree


def touched(source, lines):
    """Names of functions in source with a changed line outside their docstring."""
    funcs, tree = functions(source)
    names = set()
    for name, node, doc in funcs:
        body = set(range(node.lineno, node.end_lineno + 1)) - set(doc)
        # decorators count as part of the function
        for d in node.decorator_list:
            body |= set(range(d.lineno, d.end_lineno + 1))
        if body & lines:
            names.add(name)
    # a changed private helper flags the public functions of the file that call it
    private = {n for n in names if n.startswith("_")}
    if private:
        for name, node, _ in funcs:
            used = {getattr(x, "id", getattr(x, "attr", None)) for x in ast.walk(node)}
            if used & private:
                names.add(name)
    return {n for n in names if not n.startswith("_")}


STRING = re.compile(r"""(['"])([A-Za-z_][A-Za-z0-9_]{3,})\1""")


def removed_strings(old_src, new_src, removed):
    """Identifier-like string literals on removed lines that no longer appear at all."""
    old_lines = old_src.splitlines()
    gone = set()
    for i in removed:
        if 0 < i <= len(old_lines):
            for _, s in STRING.findall(old_lines[i - 1]):
                if s not in new_src:
                    gone.add(s)
    return gone


def patterns(names, keys):
    pats = {}
    for n in names:
        # method call or attribute (.detrend), or a call of a class or function (Series()
        pats[n] = re.compile(rf"\.{re.escape(n)}\b|\b{re.escape(n)}\(")
    for k in keys:
        pats[f"'{k}'"] = re.compile(rf"""['"]{re.escape(k)}['"]""")
    return pats


def search(notebooks, pats):
    """{notebook: {name: [(cell index, line)]}}"""
    hits = {}
    for nb in sorted(Path(notebooks).rglob("*.ipynb")):
        if ".ipynb_checkpoints" in nb.parts:
            continue
        try:
            cells = json.loads(nb.read_text())["cells"]
        except (ValueError, KeyError):
            continue
        for i, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            for line in "".join(cell.get("source", "")).splitlines():
                for name, pat in pats.items():
                    if pat.search(line):
                        hits.setdefault(nb.relative_to(notebooks).as_posix(), {}) \
                            .setdefault(name, []).append((i, line.strip()))
    return hits


def report(hits, names, keys, pr):
    src = f"Pyleoclim change {pr}" if pr else "A Pyleoclim change"
    out = [
        f"{src} touches code used in the tutorials. This is an automatic, text-based check: "
        "it does not run the notebooks, so some of the cells below may be unaffected. "
        "Please check them against the change.\n",
    ]
    if names:
        out.append("**Changed:** " + ", ".join(f"`{n}`" for n in sorted(names)))
    if keys:
        out.append("**Removed string literals:** " + ", ".join(f"`'{k}'`" for k in sorted(keys)))
    out.append("")
    for nb, by_name in hits.items():
        out.append(f"### `{nb}`")
        for name, found in sorted(by_name.items()):
            cells = sorted({i for i, _ in found})
            out.append(f"- `{name}` in cell{'s' if len(cells) > 1 else ''} "
                       + ", ".join(map(str, cells)))
            for i, line in found[:MAX_LINES]:
                out.append(f"  - cell {i}: `{line.replace('`', '')}`")
            if len(found) > MAX_LINES:
                out.append(f"  - ... and {len(found) - MAX_LINES} more")
        out.append("")
    out.append("_Cell numbers count from 0, code and markdown cells alike._")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--notebooks", required=True)
    ap.add_argument("--pr", default="")
    ap.add_argument("--out")
    a = ap.parse_args()

    names, keys = set(), set()
    for path, (rem, add) in changed_lines(a.old, a.new).items():
        old_src, new_src = read(a.old, path), read(a.new, path)
        names |= touched(new_src, add) | touched(old_src, rem)
        keys |= removed_strings(old_src, new_src, rem)

    hits = search(a.notebooks, patterns(names, keys))
    if not hits:
        print(f"No tutorial cells use {sorted(names) + sorted(keys) or 'the changed code'}.")
        return
    body = report(hits, names, keys, a.pr)
    if a.out:
        Path(a.out).write_text(body)
        print(f"{len(hits)} notebook(s) flagged; report in {a.out}")
    else:
        print(body)


if __name__ == "__main__":
    main()
