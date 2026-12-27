"""Static relevance hints for a single trusted native command on a scoped project.

Only direct imports in the opening block of a Python script, or of a regular
project package module run with ``-m`` from the project root, can link an
already edited sibling. This does not establish execution, resolved runtime imports or
test coverage. Read bounded untrusted source as UTF-8 data only. Never execute
or return it. The caller supplies trusted project, timing and edit metadata.
"""
from __future__ import annotations

import ast
import math
import os
import re
import stat
import sys
from importlib.machinery import all_suffixes
from pathlib import Path, PurePosixPath

__all__ = ["linked_edits"]

_MAX_COMMAND = 4096
_MAX_WORDS = 64
_MAX_DEPTH = 32
_MAX_SOURCE = 256 * 1024
_MAX_MODULE = 4 * 1024 * 1024
_MAX_INIT = 4096
_MAX_IMPORTS = 64
_MAX_ENTRIES = 4096
_INTERPRETER = re.compile(r"python(?:3(?:\.\d{1,2})?)?")

_ARG = re.compile(r"[A-Za-z0-9_.,:=/@+%-]{1,255}")
_FLAGS = frozenset({"-B", "-E", "-s", "-u"})
_COOKIE = re.compile(r"^[ \t]*#.*?coding[:=][ \t]*([-\w.]+)")
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
# Names that resolve before or regardless of the script directory: never a sibling link.
_PRELOADED = (frozenset(sys.builtin_module_names) | frozenset(getattr(sys, "stdlib_module_names", ()))
              | {"__main__", "__future__"})
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def linked_edits(root: Path, command: str, edited: tuple[str, ...], *, before: float) -> tuple[str, ...]:
    """The members of ``edited`` that the directly run script ``command`` imports as unambiguous sibling modules
    The returned strings are always a subset of the supplied prior project edits.
    """
    if (type(before) not in (float, int) or not 0 < before < 1e12 or not math.isfinite(before)
            or not isinstance(root, Path) or not root.is_absolute()
            or not isinstance(edited, tuple) or not 0 < len(edited) <= 8):
        return ()
    run = _script(command)
    if run is None:
        return ()
    script, package = run
    wanted: dict[tuple[str, ...], list[str]] = {}
    for item in edited[:_MAX_ENTRIES]:
        parts = _relative(item) if isinstance(item, str) else None
        if parts:
            wanted.setdefault(parts, []).append(item)
    folder, name = script[:-1], script[-1]
    if not any(p[:-1] == folder for p in wanted):
        return ()
    try:
        if root.resolve(strict=True) != root:
            return ()
        root_fd = os.open(os.fspath(root), _DIR_FLAGS)
    except (OSError, RuntimeError, ValueError):
        return ()
    try:
        dir_fd = _descend(root_fd, folder) if package is None else _package(root_fd, package, before)
        if dir_fd is None:
            return ()
        try:
            targets = {p[-1] for p in wanted if p[:-1] == folder and (p[-1] != name or package is not None)}
            linked = _linked(dir_fd, name, before, targets, package)
        finally:
            os.close(dir_fd)
    except OSError:
        return ()
    finally:
        os.close(root_fd)
    hits = {folder + (module + ".py",) for module in linked}
    return tuple(dict.fromkeys(i for p, items in wanted.items() if p in hits for i in items))


def _script(command: object) -> tuple[tuple[str, ...], tuple[str, ...] | None] | None:
    """Project-relative parts of the file a plain ``python [flags] script.py [args]`` command runs (package None),
    or of ``<parts>.py`` for ``python [flags] -m <dotted.module> [args]`` run from the root (package: its parts)."""
    if not isinstance(command, str) or len(command) > _MAX_COMMAND or not command.isprintable():
        return None
    words = command.split()
    if (not 2 <= len(words) <= _MAX_WORDS or not _INTERPRETER.fullmatch(words[0])
            or any(not _ARG.fullmatch(w) or w.startswith("/") or ".." in w.split("/") for w in words)):
        return None
    for index, word in enumerate(words[1:], 1):
        if word == "-m":
            module = words[index + 1].split(".") if index + 1 < len(words) else []
            if (not 0 < len(module) <= _MAX_DEPTH or not all(_MODULE.fullmatch(p) for p in module)
                    or module[0] in _PRELOADED):
                return None
            return (*module[:-1], module[-1] + ".py"), tuple(module[:-1])
        if word.startswith("-"):
            if word not in _FLAGS:
                return None
            continue
        parts = _relative(word) if word.endswith(".py") else None
        return (parts, None) if parts else None
    return None


def _relative(text: str) -> tuple[str, ...] | None:
    """Normal parts of a plain relative POSIX path, or None (absolute, traversal, empty or too deep)."""
    if not text or "\x00" in text or "\\" in text:
        return None
    path = PurePosixPath(text)
    parts = path.parts
    if (path.is_absolute() or not parts or len(parts) > _MAX_DEPTH
            or any(p.casefold() in ("", ".", "..", ".git", ".codex") or len(p) > 255 for p in parts)):
        return None
    return parts


def _descend(root_fd: int, parts: tuple[str, ...]) -> int | None:
    """A directory descriptor for ``parts`` below ``root_fd``, opened one component at a time without links."""
    fd = os.dup(root_fd)
    for part in parts:
        try:
            child = os.open(part, _DIR_FLAGS, dir_fd=fd)
        except OSError:
            os.close(fd)
            return None
        try:
            os.stat(".git", dir_fd=child, follow_symlinks=False)
        except FileNotFoundError:
            pass
        except OSError:
            os.close(child)
            os.close(fd)
            return None
        else:
            os.close(child)
            os.close(fd)
            return None
        os.close(fd)
        fd = child
    return fd


def _regular(dir_fd: int, name: str, before: float, limit: int, *, read: bool) -> bytes | None:
    """Screen before opening and recheck the same file descriptor after any read."""
    try:
        prior = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if not _private(prior, before, limit):
            return None
        fd = os.open(name, _FILE_FLAGS, dir_fd=dir_fd)
    except OSError:
        return None
    try:
        first = os.fstat(fd)
        if not os.path.samestat(prior, first) or not _private(first, before, limit):
            return None
        if not read:
            return b""
        chunks, size = [], 0
        while size <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        last = os.fstat(fd)
        if size > limit or size != first.st_size or (last.st_mtime_ns, last.st_ctime_ns, last.st_size) != (
                first.st_mtime_ns, first.st_ctime_ns, first.st_size):
            return None
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)


def _private(info: os.stat_result, before: float, limit: int) -> bool:
    # DrvFS may project 0777 for ordinary files. Never treat these data as trusted code.
    return (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
            and info.st_size <= limit and max(info.st_mtime, info.st_ctime) <= before)


def _package(root_fd: int, package: tuple[str, ...], before: float) -> int | None:
    """A descriptor for a regular package chain below the root: at each level the exact name is its only loader
    and holds a screened ``__init__.py``. A namespace portion or a shadowing module could resolve elsewhere."""
    fd = os.dup(root_fd)
    for part in package:
        entries = _entries(fd)
        child = _descend(fd, (part,)) if entries is not None and _loaders(entries, part) == {part} else None
        os.close(fd)
        if child is None:
            return None
        if _regular(child, "__init__.py", before, _MAX_MODULE, read=False) is None:
            os.close(child)
            return None
        fd = child
    return fd


def _loaders(entries: set[str], module: str) -> set[str]:
    folded, suffixes = module.casefold(), [s.casefold() for s in all_suffixes()]
    return {e for e in entries if e.casefold() == folded or any(e.casefold() == folded + s for s in suffixes)}


def _linked(dir_fd: int, script: str, before: float, targets: set[str],
            package: tuple[str, ...] | None = None) -> set[str]:
    """Sibling module names imported unconditionally at the top of the script that resolve to exactly one
    eligible ``<name>.py`` in the script's directory. For ``-m`` (package not None) the run module itself
    counts as well; a sibling counts only when the module imports it by name, never by sharing the package."""
    source = _regular(dir_fd, script, before, _MAX_SOURCE, read=True)
    if source is None:
        return set()
    try:
        text = source.decode("utf-8-sig")
        if any(_COOKIE.match(line) for line in text.split("\n", 2)[:2]):
            return set()  # Do not look up encodings specified by project code.
        tree = ast.parse(text, filename="<check>")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()
    if not package:  # A script, or a top-level module whose sys.path[0] is this same directory.
        modules = _imports(tree)
    else:  # ``from pkg import x`` names submodule x only when __init__.py binds nothing that could shadow it.
        modules, bare = _package_imports(tree, package)
        bare = [m for m in bare if m + ".py" in targets and m not in modules]
        if bare and _inert(dir_fd, before, _MAX_SOURCE - len(source)):
            modules.extend(bare)
    if package is not None:
        modules = [script[:-3], *modules]
    modules = [m for m in dict.fromkeys(modules) if m + ".py" in targets]
    if not modules:
        return set()
    entries = _entries(dir_fd)
    if entries is None or (package is not None and _loaders(entries, script[:-3]) != {script}):
        return set()
    found = set()
    for module in modules:
        if _loaders(entries, module) == {module + ".py"} and _regular(dir_fd, module + ".py", before, _MAX_MODULE,
                                                                     read=False) is not None:
            found.add(module)
    return found


def _package_imports(tree: ast.Module, package: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Submodules of ``package`` named by the leading run of imports of a module run with ``-m``:
    ``import pkg.x``, ``from pkg.x import y``, ``from .x import y``; separately, the bare names of
    ``from pkg import x`` and ``from . import x``, which are submodules only if the package binds nothing else.
    Dunder names are always module attributes. Scanning stops at the first other statement."""
    names: list[str] = []
    bare: list[str] = []
    depth = len(package)
    for index, node in enumerate(tree.body):
        if index == 0 and _docstring(node):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if len(parts) > depth and parts[:depth] == package:
                    names.append(parts[depth])
        elif isinstance(node, ast.ImportFrom) and node.level <= 1:
            base = tuple(node.module.split(".")) if node.module else ()
            full = package + base if node.level else base
            if len(full) > depth and full[:depth] == package:
                names.append(full[depth])
            elif full == package:
                bare.extend(alias.name for alias in node.names)
        else:
            break
        if len(names) + len(bare) > _MAX_IMPORTS:
            return [], []
    return ([n for n in dict.fromkeys(names) if _MODULE.fullmatch(n)],
            [n for n in dict.fromkeys(bare) if _MODULE.fullmatch(n) and not (n.startswith("__") and n.endswith("__"))])


def _inert(dir_fd: int, before: float, budget: int) -> bool:
    """Whether the package ``__init__.py`` is statically inert: empty, comments or a single docstring only.
    Read once through the same screening, within ``_MAX_INIT`` and what remains of the source budget."""
    source = _regular(dir_fd, "__init__.py", before, max(0, min(_MAX_INIT, budget)), read=True)
    if source is None:
        return False
    try:
        text = source.decode("utf-8-sig")
        if any(_COOKIE.match(line) for line in text.split("\n", 2)[:2]):
            return False
        body = ast.parse(text, filename="<init>").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return not body or (len(body) == 1 and _docstring(body[0]))


def _docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _imports(tree: ast.Module) -> list[str]:
    """Plain top-level module names from the leading run of import statements (after an optional docstring).
    Scanning stops at the first other statement; relative imports stop it as well (they fail in a script)."""
    names: list[str] = []
    for index, node in enumerate(tree.body):
        if (index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            continue
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names.append(node.module)
        else:
            break
        if len(names) > _MAX_IMPORTS:
            return []
    return [n for n in dict.fromkeys(names) if _MODULE.fullmatch(n) and n not in _PRELOADED]


def _entries(dir_fd: int) -> set[str] | None:
    """Names in the script directory, or None when unreadable or above the bound."""
    names = set()
    try:
        with os.scandir(dir_fd) as listing:
            for entry in listing:
                names.add(entry.name)
                if len(names) > _MAX_ENTRIES:
                    return None
    except OSError:
        return None
    return names
