"""``parsanol.langs`` — the language-pack runtime door.

A *language pack* is the indexed distribution of the parsanol grammar
registry (parsanol/grammars, built by ``tools/pack/build_pack.py``): one
directory holding ``index.json`` plus one packed artifact (``.pargc``,
format v2 / PARGBIN1) per language and per deep grammar.  This module
locates a pack, reads its index, and opens the right artifact for a
language name, an alias, or a file path::

    import parsanol
    art = parsanol.langs.open("python")           # primary artifact
    art = parsanol.langs.open_for_path("foo.py")  # .py -> python
    for lang in parsanol.langs.available():       # the 733 languages
        print(lang["id"], lang["tier"], lang["primary"]["path"])
    art.parse("x = 1\\n")

Pack location: an explicit ``pack=`` argument (the pack directory or its
``index.json``), else the ``PARSANOL_LANGPACK`` environment variable.
There is no implicit search of the filesystem.

Selection (documented in the pack's README):

* ``tier="auto"`` (the default) opens the language's *primary* artifact:
  a hand-written deep flavor when the language has one, else the
  highest-evidence deep ANTLR unit in the closure, else the lite
  tokenizer (a closure gap).
* ``tier="lite"`` opens the Semalume lite tokenizer (the highlighting
  tier; present for all 733 languages).
* ``tier="deep"`` requires a deep grammar (raises ``LangPackError`` for a
  closure gap).
* ``unit=<id>`` opens one specific deep unit of the language (e.g.
  ``open("python", unit="python_python3")``).

The packed bytes are verified against the index's ``sha256`` before the
engine loads them; a tampered file raises ``ArtifactIntegrityError``.
"""

from __future__ import annotations

import builtins
import fnmatch
import hashlib
import json
import os

from .artifact import PargArtifact
from ._ffi import ParsanolError

PACK_KIND = "parsanol.language-pack"
PACK_SCHEMA_MAJOR = 1
PACK_ENV = "PARSANOL_LANGPACK"
PACKED_MAGIC = b"PARGBIN1"


class LangPackError(Exception):
    """Base error of the language-pack door."""


class NoPackError(LangPackError):
    """No pack was given and ``PARSANOL_LANGPACK`` is unset."""


class UnknownLanguageError(LangPackError, KeyError):
    """No language (name or alias) in the index matches."""


class UnknownPathError(LangPackError, KeyError):
    """No language in the index claims the path's filename or extension."""


class ArtifactIntegrityError(LangPackError):
    """A packed artifact's bytes do not match the index checksum."""


def _resolve_index_path(pack=None) -> str:
    if pack is None:
        pack = os.environ.get(PACK_ENV)
        if not pack:
            raise NoPackError(
                "no language pack: pass pack=... or set "
                f"{PACK_ENV} to the pack directory built by "
                "parsanol/grammars tools/pack/build_pack.py"
            )
    path = os.fspath(pack)
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if os.path.isdir(path):
        return os.path.join(path, "index.json")
    return path


# Parsed indexes, keyed by (resolved path, mtime_ns, size): a pack is a
# read-only directory, and re-reading a ~1 MB index on every open() call
# would dominate the load leg.
_INDEX_CACHE: dict = {}


def _load_index(index_path: str) -> dict:
    try:
        stat = os.stat(index_path)
    except OSError as exc:
        raise NoPackError(f"no language pack index at {index_path}: {exc}") from exc
    key = (index_path, stat.st_mtime_ns, stat.st_size)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    with builtins.open(index_path, "rb") as handle:
        data = handle.read()
    try:
        index = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise LangPackError(f"{index_path}: not a JSON index: {exc}") from exc
    if not isinstance(index, dict) or index.get("kind") != PACK_KIND:
        raise LangPackError(
            f"{index_path}: not a parsanol language pack index "
            f"(kind {index.get('kind') if isinstance(index, dict) else None!r})"
        )
    version = str(index.get("schema_version", ""))
    major = version.split(".")[0]
    if not major.isdecimal() or int(major) != PACK_SCHEMA_MAJOR:
        raise LangPackError(
            f"{index_path}: unsupported pack schema_version {version!r} "
            f"(this runtime supports {PACK_SCHEMA_MAJOR}.x.y)"
        )
    index["_root"] = os.path.dirname(index_path)
    _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = index
    return index


def _basename(path) -> str:
    name = os.fspath(path)
    if isinstance(name, bytes):
        name = os.fsdecode(name)
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def _extension(basename: str) -> str | None:
    if "." not in basename:
        return None
    ext = basename.rsplit(".", 1)[-1].lower()
    return ext or None


class LanguagePack:
    """One language pack directory, read through its index."""

    def __init__(self, pack=None):
        self.index_path = _resolve_index_path(pack)
        self.index = _load_index(self.index_path)
        self.root = self.index["_root"]
        self._languages = self.index.get("languages") or []
        self._by_id = {lang["id"]: lang for lang in self._languages}
        self._aliases: dict = {}
        for lang in self._languages:
            for alias in lang.get("aliases") or ():
                self._aliases.setdefault(alias, []).append(lang)
        self._extension_index = self.index.get("extension_index") or {}
        self._filename_index = self.index.get("filename_index") or {}
        self._units = {unit["id"]: unit for unit in (self.index.get("units") or ())}
        # The manifest glob patterns (anything with a wildcard or class),
        # kept flat so candidates_for_path does not rescan every language.
        self._globs = [
            (lang["id"], pattern)
            for lang in self._languages
            for pattern in (lang.get("filenames") or ())
            if any(ch in pattern for ch in "*?[")
        ]

    # -- listing ---------------------------------------------------------

    def available(self) -> list:
        """Every language in the pack, as the index's language records."""
        return list(self._languages)

    def names(self) -> list:
        """The sorted language ids."""
        return sorted(self._by_id)

    def get(self, name: str) -> dict:
        """The language record for an id or alias."""
        lang = self._by_id.get(name)
        if lang is not None:
            return lang
        matches = self._aliases.get(name)
        if matches:
            # An alias shared by several languages resolves like a lookup:
            # deep language, canonical over `_pygments`, then id.
            return sorted(
                matches,
                key=lambda item: (
                    0 if item["tier"] == "deep" else 1,
                    1 if item["id"].endswith("_pygments") else 0,
                    item["id"],
                ),
            )[0]
        raise UnknownLanguageError(
            f"unknown language {name!r}; {len(self._by_id)} languages in the pack "
            f"(e.g. {', '.join(self.names()[:5])}, ...)"
        )

    def candidates_for_path(self, path) -> list:
        """Language ids claiming a path, most preferred first.

        The lookup order: an exact filename literal (``Makefile``), then
        the lowercased extension (``foo.py`` -> ``py``), then the
        manifest's filename globs (``*.d.ts``, ``*.php[345]``,
        ``*Spec.hs``).  Within one tier the index's preference order
        applies: a deep language over a gap language, the canonical
        language over a ``_pygments`` port, then the id.
        """
        base = _basename(path)
        candidates = []
        seen = set()

        def add(ids):
            for lang_id in ids:
                if lang_id not in seen and lang_id in self._by_id:
                    seen.add(lang_id)
                    candidates.append(lang_id)

        add(self._filename_index.get(base, ()))
        ext = _extension(base)
        if ext is not None:
            add(self._extension_index.get(ext, ()))
            add(self._extension_index.get(base.lower(), ()))
        for lang_id, pattern in self._globs:
            if fnmatch.fnmatchcase(base, pattern):
                add([lang_id])
        return candidates

    def resolve_path(self, path) -> str:
        """The preferred language id for a file path."""
        candidates = self.candidates_for_path(path)
        if not candidates:
            raise UnknownPathError(
                f"no language claims {_basename(path)!r} (by filename, extension, "
                "or glob pattern)"
            )
        return candidates[0]

    # -- artifact selection ----------------------------------------------

    def artifact_info(self, name: str, *, tier: str = "auto",
                      unit: str | None = None) -> dict:
        """The index record of the artifact ``open(name, ...)`` loads."""
        lang = self.get(name)
        if unit is not None:
            for entry in lang.get("deep") or ():
                if entry.get("unit") == unit or entry.get("artifact") == unit:
                    return {
                        "artifact": entry["artifact"],
                        "tier": "deep",
                        "path": entry["path"],
                        "sha256": entry["sha256"],
                        "language": lang["id"],
                    }
            if lang.get("flavor") and unit == lang["flavor"].get("artifact"):
                return dict(lang["flavor"], language=lang["id"])
            available = [entry["unit"] for entry in lang.get("deep") or ()]
            if lang.get("flavor"):
                available.append(lang["flavor"]["artifact"])
            raise LangPackError(
                f"{lang['id']} has no deep unit {unit!r}; available: "
                f"{', '.join(available) or 'none (closure gap)'}"
            )
        if tier == "auto":
            return dict(lang["primary"], language=lang["id"])
        if tier == "lite":
            return dict(lang["lite"], language=lang["id"])
        if tier == "flavor":
            if lang.get("flavor") is None:
                raise LangPackError(f"{lang['id']} has no hand-written flavor artifact")
            return dict(lang["flavor"], language=lang["id"])
        if tier == "deep":
            primary = lang["primary"]
            if primary.get("tier") == "lite":
                reason = (lang.get("closure") or {}).get("reason")
                raise LangPackError(
                    f"{lang['id']} is a closure gap: no deep grammar in the pack"
                    + (f" ({reason})" if reason else "")
                )
            return dict(primary, language=lang["id"])
        raise ValueError("tier must be one of 'auto', 'lite', 'deep', 'flavor'")

    def load(self, info: dict) -> PargArtifact:
        """Load the packed artifact an index record names."""
        rel = info["path"]
        if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            raise LangPackError(f"refusing artifact path outside the pack: {rel!r}")
        path = os.path.join(self.root, *rel.split("/"))
        try:
            with builtins.open(path, "rb") as handle:
                data = handle.read()
        except OSError as exc:
            raise LangPackError(
                f"pack artifact {rel} is missing from {self.root}: {exc} "
                "(rebuild the pack with tools/pack/build_pack.py)"
            ) from exc
        expected = info.get("sha256")
        actual = "sha256:" + hashlib.sha256(data).hexdigest()
        if expected and actual != expected:
            raise ArtifactIntegrityError(
                f"pack artifact {rel} checksum mismatch: index {expected}, file {actual}"
            )
        if not data.startswith(PACKED_MAGIC):
            raise LangPackError(
                f"pack artifact {rel} does not open with the PARGBIN1 magic "
                "(the pack must be built by tools/pack/build_pack.py)"
            )
        try:
            return PargArtifact.from_bytes(data)
        except ParsanolError as exc:
            raise LangPackError(f"engine refused pack artifact {rel}: {exc}") from exc

    def open(self, name: str, *, tier: str = "auto",
             unit: str | None = None) -> PargArtifact:
        """Open the artifact for a language id or alias."""
        return self.load(self.artifact_info(name, tier=tier, unit=unit))

    def open_for_path(self, path, *, tier: str = "auto",
                      unit: str | None = None) -> PargArtifact:
        """Open the artifact for a file path's language."""
        return self.open(self.resolve_path(path), tier=tier, unit=unit)


# ---------------------------------------------------------------------------
# Module-level door over the pack named by PARSANOL_LANGPACK (or pack=).


# LanguagePack objects, keyed by the same (index path, mtime, size) as
# _INDEX_CACHE: the module-level door builds its lookup maps once per
# pack version instead of on every call.
_PACK_CACHE: dict = {}


def pack(pack=None) -> LanguagePack:
    """The LanguagePack at ``pack`` (or ``PARSANOL_LANGPACK``)."""
    index_path = _resolve_index_path(pack)
    try:
        stat = os.stat(index_path)
    except OSError as exc:
        raise NoPackError(f"no language pack index at {index_path}: {exc}") from exc
    key = (index_path, stat.st_mtime_ns, stat.st_size)
    cached = _PACK_CACHE.get(key)
    if cached is not None:
        return cached
    language_pack = LanguagePack(index_path)
    _PACK_CACHE.clear()
    _PACK_CACHE[key] = language_pack
    return language_pack


_pack = pack


def available(pack=None) -> list:
    """The pack's language records (the index listing)."""
    return _pack(pack).available()


def get(name: str, pack=None) -> dict:
    """The language record for an id or alias."""
    return _pack(pack).get(name)


def artifact_info(name: str, *, tier: str = "auto", unit: str | None = None,
                  pack=None) -> dict:
    """The index record of the artifact ``open`` would load."""
    return _pack(pack).artifact_info(name, tier=tier, unit=unit)


def resolve_path(path, pack=None) -> str:
    """The preferred language id for a file path."""
    return _pack(pack).resolve_path(path)


def candidates_for_path(path, pack=None) -> list:
    """Every language id claiming a file path, most preferred first."""
    return _pack(pack).candidates_for_path(path)


def open(name: str, *, tier: str = "auto", unit: str | None = None,
         pack=None) -> PargArtifact:  # noqa: A001 - the documented door name
    """Open the artifact for a language id or alias from the pack."""
    return _pack(pack).open(name, tier=tier, unit=unit)


def open_for_path(path, *, tier: str = "auto", unit: str | None = None,
                  pack=None) -> PargArtifact:
    """Open the artifact for a file path's language from the pack."""
    return _pack(pack).open_for_path(path, tier=tier, unit=unit)


__all__ = [
    "ArtifactIntegrityError",
    "LangPackError",
    "LanguagePack",
    "NoPackError",
    "PACK_ENV",
    "UnknownLanguageError",
    "UnknownPathError",
    "artifact_info",
    "available",
    "candidates_for_path",
    "get",
    "open",
    "open_for_path",
    "pack",
    "resolve_path",
]
