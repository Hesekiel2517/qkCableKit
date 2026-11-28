# -*- coding: utf-8 -*-
"""Cache paths relative to the scene. No lx import, no numpy.

Scenes often live in a synced folder (Dropbox etc.) and are opened on
different machines (macOS and Windows). An absolute path in the `cacheFile`
channel breaks when the machine changes.

`cacheFile` therefore holds the path RELATIVE to the scene folder
(`cablesim/<scene>_<opId>.qkcable`). A mesh op must not read the scene, so it
only knows the scene folder through the `sceneDir` channel. That channel
holds a LIST of folders separated by `|`, one per machine. Simulate and
`qk.cable.relink` put the current machine's folder in front instead of
replacing the others, so after one relink per machine the op finds the cache
on all of them.

Older scenes with an absolute path: if that file does not exist, the op looks
for `<folder>/cablesim/<file name>` in every folder of the list.
"""

import os
import re

SEPARATOR = "|"
MAX_DIRS = 8
CACHE_FOLDER = "cablesim"

_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


def looks_absolute(path):
    """Absolute on ANY system: `/...`, `\\\\server\\...` or `C:\\...`.
    os.path.isabs is not enough: on macOS `C:\\x` is relative."""
    path = path or ""
    return path.startswith("/") or path.startswith("\\") or bool(_DRIVE.match(path))


def parts(path):
    """Split a path into its parts, whether written with / or \\."""
    return [p for p in re.split(r"[\\/]+", path or "") if p]


def split_dirs(text):
    return [d.strip() for d in (text or "").split(SEPARATOR) if d.strip()]


def _key(folder):
    return os.path.normcase(os.path.normpath(folder)).rstrip("\\/")


def join_dirs(dirs):
    """List without duplicates, order kept, at most MAX_DIRS."""
    out, seen = [], set()
    for d in dirs:
        d = (d or "").strip()
        if not d or _key(d) in seen:
            continue
        seen.add(_key(d))
        out.append(d)
    return SEPARATOR.join(out[:MAX_DIRS])


def add_dir(text, folder):
    """Put a folder in front of the list (current machine first)."""
    return join_dirs([folder] + split_dirs(text))


def relative_to(path, base):
    """Path relative to base, joined with `/`, or None if it is not below base
    (another drive on Windows, outside the scene folder)."""
    try:
        rel = os.path.relpath(path, base)
    except ValueError:
        return None
    if rel == os.pardir or rel.startswith(os.pardir + os.sep) or os.path.isabs(rel):
        return None
    return "/".join(parts(rel))


def candidates(cache_file, dirs):
    """Every place the cache could be, in search order."""
    cache_file = (cache_file or "").strip()
    if not cache_file:
        return []
    out = []
    if looks_absolute(cache_file):
        out.append(cache_file)
        name = parts(cache_file)[-1] if parts(cache_file) else ""
        if name:
            out.extend(os.path.join(d, CACHE_FOLDER, name) for d in dirs)
    else:
        rel = parts(cache_file)
        out.extend(os.path.join(d, *rel) for d in dirs)
    return out


def resolve(cache_file, dirs, exists=os.path.isfile):
    """(path found or None, list of places checked)."""
    tried = candidates(cache_file, dirs)
    for path in tried:
        if exists(path):
            return path, tried
    return None, tried
