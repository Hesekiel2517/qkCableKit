# -*- coding: utf-8 -*-
"""
qk_cable_bootstrap -- make numpy findable. No lx import.

The folder name is built at runtime from operating system, architecture and
Python version; the folder is APPENDED to sys.path (a numpy that Modo or
another kit already provides keeps priority), and the log says what was
really found.

If the kit itself has no numpy, sibling kits are searched (same kits folder,
libs/<tag>/numpy), so a machine that already has numpy in another kit needs
no second copy. Only ONE numpy loads per process anyway -- the first one
imported wins.

Must run BEFORE numpy is imported. Every module of the kit that needs numpy
calls `install_libs_path()` first.
"""

import os
import platform
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_KIT_ROOT = os.path.dirname(_THIS_DIR)
_LIBS_ROOT = os.path.join(_KIT_ROOT, "libs")

BOOTSTRAP_LOG = []
LIBS_DIR = None

_INSTALLED = False


def platform_tag():
    """Folder name for this platform, e.g. 'darwin-arm64-cp310'."""
    py = "cp%d%d" % (sys.version_info[0], sys.version_info[1])
    system = platform.system()
    machine = (platform.machine() or "").lower()
    if system == "Windows":
        return "win-amd64-%s" % py
    if system == "Darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        return "darwin-%s-%s" % (arch, py)
    return "linux-%s-%s" % (machine or "unknown", py)


def _has_numpy(path):
    return os.path.isfile(os.path.join(path, "numpy", "__init__.py"))


def _sibling_candidates(tag):
    """libs/<tag>/ of the other kits in the same kits folder, sorted."""
    parent = os.path.dirname(_KIT_ROOT)
    out = []
    try:
        names = sorted(os.listdir(parent))
    except Exception:
        return out
    for name in names:
        full = os.path.join(parent, name)
        if full == _KIT_ROOT or name.startswith("."):
            continue
        candidate = os.path.join(full, "libs", tag)
        if _has_numpy(candidate):
            out.append(candidate)
    return out


def install_libs_path():
    """Append libs/<tag>/ (own, else a sibling kit's) to sys.path, so an
    already provided numpy keeps priority. Runs only once."""
    global LIBS_DIR, _INSTALLED
    if _INSTALLED:
        return LIBS_DIR
    _INSTALLED = True

    tag = platform_tag()
    own = os.path.join(_LIBS_ROOT, tag)
    if _has_numpy(own):
        chosen, where = own, "this kit"
    else:
        siblings = _sibling_candidates(tag)
        chosen = siblings[0] if siblings else None
        where = "sibling kit" if chosen else None

    if chosen:
        # APPENDED, not in front: a numpy that Modo or another kit already
        # provides (e.g. a 2.x for that kit) keeps priority -- this kit works
        # with 1.26 and 2.x; its own copy is the fallback, so it never pushes
        # an older numpy onto someone else.
        if chosen not in sys.path:
            sys.path.append(chosen)
        LIBS_DIR = chosen
        BOOTSTRAP_LOG.append("libs path (%s): %s" % (where, chosen))
    else:
        BOOTSTRAP_LOG.append(
            "no numpy under libs/%s, neither here nor in a sibling kit -- "
            "'qk.cable.libs.install' fetches it. Until then numpy from Modo's "
            "own Python is tried." % tag)
    return LIBS_DIR


MISSING_TEXT = (
    "qkCableKit needs numpy, which Modo does not include. The platform "
    "packages of the kit (macOS, Windows, Linux) bring it along; this "
    "installation has none for %s. One-time setup: press 'Install numpy' at "
    "the top of the op's properties (or run qk.cable.libs.install), then "
    "restart Modo." % platform_tag())

_NUMPY_OK = None


def numpy_available():
    """True when numpy imports. Cached for the session: after a failed import
    only a restart of Modo helps anyway."""
    global _NUMPY_OK
    if _NUMPY_OK is None:
        install_libs_path()
        try:
            import numpy  # noqa: F401
            _NUMPY_OK = True
        except Exception:
            _NUMPY_OK = False
    return _NUMPY_OK


def numpy_status():
    """(ok, text): which version is really loaded, and from where."""
    install_libs_path()
    try:
        import numpy
    except Exception as exc:
        return False, "numpy could not be loaded: %s" % exc
    return True, "numpy %s from %s" % (
        numpy.__version__, os.path.dirname(os.path.abspath(numpy.__file__)))


install_libs_path()
