# -*- coding: utf-8 -*-
"""Modo-side helpers for the kit's commands: the one-time numpy setup, the
help and the sample scenes. Only ever called from COMMANDS -- an op's
evaluation must never open a dialog."""

import os
import subprocess
import sys

import lx

_KIT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def kit_root():
    return _KIT_ROOT


def _out(text):
    try:
        lx.out("[qkCable] %s" % text)
    except Exception:
        pass


def alert(title, text):
    """Message box (modo.dialogs.alert); the Event Log if that fails."""
    try:
        from modo.dialogs import alert as _alert
        _alert(title, text)
    except Exception:
        _out("%s: %s" % (title, text))


def numpy_ready():
    """True when numpy is there. Otherwise offers the one-time download in a
    Yes/No dialog and starts it on Yes; returns False either way (a restart
    is needed before numpy can be used)."""
    import qk_cable_bootstrap as boot
    if boot.numpy_available():
        return True
    answer = "no"
    try:
        from modo.dialogs import yesNo
        answer = yesNo("qkCableKit: numpy is missing",
                       "qkCableKit needs numpy, which Modo does not include, "
                       "and this installation has none for %s.\n\nDownload it "
                       "now? About 15 MB from pypi.org, checksum-verified, into "
                       "the kit folder. Restart Modo afterwards."
                       % boot.platform_tag())
    except Exception:
        pass
    if answer == "yes":
        try:
            lx.eval("qk.cable.libs.install")
        except Exception as exc:
            _out("Install numpy could not be started: %s" % exc)
    else:
        _out(boot.MISSING_TEXT)
    return False


def open_in_os(path):
    """Open a file or folder with the operating system (browser, Finder,
    Explorer). False if it does not exist or nothing could open it."""
    if not os.path.exists(path):
        return False
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif os.name == "nt":
            os.startfile(path)              # noqa: S606 (Windows only)
        else:
            subprocess.Popen(["xdg-open", path])
        return True
    except Exception as exc:
        _out("Could not open %s: %s" % (path, exc))
        return False


def sample_dir():
    return os.path.join(_KIT_ROOT, "samples")


def sample_scenes():
    """[(file name, display name)] of the .lxo files in samples/, sorted by
    file name. '02_Sheath_With_Wires.lxo' -> 'Sheath With Wires'."""
    folder = sample_dir()
    try:
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".lxo"))
    except Exception:
        return []
    out = []
    for name in names:
        stem = os.path.splitext(name)[0]
        parts = stem.split("_")
        if parts and parts[0].isdigit():
            parts = parts[1:]
        out.append((name, " ".join(parts) or stem))
    return out
