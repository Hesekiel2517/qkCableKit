# -*- coding: utf-8 -*-
"""
qk_cable_libs_install -- fetch the binary packages (numpy). No lx import.

A wheel IS a zip file; "installing" means unpacking it. This module needs no
pip, no subprocess and no index configuration -- only urllib, zipfile and
hashlib from the standard library.

Rules:

  0. **Usually not needed:** the platform packages of the kit (macOS,
     Windows, Linux) bring numpy for Modo 17 along. This module is the
     fallback for everything else (e.g. Modo 16 with Python 3.9).
  1. **Never at startup.** A network call during server import would hang
     Modo's startup behind a stuck proxy. Only on command
     (qk.cable.libs.install).
  2. **Version and checksum are pinned here.** Not "get the latest numpy",
     but "get exactly this file with exactly this sha256". If it does not
     match, nothing is written.
  3. **Works offline.** The command looks for a local wheel first and only
     then goes online -- on a machine without internet, place the file next
     to the kit.
  4. **No guessing the platform.** If no entry matches the running Python,
     the command stops and says what it looked for.

Target is the kit folder: libs/<tag>/.
"""

import hashlib
import io
import os
import shutil
import zipfile

import qk_cable_bootstrap as boot

PYPI_JSON = "https://pypi.org/pypi/%s/%s/json"

# Skipped when unpacking to save space; the kit uses none of it.
_BALLAST_DIRS = ("tests", "distutils", "f2py", "doc")
_BALLAST_SUFFIX = (".pyi",)

# ---------------------------------------------------------------------------
# The pin list: ONE line per file, with checksum. A new platform or Python
# version means adding a line, not changing code. Note: the macOS tag
# macosx_11_0_arm64 is the MINIMUM system version of the wheel.
# ---------------------------------------------------------------------------
PINS = {
    # Modo 17 (Python 3.10)
    "darwin-arm64-cp310": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp310-cp310-macosx_11_0_arm64.whl",
         "2e4ee3380d6de9c9ec04745830fd9e2eccb3e6cf790d39d7b98ffd19b0dd754a",
         13966411),
    ],
    "darwin-x86_64-cp310": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp310-cp310-macosx_10_9_x86_64.whl",
         "9ff0f4f29c51e2803569d7a51c2304de5554655a60c5d776e35b4a41413830d0",
         20631468),
    ],
    "win-amd64-cp310": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp310-cp310-win_amd64.whl",
         "b97fe8060236edf3662adfc2c633f56a08ae30560c56310562cb4f95500022d5",
         15808905),
    ],
    "linux-x86_64-cp310": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
         "ffa75af20b44f8dba823498024771d5ac50620e6915abac414251bd971b4529f",
         18240889),
    ],
    # Modo 16 (Python 3.9)
    "darwin-arm64-cp39": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp39-cp39-macosx_11_0_arm64.whl",
         "52b8b60467cd7dd1e9ed082188b4e6bb35aa5cdd01777621a1658910745b90be",
         13971216),
    ],
    "darwin-x86_64-cp39": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp39-cp39-macosx_10_9_x86_64.whl",
         "7349ab0fa0c429c82442a27a9673fc802ffdb7c7775fad780226cb234965e53c",
         20636301),
    ],
    "win-amd64-cp39": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp39-cp39-win_amd64.whl",
         "3373d5d70a5fe74a2c1bb6d2cfd9609ecf686d47a2d7b1d37a8f3b6bf6003aea",
         15814633),
    ],
    "linux-x86_64-cp39": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp39-cp39-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
         "f870204a840a60da0b12273ef34f7051e98c3b5961b61b0c2c1be6dfd64fbcd3",
         18249516),
    ],
    # a future Modo on Python 3.11
    "darwin-arm64-cp311": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp311-cp311-macosx_11_0_arm64.whl",
         "edd8b5fe47dab091176d21bb6de568acdd906d1887a4584a15a9a96a1dca06ef",
         13997127),
    ],
    "win-amd64-cp311": [
        ("numpy", "1.26.4",
         "numpy-1.26.4-cp311-cp311-win_amd64.whl",
         "cd25bcecc4974d09257ffcd1f098ee778f7834c3ad767fe5db785be9a4aa9cb2",
         15811913),
    ],
}


class Step(object):
    """One report line. The caller decides where it goes."""

    def __init__(self, ok, text):
        self.ok = bool(ok)
        self.text = text

    def __repr__(self):
        return "%s %s" % ("ok " if self.ok else "!!!", self.text)


def libs_root():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libs")


def target_dir(tag=None):
    return os.path.join(libs_root(), tag or boot.platform_tag())


def plan(tag=None):
    """(tag, entries, error). No network, no writes.

    The error case matters more than the normal one: if no entry matches,
    the message must say WHAT was looked for.
    """
    tag = tag or boot.platform_tag()
    entries = PINS.get(tag)
    if not entries:
        return tag, [], (
            "Nothing is pinned for '%s'. Known are: %s. A new entry belongs "
            "into PINS in lxserv/qk_cable_libs_install.py (file name and "
            "sha256 are listed at %s)."
            % (tag, ", ".join(sorted(PINS)), PYPI_JSON % ("numpy", "1.26.4")))
    return tag, entries, None


def is_installed(name, tag=None):
    return os.path.isdir(os.path.join(target_dir(tag), name))


def status(tag=None):
    """What is there, what is missing."""
    tag, entries, err = plan(tag)
    if err:
        return [Step(False, err)]
    out = []
    for name, version, _fn, _sha, _size in entries:
        if is_installed(name, tag):
            out.append(Step(True, "%s %s is in libs/%s"
                            % (name, version, tag)))
        else:
            out.append(Step(False, "%s %s is missing -- qk.cable.libs.install"
                            % (name, version)))
    return out


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def find_local(filename, search_dirs):
    for d in search_dirs or ():
        if not d:
            continue
        candidate = os.path.join(d, filename)
        if os.path.isfile(candidate):
            return candidate
    return None


def _sha256(data):
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def fetch(package, version, filename, sha256, size, search_dirs=None,
          opener=None, timeout=60):
    """Get the wheel bytes: local first, then PyPI. ALWAYS checks the sum.

    Returns (bytes, source) or (None, error text). Never raises -- a
    command raising on a network error would look like a crash in Modo.
    """
    local = find_local(filename, search_dirs)
    if local:
        try:
            with open(local, "rb") as fh:
                data = fh.read()
        except Exception as exc:
            return None, "%s is not readable: %s" % (local, exc)
        got = _sha256(data)
        if got != sha256:
            return None, ("%s has the wrong checksum (%s instead of %s) -- "
                          "nothing is installed."
                          % (local, got[:16], sha256[:16]))
        return data, local

    try:
        url = _wheel_url(package, version, filename, opener, timeout)
    except Exception as exc:
        return None, ("PyPI not reachable (%s). Alternative: download %s by "
                      "hand and place it next to the kit."
                      % (exc, filename))
    if not url:
        return None, ("%s is not in the file list of %s %s."
                      % (filename, package, version))
    try:
        data = _read_url(url, opener, timeout)
    except Exception as exc:
        return None, "Download failed: %s" % exc

    if size and len(data) != size:
        return None, ("%s has the wrong size (%d instead of %d bytes)."
                      % (filename, len(data), size))
    got = _sha256(data)
    if got != sha256:
        return None, ("%s has the wrong checksum (%s instead of %s) -- "
                      "nothing is installed. This is exactly the case the "
                      "check exists for: do not ignore it."
                      % (filename, got[:16], sha256[:16]))
    return data, url


def _curl(url, timeout):
    """The system's curl: it uses the operating system's certificates.
    Modo's embedded Python has none on macOS (empty certificate store, no
    certifi), so urllib fails there with CERTIFICATE_VERIFY_FAILED. Every
    file is checked against its pinned sha256 anyway."""
    import subprocess
    exe = shutil.which("curl")
    for candidate in ("/usr/bin/curl",
                      os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                   "System32", "curl.exe")):
        if exe is None and os.path.isfile(candidate):
            exe = candidate
    if exe is None:
        raise IOError("curl not found")
    flags = 0x08000000 if os.name == "nt" else 0     # CREATE_NO_WINDOW
    proc = subprocess.run([exe, "-fsSL", "--max-time", str(int(timeout)), url],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout + 30, creationflags=flags)
    if proc.returncode != 0:
        raise IOError("curl exit %d: %s" % (
            proc.returncode, proc.stderr.decode("utf-8", "replace").strip()[:200]))
    return proc.stdout


def _read_url(url, opener=None, timeout=60):
    """urllib first, the system's curl second (see _curl)."""
    if opener is not None:
        return opener(url, timeout)
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except Exception as first:
        try:
            return _curl(url, max(timeout, 300))
        except Exception as second:
            raise IOError("%s; then %s" % (first, second))


def _wheel_url(package, version, filename, opener=None, timeout=60):
    """The URL of exactly this file from PyPI's JSON listing."""
    import json
    raw = _read_url(PYPI_JSON % (package, version), opener, timeout)
    data = json.loads(raw.decode("utf-8"))
    for entry in data.get("urls", ()):
        if entry.get("filename") == filename:
            return entry.get("url")
    return None


# ---------------------------------------------------------------------------
# Unpacking
# ---------------------------------------------------------------------------
def _is_ballast(member):
    parts = member.split("/")
    if any(p in _BALLAST_DIRS for p in parts[1:]):
        return True
    if member.endswith(_BALLAST_SUFFIX):
        return True
    if ".dist-info/" in member or ".data/" in member:
        return True
    # numpy's Windows wheel contains a 0-byte copy of itself, a build
    # artefact. A wheel inside a wheel is never installed.
    if member.endswith(".whl"):
        return True
    return False


def _is_safe(member):
    """No escape from the target folder (also checks locally placed files)."""
    if member.startswith("/") or member.startswith("\\"):
        return False
    if ".." in member.replace("\\", "/").split("/"):
        return False
    if ":" in member[:3]:
        return False
    return True


def unpack(data, dest, keep_ballast=False):
    """Unpack wheel bytes to dest. (count, error)."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except Exception as exc:
        return 0, "Wheel not readable: %s" % exc
    try:
        os.makedirs(dest, exist_ok=True)
    except Exception as exc:
        return 0, ("Cannot create the target folder (%s). Is the kit in a "
                   "location without write permission?" % exc)
    n = 0
    for member in zf.namelist():
        if member.endswith("/"):
            continue
        if not _is_safe(member):
            return n, ("The wheel contains a path outside of the target "
                       "folder (%s) -- aborted." % member)
        if not keep_ballast and _is_ballast(member):
            continue
        out = os.path.join(dest, *member.split("/"))
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
        except Exception as exc:
            return n, "%s could not be written: %s" % (member, exc)
    return n, None


def install(tag=None, search_dirs=None, opener=None, force=False):
    """Fetch and unpack everything missing. List of Step.

    The caller decides where the lines go (Event Log in Modo, stdout in
    tests). This module never logs by itself -- it does not know lx.
    """
    tag, entries, err = plan(tag)
    steps = [Step(True, "Platform: %s" % tag)]
    if err:
        steps.append(Step(False, err))
        return steps

    dest = target_dir(tag)
    for package, version, filename, sha, size in entries:
        if is_installed(package, tag) and not force:
            steps.append(Step(True, "%s is already there -- skipped"
                              % package))
            continue
        data, src = fetch(package, version, filename, sha, size,
                          search_dirs, opener)
        if data is None:
            steps.append(Step(False, src))
            continue
        steps.append(Step(True, "%s %s loaded (%.1f MB) from %s"
                          % (package, version, len(data) / 1048576.0,
                             "local file" if os.path.isfile(str(src))
                             else "PyPI")))
        n, uerr = unpack(data, dest)
        if uerr:
            steps.append(Step(False, uerr))
            continue
        steps.append(Step(True, "%s unpacked: %d files to libs/%s"
                          % (package, n, tag)))

    steps.append(Step(True, "Done. Restart Modo -- a numpy import that failed "
                            "once cannot be healed in the running process."))
    return steps
