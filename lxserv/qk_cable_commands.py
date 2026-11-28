#python
"""Kit commands.

    qk.cable.libs.install  unpack the pinned numpy wheel into libs/<tag>/
    qk.cable.help          the user guide in the browser
    qk.cable.samples       the folder with the sample scenes
    qk.cable.openSample    popup: open one of the sample scenes

The bootstrap reports numpy problems in the Event Log by itself.
"""

import os

import lx
import lxu.command

import qk_cable_bootstrap as _boot

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ITEM_TYPE = "qkcablesim"


def _out(text):
    lx.out("[qkCable] %s" % text)


class LibsInstallCommand(lxu.command.BasicCommand):
    """qk.cable.libs.install -- fetch numpy into the kit. Deliberately a
    command and not something automatic at startup. Argument wheelDir
    (optional): folder with an already downloaded .whl file; then the command
    does not go online."""

    def __init__(self):
        lxu.command.BasicCommand.__init__(self)
        self.dyna_Add("wheelDir", lx.symbol.sTYPE_STRING)
        self.basic_SetFlags(0, lx.symbol.fCMDARG_OPTIONAL)

    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    def basic_Enable(self, msg):
        # Greyed out where numpy is already there (the usual case with the
        # platform packages).
        try:
            return not _boot.numpy_available()
        except Exception:
            return True

    def basic_Execute(self, msg, flags):
        try:
            import qk_cable_libs_install as li
        except Exception as exc:
            _out("libs_install could not be imported (%s) -- incomplete "
                 "installation?" % exc)
            return
        dirs = []
        if self.dyna_IsSet(0):
            dirs.append(self.dyna_String(0, ""))
        root = os.path.dirname(_THIS_DIR)
        dirs.append(os.path.join(root, "wheels"))
        dirs.append(os.path.dirname(root))
        _out("libs.install: starting. This can take a minute.")
        steps = li.install(search_dirs=dirs)
        for step in steps:
            _out("libs.install: %s%s" % ("" if step.ok else "ERROR -- ",
                                         step.text))
        failed = [st.text for st in steps if not st.ok]
        try:
            from qkcable_modo import setup_ui
            if failed:
                setup_ui.alert("qkCableKit: numpy not installed",
                               "\n\n".join(failed[:3]) + "\n\nDetails are in the "
                               "Event Log.")
            else:
                setup_ui.alert("qkCableKit: numpy installed",
                               "Please restart Modo now.")
        except Exception:
            _out("libs.install: done. Please restart Modo.")


class HelpCommand(lxu.command.BasicCommand):
    """qk.cable.help -- the user guide in the browser."""

    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    def basic_Execute(self, msg, flags):
        from qkcable_modo import setup_ui
        root = setup_ui.kit_root()
        for rel in (("help", "index.html"), ("help", "UserGuide.html"),
                    ("README.md",)):
            if setup_ui.open_in_os(os.path.join(root, *rel)):
                return
        _out("No user guide found in %s." % root)


CHOOSE = "choose"


class _SampleHints(lxu.command.BasicHints):
    """Popup of the sample scenes (pattern of the radius map popup)."""

    def __init__(self, entries):
        self._entries = entries

    def uiv_Flags(self):
        return lx.symbol.fVALHINT_POPUPS

    def uiv_PopCount(self):
        return len(self._entries)

    def uiv_PopInternalName(self, index):
        return self._entries[index][0]

    def uiv_PopUserName(self, index):
        return self._entries[index][1]


class OpenSampleCommand(lxu.command.BasicCommand):
    """qk.cable.openSample <file> -- opens one of the kit's sample scenes.
    In the op's properties it is a popup: picking an entry opens it."""

    def __init__(self):
        lxu.command.BasicCommand.__init__(self)
        self.dyna_Add("scene", lx.symbol.sTYPE_STRING)
        self.basic_SetFlags(0, lx.symbol.fCMDARG_QUERY)

    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    def _entries(self):
        from qkcable_modo import setup_ui
        scenes = setup_ui.sample_scenes()
        head = (CHOOSE, "Open a sample scene..." if scenes else "(no sample scenes installed)")
        return [head] + scenes

    def arg_UIValueHints(self, index):
        return _SampleHints(self._entries())

    def cmd_Query(self, index, va):
        va = lx.object.ValueArray(va)
        va.AddString(CHOOSE)
        return lx.result.OK

    def basic_Execute(self, msg, flags):
        name = (self.dyna_String(0, "") or "").strip()
        if not name or name == CHOOSE:
            return
        from qkcable_modo import setup_ui
        path = os.path.join(setup_ui.sample_dir(), os.path.basename(name))
        if not os.path.isfile(path):
            _out("Sample scene not found: %s" % path)
            return
        try:
            lx.eval("scene.open filename:{%s}" % path)
        except Exception as exc:
            _out("Could not open %s: %s" % (path, exc))


class SamplesCommand(lxu.command.BasicCommand):
    """qk.cable.samples -- the folder with the sample scenes."""

    def cmd_Flags(self):
        return lx.symbol.fCMD_UI

    def basic_Execute(self, msg, flags):
        from qkcable_modo import setup_ui
        folder = os.path.join(setup_ui.kit_root(), "samples")
        if not setup_ui.open_in_os(folder):
            _out("No samples folder in this installation (%s)." % folder)


lx.bless(LibsInstallCommand, "qk.cable.libs.install")
lx.bless(HelpCommand, "qk.cable.help")
lx.bless(SamplesCommand, "qk.cable.samples")
lx.bless(OpenSampleCommand, "qk.cable.openSample")
