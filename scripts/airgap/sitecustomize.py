"""Offline simulation guard for Linux. Intended for trusted project code.

Bootstrap without site packages, then exec the target interpreter. The kernel
filter survives forks, exec and Python -I/-S. Module guards are additional
diagnostics for ordinary Python imports, not a sandbox for hostile code.
"""

import os
import sys


def _isolate():
    import ctypes as c
    import errno

    os.closerange(3, os.sysconf("SC_OPEN_MAX"))
    lib = c.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    lib.seccomp_load.argtypes = [c.c_void_p]
    lib.seccomp_release.argtypes = [c.c_void_p]
    lib.seccomp_release.restype = None
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("cannot initialize seccomp")
    try:
        # Anonymous socketpair and pipes remain available for local workers.
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
        for name in (b"socket", b"connect", b"io_uring_setup"):
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0 or lib.seccomp_rule_add(ctx, deny, number, 0):
                raise RuntimeError(f"cannot install syscall guard for {name!r}")
        if lib.seccomp_load(ctx):
            raise RuntimeError("cannot activate seccomp")
    finally:
        lib.seccomp_release(ctx)
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])


class _OfflineImports:
    blocked = frozenset(
        {
            "openai",
            "anthropic",
            "google.generativeai",
            "google.genai",
            "litellm",
            "assembly.apriltag",
            "assembly.tag_eval",
            "apriltag",
            "pupil_apriltags",
            "dt_apriltags",
            "aruco",
            "cv2.aruco",
        }
    )

    def find_spec(self, fullname, path, target=None):
        if fullname in self.blocked:
            raise ModuleNotFoundError(f"offline run disallows {fullname}", name=fullname)
        if fullname == "cv2":
            # The paired camera needs OpenCV. Its native extension publishes
            # aruco eagerly without asking Python to import a submodule.
            from importlib.machinery import PathFinder, SourceFileLoader

            spec = PathFinder.find_spec(fullname, path)
            if spec and isinstance(spec.loader, SourceFileLoader):
                load = spec.loader.exec_module

                def camera_only(module):
                    load(module)
                    for binding in (module, getattr(module, "_native", None)):
                        if binding is not None:
                            vars(binding).pop("aruco", None)
                    sys.modules.pop("cv2.aruco", None)

                spec.loader.exec_module = camera_only
            return spec
        return None


if __name__ == "__main__":
    _isolate()
elif os.environ.get("ASSEMBLY_OFFLINE") == "1":
    sys.meta_path.insert(0, _OfflineImports())
