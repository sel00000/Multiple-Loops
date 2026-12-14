"""Exercise the shipped launcher in fresh processes, including inherited syscall policy."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/offline_autonomy.sh"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux seccomp")


def offline(*args):
    env = dict(os.environ)
    env.update(
        ASSEMBLY_PYTHON=sys.executable,
        ASSEMBLY_DEVICE="cpu",
        OPENAI_API_KEY="test-only",
        HF_TOKEN="test-only",
        HTTPS_PROXY="http://invalid.example",
        PYTHONPATH="/untrusted",
    )
    result = subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=ROOT.parent,
        check=False,
        env=env,
        input="unavailable user input",
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_sanitized_context():
    scratch = offline(
        "-c",
        dedent("""
        import os, sys
        assert not sys.stdin.read()
        assert os.readlink('/proc/self/fd/0') == '/dev/null'
        assert not {'OPENAI_API_KEY', 'HF_TOKEN', 'HTTPS_PROXY'} & os.environ.keys()
        assert '/untrusted' not in sys.path
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        assert os.environ['HF_HUB_OFFLINE'] == '1'
        assert os.environ['MUJOCO_GL'] == 'egl'
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'LP_NUM_THREADS'):
            assert os.environ[key] == '1'
        print(os.environ['HOME'])
    """),
    ).strip()
    assert scratch.startswith("/tmp/assembly-offline.")
    assert not Path(scratch).exists()


def test_kernel_filter_is_inherited_even_without_site_or_environment():
    probe = dedent("""
        import socket, errno
        for family in (socket.AF_INET, socket.AF_INET6, socket.AF_UNIX):
            for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
                try:
                    socket.socket(family, kind)
                except PermissionError as exc:
                    assert exc.errno == errno.EPERM
                else:
                    raise AssertionError('unexpected socket permission')
        print('blocked')
    """)
    runner = dedent("""
        import subprocess, sys
        probe = sys.argv[1]
        exec(probe)
        subprocess.run([sys.executable, '-I', '-S', '-c', probe], env={}, check=True)
    """)
    assert offline("-c", runner, probe).splitlines() == ["blocked", "blocked"]


def test_python_import_guards_in_children():
    probe = dedent("""
        import importlib
        from assembly import fit_camera
        import cv2
        assert not hasattr(cv2, 'aruco')
        assert not hasattr(getattr(cv2, '_native', None), 'aruco')
        for name in ['assembly.apriltag', 'cv2.aruco', 'openai', 'anthropic', 'pupil_apriltags']:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as exc:
                assert 'offline run disallows' in str(exc)
            else:
                raise AssertionError(name)
        print('guarded')
    """)
    assert (
        offline(
            "-c",
            "import subprocess,sys; subprocess.run([sys.executable, '-c', sys.argv[1]],check=True)",
            probe,
        ).strip()
        == "guarded"
    )


def test_module_execution_and_worker_pool():
    body = dedent("""
        import os
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(2, mp_context=get_context('spawn')) as pool:
            assert list(pool.map(os.getenv, ['ASSEMBLY_OFFLINE', 'ASSEMBLY_DEVICE'])) == ['1','cpu']
        print('spawned')
    """)
    assert "spawned" in offline("-m", "timeit", "-n", "1", "-r", "1", body)


def test_workcell_without_markers():
    assert "observed" in offline(
        "-c",
        dedent("""
        import sys
        from assembly.workcell import Workcell
        parts = ('peg_in_hole', 'panel_mount')
        cell = Workcell(parts, 'test', 0)
        try:
            rgb, visible = cell.observe()
            assert rgb.ndim == 3 and rgb.shape[2] == 3
            assert set(visible) == set(parts)
            assert not {'assembly.apriltag', 'cv2.aruco'} & sys.modules.keys()
            print('observed')
        finally:
            cell.close()
    """),
    )
