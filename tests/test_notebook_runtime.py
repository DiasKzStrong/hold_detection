"""Runtime isolation regressions; no model downloads in the unit test suite."""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from hold_detection import notebook_runtime as runtime


def fake_installer(calls):
    def install(command, project, log, extra_env=None):
        command = [str(part) for part in command]
        calls.append((command, extra_env))
        if "venv" in command:
            root = Path(command[-1])
            (root / "bin").mkdir(parents=True)
            (root / "bin/python").touch()
            (root / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    return install


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("sam3", [False, True])
def test_python313_kernel_gets_private_python312_and_pinned_torch(tmp_path, monkeypatch, cuda, sam3):
    calls = []
    monkeypatch.setattr(runtime.sys, "version_info", (3, 13, 5))
    monkeypatch.setattr(runtime.sys, "executable", "/kernel/python313")
    monkeypatch.setattr(runtime, "_uv", lambda *_: Path("/tools/uv"))
    monkeypatch.setattr(runtime, "_gpu_present", lambda: cuda)
    monkeypatch.setattr(runtime, "run_logged", fake_installer(calls))
    monkeypatch.setattr(runtime, "runtime_info", lambda *_: {"cuda_available": cuda})
    legacy = tmp_path / "venv"
    legacy.mkdir()
    (legacy / "keep.txt").write_text("previous user environment")

    python = runtime.prepare_runtime(tmp_path, tmp_path, sam3=sam3)
    flavor = "cu126" if cuda else "cpu"
    assert python == tmp_path / f"runtime-py312-{flavor}-v1/bin/python"
    assert calls[0][0] == ["/tools/uv", "venv", "--no-project", "--python", "3.12", str(python.parent.parent)]
    assert (legacy / "keep.txt").read_text() == "previous user environment"
    installs = [cmd for cmd, _ in calls if "install" in cmd]
    assert installs[0][-1] == f"https://download.pytorch.org/whl/{flavor}"
    for command in installs:
        assert command[command.index("--python") + 1] == str(python)
        assert "torch==2.7.1" in command and "torchvision==0.22.1" in command
        assert "--system" not in command and "--system-site-packages" not in command
    assert any("git+https://github.com/facebookresearch/sam3.git@" in a
               for command in installs for a in command) == sam3
    calls.clear()
    assert runtime.prepare_runtime(tmp_path, tmp_path, sam3=sam3) == python
    assert all("venv" not in cmd for cmd, _ in calls)


def test_inherited_python_paths_cannot_contaminate_private_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/broken-kernel-packages")
    monkeypatch.setenv("PYTHONHOME", "/kernel/python313")
    env = runtime.environment(tmp_path)
    assert env["PYTHONPATH"] == str(tmp_path / "src")
    assert "PYTHONHOME" not in env
    assert env["PYTHONNOUSERSITE"] == "1"


def test_reject_inheriting_venv_without_overwriting_it(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_uv", lambda *_: Path("/tools/uv"))
    root = tmp_path / "runtime-py312-cpu-v1"
    (root / "bin").mkdir(parents=True)
    (root / "bin/python").touch()
    config = root / "pyvenv.cfg"
    config.write_text("include-system-site-packages = true\n")
    with pytest.raises(RuntimeError, match="isolated virtual environment"):
        runtime.prepare_runtime(tmp_path, tmp_path, accelerator="cpu")
    assert config.read_text() == "include-system-site-packages = true\n"


def test_docker_build_installs_cuda_runtime_without_driver(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runtime, "_uv", lambda *_: Path("/tools/uv"))
    monkeypatch.setattr(runtime, "run_logged", fake_installer(calls))
    monkeypatch.setattr(runtime, "runtime_info", lambda *_: {"cuda_available": False})
    python = runtime.prepare_runtime(tmp_path, tmp_path, accelerator="cuda", verify_cuda=False)
    assert python.is_file()
    assert any("https://download.pytorch.org/whl/cu126" in command for command, _ in calls)


def test_cuda_driver_without_working_torch_cuda_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_uv", lambda *_: Path("/tools/uv"))
    monkeypatch.setattr(runtime, "run_logged", fake_installer([]))
    monkeypatch.setattr(runtime, "runtime_info", lambda *_: {"cuda_available": False})
    with pytest.raises(RuntimeError, match="CUDA wheels installed but CUDA is unavailable"):
        runtime.prepare_runtime(tmp_path, tmp_path, accelerator="cuda")


@pytest.mark.parametrize("available", [False, True])
def test_driver_detection_does_not_need_torch(monkeypatch, available):
    monkeypatch.setattr(runtime.shutil, "which", lambda _: "/bin/nvidia-smi" if available else None)
    monkeypatch.setattr(runtime.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=0, stdout="T4\n"))
    assert runtime._gpu_present() == available


def test_driver_detection_timeout_is_not_a_kernel_import_failure(monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda _: "/bin/nvidia-smi")
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 15)
    monkeypatch.setattr(runtime.subprocess, "run", timeout)
    assert runtime._gpu_present() is False


def test_colab_installs_and_reuses_cuda_colmap_in_a_private_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtime, "_gpu_present", lambda: True)
    prefix = tmp_path / "colmap-cuda126"
    executable = prefix / "bin/colmap"
    commands = []

    def download(binary):
        binary.parent.mkdir(parents=True)
        binary.touch()

    def run(command, project, log, extra_env=None):
        commands.append(command)
        assert extra_env["QT_QPA_PLATFORM"] == "offscreen"
        if "create" in command:
            executable.parent.mkdir(parents=True)
            executable.touch()
            (prefix / "conda-meta").mkdir()
            (prefix / "conda-meta/history").write_text("CUDA COLMAP transaction completed\n")
        else:
            assert command == [executable, "-h"]
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("COLMAP 3.13.0 (with CUDA)\n  patch_match_stereo\n")

    monkeypatch.setattr(runtime, "_download_micromamba", download)
    monkeypatch.setattr(runtime, "run_logged", run)
    assert runtime.prepare_colmap(tmp_path, tmp_path) == executable
    assert runtime.COLMAP_PACKAGE in commands[0] and "cuda-version=12.6" in commands[0]
    assert runtime.prepare_colmap(tmp_path, tmp_path) == executable
    assert commands[1:] == [[executable, "-h"], [executable, "-h"]]


def test_docker_colmap_install_targets_cuda_without_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(runtime, "_gpu_present", lambda: False)
    monkeypatch.setattr(runtime, "_download_micromamba", lambda path: None)
    calls = []
    monkeypatch.setattr(runtime, "run_logged", lambda cmd, *_, extra_env: calls.append((cmd, extra_env)))
    result = runtime.prepare_colmap(tmp_path, tmp_path, verify_gpu=False)
    assert result == tmp_path / "colmap-cuda126/bin/colmap"
    assert len(calls) == 1
    command, env = calls[0]
    assert runtime.COLMAP_PACKAGE in command
    assert env["CONDA_OVERRIDE_CUDA"] == "12.6"


def test_health_check_runs_in_child_and_reports_import_error(tmp_path, monkeypatch):
    commands = []
    def broken(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=1, stderr="AttributeError: partially initialized module 'torch'")
    monkeypatch.setattr(runtime.subprocess, "run", broken)
    with pytest.raises(RuntimeError, match="isolated model runtime failed"):
        runtime.runtime_info(Path("/private/python"), tmp_path)
    assert commands[0][:3] == ["/private/python", "-I", "-c"]
    assert "torch.library" in commands[0][3] and "torchvision.ops.nms" in commands[0][3]
