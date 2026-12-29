import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.repro_vs_fa2_flex import main as repro
from benchmarks.verify_package_regression import main as verify
from blocksparse_attn3d import (
    FLEX_EXACT64_KERNEL_OPTIONS, block_sparse_sdpa, build_gate, cuda_build, regression_gate as gate,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "blocksparse_attn3d"


def test_offline(tmp_path):
    output = tmp_path / "gate.json"
    assert verify(["--out", str(output)]) == 0
    report = json.loads(output.read_bytes())
    assert report["perf_status"] == "DEVICE_NOT_EXECUTED"
    assert set(report["checks"].values()) == {"PASSED"}
    assert len(report["checks"]) == 6
    a, b = (tmp_path / name for name in ("a.json", "b.json"))
    assert repro(["--out", str(a)]) == 0
    gate.run_repro_benchmark(out_path=b, heads=2)
    assert a.read_bytes() == b.read_bytes()
    plan = json.loads(a.read_bytes())
    assert plan["live_status"] == "DEVICE_NOT_EXECUTED"
    assert plan["sparsity_factor"] == 5
    assert plan["dense_speedup"] == pytest.approx(5 * plan["kernel_efficiency_factor"])
    assert plan["reference"]["latency_ms"]["fp16"]["A"] == 81.221
    assert report["metrics"]["EXACT_FP16"]["linf"] <= 5e-4
    assert report["metrics"]["EXACT_BF16"]["linf"] <= 2e-3
    assert all(metric["cos_sim"] >= 0.999995 for metric in report["metrics"].values())


@pytest.mark.parametrize(("latency", "reason"), [
    (1.05, None), (1.05001, "LATENCY_REGRESSION"), (float("nan"), "INVALID_LATENCY"),
    (float("inf"), "INVALID_LATENCY"), (0, "INVALID_LATENCY"), (-1, "INVALID_LATENCY"),
])
@pytest.mark.parametrize(("arch", "path", "baseline"), [
    ("sm_89", "A", 81.221), ("sm_86", "PathA_f16pv_fast", 49.055),
])
def test_latency(latency, reason, arch, path, baseline):
    sample = dict(arch=arch, profile="wan22_480p", sparsity_pct=80, precision="fp16",
                  path=path, latency_ms=baseline * latency)
    report = gate.verify_package_regression(device_samples=[sample])
    if reason is None:
        assert report["perf_status"] == "PASSED"
    else:
        assert report["verdict"] == "FAILED"
        assert report["findings"] == [{"sample": 0, "reason": reason}]


def test_leakage():
    def leaking(q, k, v, **kwargs):
        return block_sparse_sdpa(q, k, v, **kwargs) + np.sum(k) * 0

    report = gate.verify_package_regression(attention=leaking)
    assert report["verdict"] == "FAILED"
    assert report["checks"]["EXACT_FP16_masked_nan"] == "FAILED"


def test_corrupted_output():
    def shifted(*args, **kwargs):
        return block_sparse_sdpa(*args, **kwargs) + 0.125

    report = gate.verify_package_regression(attention=shifted)
    assert report["verdict"] == "FAILED"
    assert report["checks"]["EXACT_BF16"] == "FAILED"


def test_cli_rejects_invalid_latency(tmp_path):
    samples = tmp_path / "samples.json"
    samples.write_text('[{"latency_ms": 0}]')
    assert verify(["--device-samples", str(samples), "--out", str(tmp_path / "report")]) == 2


@pytest.mark.parametrize(("payload", "reason"), [
    ([], "MISSING_DEVICE_SAMPLES"),
    (None, "MISSING_DEVICE_SAMPLES"),
    ({}, "INVALID_DEVICE_SAMPLES"),
    ([5], "INVALID_SAMPLE"),
    ([dict(latency_ms=1, sparsity_pct=80, arch=[], profile={})], "INVALID_SAMPLE"),
])
def test_cli_rejects_invalid_samples(tmp_path, payload, reason):
    samples, output = (tmp_path / name for name in ("samples.json", "report.json"))
    samples.write_text(json.dumps(payload), encoding="utf-8")
    assert verify(["--device-samples", str(samples), "--out", str(output)]) == 2
    report = json.loads(output.read_bytes())
    assert report["verdict"] == "FAILED"
    assert report["perf_status"] != "PASSED"
    assert report["findings"][0]["reason"] == reason


def test_unknown_baseline_fails_closed():
    sample = dict(arch="sm_89", profile="wan22_480p", sparsity_pct=80, precision="fp16",
                  path="unknown", latency_ms=1)
    report = gate.verify_package_regression(device_samples=[sample])
    assert report["perf_status"] == "FAILED"
    assert report["findings"] == [{"sample": 0, "reason": "MISSING_BASELINE"}]


def test_readme():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    for term in ("block_sparse_sdpa", "patch_video_dit_attention", "NODE_CLASS_MAPPINGS",
                 "sm_86", "sm_89", "L4", "RTX 3090", "Honest caveats", "VBench", "1.88"):
        assert term in readme
    assert not re.search(r"-[O][0-9]|[\w.+-]+@[\w.-]+\.[a-z]+|(?:^|[\s`])/[\w.-]+/", readme)
    assert not re.search(r"\b(?:nvi[d]ia|alib[a]ba|w[a]n(?:22|\s*2\.2))\b", readme, re.I)


def _python(code, cwd, *paths):
    """The JSON printed by code in a new interpreter that searches the given paths first."""
    env = {key: value for key, value in os.environ.items() if key != "BSA3D_NATIVE_ROOT"}
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=cwd, env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _write_tree(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


# setuptools and torch are not test dependencies; these stand in for what is called.
SETUPTOOLS = {
    "setuptools/__init__.py": "def setup(**kwargs): raise AssertionError('setup() on import')",
    "setuptools/command/__init__.py": "",
    "setuptools/command/build_py.py": """
class build_py:
    def run(self): self.ran = True
    def get_outputs(self, include_bytecode=True): return [f"base-{include_bytecode}"]
""",
}
BUILD = """
import json, sys
import setup
kwargs = setup.build_setup_kwargs()
command = kwargs["cmdclass"].pop("build_py")()
command.build_lib = "lib"
command.run()
print(json.dumps([kwargs, command.ran, command.get_outputs(include_bytecode=False)]))
"""


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    """A build_lib without the top-level comfyui_nodes, and what the build command said."""
    work = tmp_path_factory.mktemp("wheel")
    source = ROOT / "src" / PACKAGE
    before = set(source.rglob("*"))
    said = _python(BUILD, work, _write_tree(work / "stubs", SETUPTOOLS), ROOT)
    assert set(source.rglob("*")) == before
    for path in source.glob("*.py"):
        shutil.copyfile(path, work / "lib" / PACKAGE / path.name)
    return work / "lib", said


def test_cmake_minimum_is_ubuntu_22_04():
    text = (ROOT / "native/CMakeLists.txt").read_text()
    assert text.splitlines()[0] == "cmake_minimum_required(VERSION 3.22)"
    assert '"86;89"' in text and "-O${BSA3D_OPT_LEVEL}" in text
    assert not re.search(r"-O\d", text)


def test_build_py_bundles_assets(wheel):
    lib, (kwargs, ran, outputs) = wheel
    assert ran
    assert kwargs == {
        "cmdclass": {}, "packages": [PACKAGE, "comfyui_nodes"],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", "comfyui_nodes": "comfyui_nodes"},
    }
    bundled = lib / PACKAGE / "_native"
    sources = {*cuda_build.V4_SOURCES, *build_gate.NATIVE_SOURCES}
    copies = {str(path.relative_to(bundled)) for path in bundled.rglob("*") if path.is_file()}
    assert copies == sources
    for name in sources:
        assert (bundled / name).read_bytes() == (ROOT / "native" / name).read_bytes()
    nodes = "blocksparse_attn3d_nodes.py"
    copy = lib / PACKAGE / "_comfyui_nodes" / nodes
    assert copy.read_bytes() == (ROOT / "comfyui_nodes" / nodes).read_bytes()
    written = {path for top in (bundled, copy.parent) for path in top.rglob("*") if path.is_file()}
    assert outputs[0] == "base-False"
    assert len(outputs) == len(written) + 1
    assert {lib.parent / name for name in outputs[1:]} == written
    assert cuda_build.build_v4_cuda_manifest(bundled) == cuda_build.build_v4_cuda_manifest()


def test_sdist_manifest():
    lines = (ROOT / "MANIFEST.in").read_text().splitlines()
    assert lines == ["include LICENSE README.md", "recursive-include native *",
                     "recursive-include comfyui_nodes *.py"]


def test_bundled_sources_pass_the_build_gate(wheel):
    bundled = wheel[0] / PACKAGE / "_native"
    report = build_gate.run_build_gate(native_root=bundled)
    assert report.verdict is build_gate.GateVerdict.HOST_VERIFIED, report.diagnostics
    assert list(report.stages) == list(build_gate.StageId)
    assert report.library_path.is_file()


INSTALLED = """
import json
import blocksparse_attn3d as pkg
root = pkg.cuda_build.resolve_native_root()
try:
    pkg.plan_cuda_build("86;89", build_dir=root / "build")
except ValueError as error:
    refusal = str(error)
nodes = pkg._load_comfyui_node_mappings()
print(json.dumps([
    str(root), str(pkg.build_gate._resolve_default_native_root()), refusal,
    nodes["IxiBlockSparse3DMaskConfig"].__module__,
    pkg.regression_gate.verify_package_regression()["verdict"],
    pkg.build_v4_cuda_manifest().decode(),
]))
"""


def test_installed_package_uses_bundled_assets(wheel, tmp_path):
    lib = wheel[0]
    native = str(lib.resolve() / PACKAGE / "_native")
    # The environment running the tests may have the package, and so these nodes, installed.
    absent = _write_tree(tmp_path / "absent", {
        "comfyui_nodes.py": "raise ModuleNotFoundError('comfyui_nodes')\n"})
    assert _python(INSTALLED, tmp_path, absent, lib) == [
        native, native, "build_dir is in the source tree",
        f"{PACKAGE}._comfyui_nodes.blocksparse_attn3d_nodes", "PASSED",
        cuda_build.build_v4_cuda_manifest().decode(),
    ]


def test_native_root_precedence(wheel, monkeypatch, tmp_path):
    monkeypatch.delenv("BSA3D_NATIVE_ROOT", raising=False)
    checkout, bundled = ROOT / "native", wheel[0] / PACKAGE / "_native"
    assert build_gate._resolve_default_native_root() == checkout
    assert cuda_build.resolve_native_root() == checkout
    monkeypatch.setenv("BSA3D_NATIVE_ROOT", str(bundled))
    assert cuda_build.resolve_native_root() == bundled
    assert cuda_build.resolve_native_root(tmp_path) == tmp_path
    for inside in (checkout, bundled / "build"):
        with pytest.raises(ValueError, match="source tree"):
            cuda_build.plan_cuda_build("89", build_dir=inside)


def test_native_root_in_tmpdir_allows_the_default_build_dir(monkeypatch, tmp_path):
    root = tmp_path / "native"
    monkeypatch.setattr(cuda_build.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("BSA3D_NATIVE_ROOT", str(root))
    plan = cuda_build.plan_cuda_build("89")
    assert str(tmp_path.resolve() / "bsa3d_v4_build") in plan.commands[0]
    for inside in (root, root / "build"):
        with pytest.raises(ValueError, match="source tree"):
            cuda_build.plan_cuda_build("89", build_dir=inside)


# As in PyTorch 2.6 on sm_89, a 64-token mask needs max_autotune whatever kernel_options say.
TORCH = {
    "torch/__init__.py": """
from types import SimpleNamespace
LOG, float16, int32 = [], "float16", "int32"
class Tensor:
    device = "cuda:0"
    def __init__(self, shape, dtype, data=None):
        self.shape, self.dtype, self.data = tuple(shape), dtype, data
    def to(self, device):
        LOG.append("to")
        return self
class Event:
    def __init__(self, enable_timing): pass
    def record(self): LOG.append("record")
    def synchronize(self): pass
    def elapsed_time(self, stop): return 1.0
class Generator:
    def __init__(self, device): pass
    def manual_seed(self, seed): return self
def randn(shape, device, dtype, generator): return Tensor(shape, dtype)
def full(shape, value, dtype, device): return Tensor(shape, dtype)
def from_numpy(x):
    LOG.append("from_numpy")
    return Tensor(x.shape, str(x.dtype), x)
def compile(function, options):
    return lambda *args, **kwargs: function(*args, compiled=options, **kwargs)
cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (8, 9), Event=Event)
""",
    "torch/nn/__init__.py": """
from types import SimpleNamespace
functional = SimpleNamespace(scaled_dot_product_attention=lambda q, k, v: None)
""",
    "torch/nn/attention/__init__.py": """
from contextlib import nullcontext as sdpa_kernel
from types import SimpleNamespace
SDPBackend = SimpleNamespace(FLASH_ATTENTION=0)
""",
    "torch/nn/attention/flex_attention.py": """
import torch
REJECTS = []
class BlockMask:
    @staticmethod
    def from_kv_blocks(counts, indices, BLOCK_SIZE): return BLOCK_SIZE
def flex_attention(q, k, v, block_mask, compiled, kernel_options=None):
    if not compiled.get("max_autotune"):
        raise ValueError("Q and KV block size must be divisible by BLOCK_M and BLOCK_N")
    if kernel_options and REJECTS:
        raise REJECTS[0]("kernel_options")
    torch.LOG.append(["flex", block_mask, kernel_options])
""",
}
LIVE = """
import json
import torch
import blocksparse_attn3d as pkg
from torch.nn.attention import flex_attention
def attend(q, k, v, *, indptr, indices, backend):
    pkg.validate_csr_indices(indptr.data, indices.data, 256, 256)
    torch.LOG.append(["sparse", q.shape, indptr.dtype, indices.dtype, indices.shape, backend])
pkg.sdpa.block_sparse_sdpa = attend
pkg.sdpa.load_v4_cuda_library = lambda: torch.LOG.append("load")
runs = []
for rejects, heads in ([], None), ([TypeError], 2), ([RuntimeError], 2), ([ValueError], 2):
    torch.LOG.clear()
    flex_attention.REJECTS[:] = rejects
    report = pkg.regression_gate.run_repro_benchmark("cuda_live", "medium_16k", heads=heads)
    runs.append([report, list(torch.LOG)])
print(json.dumps(runs))
"""


def test_live_benchmark_times_only_attention(tmp_path):
    assert gate.PROFILES == {"medium_16k": 16384, "wan22_480p": 32760, "wan22_720p": 75600}
    assert gate.PROFILE_HEADS == {"medium_16k": 24, "wan22_480p": 40, "wan22_720p": 40}
    assert FLEX_EXACT64_KERNEL_OPTIONS == {"BLOCK_M": 64, "BLOCK_N": 64}
    runs = _python(LIVE, tmp_path, _write_tree(tmp_path / "stubs", TORCH), ROOT / "src")
    for index, (report, log) in enumerate(runs):
        heads, options = (2, None) if index else (24, FLEX_EXACT64_KERNEL_OPTIONS)
        assert report["live_status"] == "PASSED", report
        assert (report["heads"], report["flex_kernel_options"]) == (heads, options)
        sparse = ["sparse", [1, heads, 16384, 128], "int32", "int32", [256 * 51], "CUDA_V4_SM89"]
        first = log.index(sparse)
        assert "load" in log[:first]
        # One warm-up call, then five timed calls with nothing else between the events.
        assert log[first:first + 16] == [sparse, *["record", sparse, "record"] * 5]
        flex = ["flex", 64, options]
        assert log[-16:] == [flex, *["record", flex, "record"] * 5]


@pytest.mark.parametrize("heads", [0, -1, True, 2.0])
def test_bad_heads_are_rejected(heads):
    with pytest.raises(ValueError, match="heads"):
        gate.run_repro_benchmark(heads=heads)
