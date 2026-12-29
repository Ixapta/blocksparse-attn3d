"""Offline wheel and host bridge checks."""

import csv
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from base64 import urlsafe_b64encode
from dataclasses import replace
from email import message_from_bytes
from fractions import Fraction
from hashlib import sha256
from math import prod
from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from blocksparse_attn3d import (
    MODEL_PROFILES, ModelId, build_gate, cuda_build, engine_abi, masks, oracle, sdpa,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "blocksparse_attn3d"

builder_src = r'''
import runpy, shutil, sys, tomllib
from pathlib import Path
from pip._vendor.distlib.wheel import Wheel

stage, purelib, dist = map(Path, sys.argv[1:])
p = tomllib.loads((stage / "pyproject.toml").read_text())["project"]
setup = runpy.run_path(str(stage / "setup.py"), run_name="wheel_layout")
layout = setup["build_distribution_kwargs"]()
package = purelib / setup["PACKAGE"]

def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)

for name in layout["packages"]:
    for src in (stage / layout["package_dir"][name]).glob("*.py"):
        copy(src, purelib.joinpath(*name.split("."), src.name))
for name, src in setup["bundled_assets"]().items():
    copy(src, package / name)
(package / setup["NODES_INIT"]).write_text('"""Bundled copy of the ComfyUI nodes."""\n')

stem = package.name + "-" + p["version"]
info = purelib / (stem + ".dist-info")
copy(stage / "LICENSE", info / "LICENSE")
deps = "".join(f"Requires-Dist: {dep}\n" for dep in p["dependencies"])
(info / "METADATA").write_text(f"""Metadata-Version: 2.1
Name: {p["name"]}
Version: {p["version"]}
Summary: {p["description"]}
License: {p["license"]}
Requires-Python: {p["requires-python"]}
{deps}
""", encoding="utf-8")
dist.mkdir()
wheel = Wheel(stem)
wheel.dirname = str(dist)
wheel.build({"purelib": str(purelib)}, tags={"pyver": ["py3"], "abi": ["none"],
            "arch": ["any"]}, wheel_version=(1, 0))
'''

# Keep buffers live across rounds to detect aliasing.
bridge = '''
import json, sys, threading
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np

site, library = map(Path, sys.argv[1:])
names = {
    "IxiBlockSparse3DMaskConfig": "Ixapta 3D Block-Sparse Mask Config",
    "IxiBlockSparse3DAttentionPatcher": "Ixapta 3D Block-Sparse Attention Patcher",
}

def exercise(i, count, barrier):
    barrier.wait()
    import blocksparse_attn3d as pkg
    from blocksparse_attn3d import comfyui_nodes as nodes, engine_abi, oracle
    mod = nodes.blocksparse_attn3d_nodes
    root = site / "blocksparse_attn3d"
    origins = {}
    for m in (pkg, engine_abi, pkg.masks, pkg.sdpa, pkg.cuda_build, oracle, nodes, mod):
        path = Path(m.__file__).resolve()
        assert path.is_file() and path.is_relative_to(root)
        origins[m.__name__] = str(path.relative_to(site.parent))
    assert pkg.__version__ == "0.1.0"
    assert pkg.cuda_build.resolve_native_root() == root / "_native"
    assert mod.__name__ == pkg.__name__ + ".comfyui_nodes.blocksparse_attn3d_nodes"
    classes, labels = nodes.NODE_CLASS_MAPPINGS, nodes.NODE_DISPLAY_NAME_MAPPINGS
    expected = {k: getattr(mod, k) for k in names}
    assert all(cls.__module__ == mod.__name__ for cls in expected.values())

    def check_mappings():
        assert nodes.NODE_CLASS_MAPPINGS is classes is mod.NODE_CLASS_MAPPINGS
        assert nodes.NODE_DISPLAY_NAME_MAPPINGS is labels is mod.NODE_DISPLAY_NAME_MAPPINGS
        assert classes == expected and labels == names

    check_mappings()
    lib = engine_abi.load_host_library(library)
    engine_abi.verify_library(lib)
    family = pkg.MaskFamily(("STA", "SSTA", "RADIAL", "VSA")[i])
    seed = 8 + i
    live, buffers, outputs = [], [], []
    for _ in range(count):
        config, patcher = (classes[key]() for key in names)
        live.extend((config, patcher))
        assert config.FUNCTION == "build_config" and patcher.FUNCTION == "patch_model"
        assert callable(patcher.patch_model)
        cfg, = config.build_config(mask_family=family, backend="NUMPY_REFERENCE")
        assert cfg.mask_family is family and cfg.backend is pkg.ExecutionBackend.NUMPY_REFERENCE
        work = oracle.make_oracle_workload(pkg.MODEL_PROFILES[pkg.ModelId.WAN_2_1],
            family, (3, 5, 7), (2, 2, 4), head_count=1, seed=seed)
        mask = oracle.workload_mask(work)
        assert mask.block_count == 12 and len(mask.indices) == 26
        call = engine_abi.make_native_call(work, mask)
        buffers.extend((work.q, work.k, work.v, work.q_norm.weight, work.q_norm.bias,
                        work.k_norm.weight, work.k_norm.bias, *call.arrays.values()))
        barrier.wait()
        out = engine_abi.native_attention(lib, work, mask)
        assert out.shape == (1, 105, 128) and out.dtype == np.float32 and np.isfinite(out).all()
        report = oracle.verify_blocksparse_oracle(work, mask, out, pkg.Precision.FP32)
        assert report.l_inf <= 1e-6 and report.cos_sim >= 0.999995
        outputs.append(out)
        check_mappings()
    return SimpleNamespace(classes=classes, labels=labels, live=live, buffers=buffers, seed=seed,
        outputs=outputs, lib=lib, origins=origins, report=report, work=work, mask=mask)
'''

probe = bridge + '''
from dataclasses import replace
import pytest
from blocksparse_attn3d import cuda_build, engine_abi, oracle

with pytest.raises(ModuleNotFoundError) as missing:
    import comfyui_nodes
assert missing.value.name == "comfyui_nodes"
serial = [exercise(i, 2, threading.Barrier(1)) for i in range(4)]
digests = []
for i, trial in enumerate(serial):
    a, b = trial.outputs
    data = a.tobytes()
    assert data == b.tobytes()
    (site.parent / f"{i}.bin").write_bytes(data)
    digests.append(sha256(data).hexdigest())

first = serial[0]
w, mask = first.work, first.mask
assert w.family is oracle.MaskFamily.STA
with pytest.raises(ValueError, match="L_inf"):
    oracle.verify_blocksparse_oracle(w, mask, first.outputs[0] + 0.01, oracle.Precision.FP32)
for key in "qkv":
    for axis in range(3):
        bad = np.delete(getattr(w, key), -1, axis=axis)
        with pytest.raises(ValueError, match="Q, K and V"):
            engine_abi.make_native_call(replace(w, **{key: bad}), mask)
with pytest.raises(ValueError, match="mask grid"):
    engine_abi.make_native_call(w, oracle.workload_mask(replace(w, grid=(5, 3, 7))))
print(json.dumps(dict(origins=first.origins, manifest=cuda_build.build_v4_cuda_manifest().decode(),
    abi_version=first.lib.bsa_abi_version(), l_inf=first.report.l_inf,
    cos_sim=first.report.cos_sim, seed=first.seed, output_digests=digests), allow_nan=False))
'''

parallel = bridge + '''
from concurrent.futures import ThreadPoolExecutor

barrier = threading.Barrier(4, timeout=5)
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(exercise, i, 8, barrier) for i in range(4)]
    results = [f.result(timeout=10) for f in futures]

digests = []
for i, r in enumerate(results):
    assert r.classes is results[0].classes and r.labels is results[0].labels
    baseline = (site.parent / f"{i}.bin").read_bytes()
    assert len(r.outputs) == 8 and all(a.tobytes() == baseline for a in r.outputs)
    digests.append(sha256(r.outputs[0].tobytes()).hexdigest())
assert len({id(x) for r in results for x in r.live}) == 64
assert len({id(r.lib) for r in results}) == 4
spans = sorted((a.ctypes.data, a.ctypes.data + a.nbytes)
               for r in results for a in r.buffers + r.outputs)
assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
print(json.dumps(dict(workers=len(results), rounds=sum(len(r.outputs) for r in results),
                      digests=digests)))
'''


def _check_masks():
    rng = random.Random(8008)
    unit = (1, 1, 1)
    valid = rejected = 0

    def check(family, grid, block, target=None):
        nonlocal valid
        shape = tuple((s + b - 1) // b for s, b in zip(grid, block))
        n = prod(shape)
        if target is None:
            target = Fraction(rng.randint(4*n, 4*n*n), 4*n*n)
        nnz = int(n * n * target + Fraction(1, 2))
        a, b = (masks.build_block_csr_mask(family, grid, block, target) for _ in range(2))
        report = masks.validate_block_csr(a)
        assert report == masks.validate_block_csr(b)
        assert (a.family, a.grid, a.block_shape, a.density_target) == (family, grid, block, target)
        assert a.digest == b.digest
        for key in ("indptr", "indices", "block_token_counts"):
            x, y = getattr(a, key), getattr(b, key)
            assert not x.flags.writeable and not y.flags.writeable
            assert x.tobytes() == y.tobytes()
        ptr, cols, counts = a.indptr, a.indices, a.block_token_counts
        assert a.block_count == report.block_count == n and len(ptr) == n + 1
        assert ptr[0] == 0 and ptr[-1] == len(cols) == report.nnz == nnz
        assert np.all(np.diff(ptr) > 0) and np.all((0 <= cols) & (cols < n))
        assert report.block_density == Fraction(nnz, n*n)
        assert np.all(counts > 0) and counts.sum() == prod(grid)
        tokens = [[] for _ in range(n)]
        for t, coord in enumerate(np.ndindex(grid)):
            owner = tuple(x // s for x, s in zip(coord, block))
            tokens[np.ravel_multi_index(owner, shape)].append(t)
        assert counts.tolist() == list(map(len, tokens))
        assert [x.tolist() for x in masks.block_token_lists(a)] == tokens
        pairs = 0
        for i in range(n):
            row = cols[ptr[i]:ptr[i+1]]
            assert i in row and np.all(np.diff(row) > 0)
            pairs += sum(len(tokens[i]) * len(tokens[j]) for j in row)
        assert report.token_density == Fraction(pairs, prod(grid)**2)
        valid += 1
        return a

    def reject(a, **changes):
        nonlocal rejected
        bad = replace(a, **changes)
        if "digest" not in changes:
            digest = masks.mask_digest(bad.grid, bad.block_shape, bad.indptr,
                                       bad.indices, bad.block_token_counts)
            bad = replace(bad, digest=digest)
        pytest.raises(ValueError, masks.validate_block_csr, bad)
        rejected += 1

    mutations = list(range(8)) * 8
    rng.shuffle(mutations)
    for family in masks.MaskFamily:
        for _ in range(16):
            grid, block = (tuple(rng.randint(1, bound) for _ in unit) for bound in (4, 5))
            a = check(family, grid, block)
            idx, ptr = a.indices.copy(), a.indptr.copy()
            changes = (
                dict(indices=np.r_[-1, idx[1:]]), dict(indices=np.r_[a.block_count, idx[1:]]),
                dict(indptr=ptr*0, indices=idx[:0]), dict(indptr=ptr[:-1]),
                dict(indptr=np.r_[1, ptr[1:]]), dict(indptr=np.r_[ptr[:-1], len(idx)+1]),
                dict(grid=(0, *grid[1:])), dict(block_shape=(-1, *block[1:])),
            )
            reject(a, **changes[mutations.pop()])
    assert valid == rejected == 64
    counts = dict(generated_valid=valid, generated_rejected=rejected)

    sta, line = masks.MaskFamily.STA, (1, 1, 3)
    check(sta, unit, unit, Fraction(1))
    check(sta, (2, 3, 4), (5, 5, 5), Fraction(1))
    check(sta, (3, 3, 3), (2, 2, 2), Fraction(17, 128))
    diagonal = check(sta, line, unit, Fraction(1, 3))
    dense = check(sta, line, unit, Fraction(1))
    reject(diagonal, indptr=np.array([0, 0, 2, 3]))
    reject(diagonal, indices=np.array([1, 1, 2]))
    for row in ([0, 1, 1], [1, 0, 2]):
        idx = dense.indices.copy()
        idx[:3] = row
        reject(dense, indices=idx)
    reject(dense, indptr=np.array([0, 4, 3, 9]))
    reject(dense, block_token_counts=dense.block_token_counts + 1)
    reject(dense, digest="0"*64)
    for axes in (unit[:2], unit + (1,), (1, 0, 1), (1, 1, -1)):
        for grid, block in ((axes, unit), (unit, axes)):
            pytest.raises(ValueError, masks.build_block_csr_mask, sta, grid, block, Fraction(1))
            rejected += 1
    for target in (0.5, Fraction(-1), Fraction(0), Fraction(2), Fraction(1, 9)):
        pytest.raises(ValueError, masks.build_block_csr_mask, sta, line, unit, target)
        rejected += 1
    return dict(valid=valid, rejected=rejected, **counts)


def _check_attention():
    q = np.zeros((1, 65, 8), np.float32)
    k, v = q.copy(), np.ones_like(q)
    v[:, 64] = 3
    mask = np.array([[True, False], [False, False]])
    expected = np.ones_like(q)
    expected[:, 64] = 0

    def attend(inputs=(q, k, v), **kwargs):
        return sdpa.block_sparse_sdpa(*inputs, precision=sdpa.AttentionPrecision.EXACT_FP32,
            backend=sdpa.ExecutionBackend.NUMPY_REFERENCE, **kwargs)

    ptr, idx = sdpa.validate_csr_indices([0, 1, 1], [0], 2, 2)
    assert ptr.dtype == idx.dtype == np.int32
    assert np.array_equal(attend(mask=mask), expected)
    assert np.array_equal(attend(indptr=ptr, indices=idx), expected)
    assert np.array_equal(attend(mask=np.zeros_like(mask)), np.zeros_like(q))
    for p, c in [(ptr, [-1]), (ptr, [2]), ([0, 2, 2], [1, 0]), ([0, 2, 2], [0, 0]),
                 ([1, 1, 1], idx), ([0, 2, 1], idx), ([0, 1], idx), ([0, 1, 2], idx)]:
        pytest.raises(ValueError, sdpa.validate_csr_indices, p, c, 2, 2)
        pytest.raises(ValueError, attend, indptr=p, indices=c)
    with pytest.raises(ValueError, match="block mask"):
        attend(mask=mask[:1])
    with pytest.raises(ValueError, match="block_size"):
        attend(mask=mask, block_size=32)
    with pytest.raises(ValueError, match="token shape"):
        attend((q[:, :0], k[:, :0], v[:, :0]), mask=mask[:0, :0])
    with pytest.raises(ValueError, match="token shapes differ"):
        attend((q, k, v[:, :-1]), mask=mask)


def test_packaging_release(tmp_path):
    deadline = monotonic() + 44
    env = os.environ.copy()
    for key in "PYTHONPATH PYTHONHOME PYTHONOPTIMIZE BSA3D_NATIVE_ROOT BSA3D_V4_LIBRARY".split():
        env.pop(key, None)
    for key in ("TMPDIR", "HOME", "XDG_CACHE_HOME"):
        (tmp_path / key).mkdir()
        env[key] = str(tmp_path / key)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PIP_NO_INDEX="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1", PIP_CONFIG_FILE=os.devnull,
               ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
               UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1")

    def run(argv, cwd=tmp_path, seeded=False, **extra):
        remaining = deadline - monotonic()
        assert remaining > 0
        result = subprocess.run(argv, env=env | extra, cwd=cwd, timeout=remaining,
                                capture_output=True, text=True)
        assert (result.returncode > 0 if seeded else result.returncode == 0), (
            argv[0], result.returncode, result.stdout, result.stderr)
        return result

    stage, purelib, dist, site = (tmp_path / d for d in ("project", "purelib", "dist", "site"))
    sources = {*build_gate.NATIVE_SOURCES, *cuda_build.V4_SOURCES}
    assets = {f"{PACKAGE}/_native/{s}": ROOT / "native" / s for s in sources}
    for src in (ROOT / "comfyui_nodes").glob("*.py"):
        assets[f"{PACKAGE}/comfyui_nodes/{src.name}"] = src
    node = "comfyui_nodes/blocksparse_attn3d_nodes.py"
    assets[f"{PACKAGE}/_{node}"] = ROOT / node
    for src in (ROOT / "src" / PACKAGE).glob("*.py"):
        assets[f"{PACKAGE}/{src.name}"] = src
    inputs = "pyproject.toml setup.py MANIFEST.in README.md LICENSE".split()
    for src in {*assets.values(), *(ROOT / name for name in inputs)}:
        target = stage / src.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    tools_python = tmp_path / "tools/bin/python"
    run([sys.executable, "-I", "-B", "-m", "venv", str(tmp_path / "tools")])
    run([str(tools_python), "-I", "-B", "-c", builder_src, str(stage), str(purelib), str(dist)])
    wheel_path, = dist.glob("*.whl")
    stem = f"{PACKAGE}-0.1.0"
    assert wheel_path.name == stem + "-py3-none-any.whl"
    info = stem + ".dist-info/"
    with zipfile.ZipFile(wheel_path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert set(names) == {*assets, f"{PACKAGE}/_comfyui_nodes/__init__.py",
                              *(info + s for s in ("METADATA", "WHEEL", "RECORD", "LICENSE"))}
        pkg_info = message_from_bytes(archive.read(info + "METADATA"))
        assert pkg_info["Name"] == "blocksparse-attn3d"
        assert pkg_info["Version"] == "0.1.0" and pkg_info["Requires-Python"] == ">=3.12"
        assert pkg_info.get_all("Requires-Dist") == ["numpy>=2.0"]
        tags = message_from_bytes(archive.read(info + "WHEEL"))
        assert tags["Wheel-Version"] == "1.0" and tags["Root-Is-Purelib"] == "true"
        assert tags.get_all("Tag") == ["py3-none-any"]
        assert archive.read(info + "LICENSE") == (ROOT / "LICENSE").read_bytes()
        wheel_record = list(csv.reader(archive.read(info + "RECORD").decode().splitlines()))
        assert sorted(row[0] for row in wheel_record) == sorted(names)
        for name, digest, size in wheel_record:
            if name == info + "RECORD":
                assert digest == size == ""
            else:
                data = archive.read(name)
                encoded = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
                assert digest == "sha256=" + encoded and size == str(len(data))
        for name, src in assets.items():
            assert archive.read(name) == src.read_bytes()

    run([str(tools_python), "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
         "--no-cache-dir", "install", "--no-index", "--no-deps", "--no-build-isolation",
         "--no-compile", "--target", str(site), str(wheel_path)])
    for name, src in assets.items():
        assert (site / name).read_bytes() == src.read_bytes()
    assert not (site / "comfyui_nodes").exists()

    gxx = shutil.which("g++")
    assert gxx
    Host = build_gate.HostVariant

    def compile_host(variant):
        output = tmp_path / variant.value
        cmd = list(build_gate.host_command(gxx, variant, 1, str(output)))
        cmd[cmd.index(build_gate.optimization_flag(1))] = "-O2"
        assert [x for x in cmd if x.startswith("-O")] == ["-O2"]
        assert {"-std=c++20", "-ffp-contract=off", "src/host_engine.cpp"} <= set(cmd)
        assert cmd[cmd.index("-I") + 1] == "include"
        assert ("-DBSA_SELFCHECK_SEEDED_OOB" in cmd) == (variant is Host.SEEDED_SELF_CHECK)
        if variant is Host.LIBRARY:
            assert {"-shared", "-fPIC"} <= set(cmd) and not any("sanitize" in x for x in cmd)
        else:
            cmd.append("-no-pie")
            assert {"-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-fno-sanitize-recover=all", "-DBSA_SELFCHECK"} <= set(cmd)
        run(cmd, cwd=site / PACKAGE / "_native")
        return output

    ordinary = run([compile_host(Host.SELF_CHECK)])
    clean = ordinary.stdout.strip() == "BSA_SELFCHECK_OK" and not ordinary.stderr
    assert clean, ordinary
    seeded = run([compile_host(Host.SEEDED_SELF_CHECK)], seeded=True)
    detected = "AddressSanitizer: heap-buffer-overflow" in seeded.stderr
    assert detected, seeded.stderr
    library_path = compile_host(Host.LIBRARY)

    def installed(script):
        numpy_site = Path(np.__file__).resolve().parent.parent
        result = run([sys.executable, "-B", "-P", "-S", "-c", script, str(site), str(library_path)],
                     PYTHONPATH=os.pathsep.join((str(site), str(numpy_site))))
        return json.loads(result.stdout)

    serial = installed(probe)
    assert serial.pop("manifest").encode() == cuda_build.build_v4_cuda_manifest(ROOT / "native")
    assert len(set(serial["output_digests"])) == 4

    # Compare raw ABI, checkout bridge and installed output.
    lib = engine_abi.load_host_library(library_path)
    w = oracle.make_oracle_workload(MODEL_PROFILES[ModelId.WAN_2_1], masks.MaskFamily.STA,
                                    (3, 5, 7), (2, 2, 4), 1, 8)
    mask = oracle.workload_mask(w)
    call = engine_abi.make_native_call(w, mask)
    req = call.request
    assert (req.block_count, req.nnz) == (12, 26)
    assert lib.bsa_host_attention(req) == 0
    out = engine_abi.native_attention(lib, w, mask)
    assert call.out.tobytes() == out.tobytes() == (tmp_path / "0.bin").read_bytes()
    report = oracle.verify_blocksparse_oracle(w, mask, out, oracle.Precision.FP32)
    assert report.l_inf <= 1e-6 and report.cos_sim >= 0.999995

    cases = _check_masks()
    _check_attention()
    workers = installed(parallel)
    assert workers["workers"] == 4 and workers["rounds"] == 32
    assert workers["digests"] == serial["output_digests"]

    witness = dict(wheel=wheel_path.name, wheel_sha256=sha256(wheel_path.read_bytes()).hexdigest(),
                   verified_assets=len(assets), ordinary_returncode=ordinary.returncode,
                   seeded_returncode=seeded.returncode, clean=clean, detected=detected,
                   mask_seed=8008, masks=cases, **serial, **workers)
    path = tmp_path / "packaging_release_witness.json"
    assert not path.exists()
    path.write_text(json.dumps(witness, sort_keys=True, allow_nan=False), encoding="utf-8")
    state_delta_observed = path.is_file() and path.stat().st_size > 0
    assert state_delta_observed and json.loads(path.read_text(encoding="utf-8")) == witness
    assert monotonic() < deadline
