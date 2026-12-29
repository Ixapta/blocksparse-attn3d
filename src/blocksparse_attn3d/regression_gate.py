"""Release checks."""
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

class RegressionMode(StrEnum):
    OFFLINE_PARITY_ONLY = "offline_parity_only"
    WITH_DEVICE_SAMPLES = "with_device_samples"


class BenchmarkMode(StrEnum):
    OFFLINE_PLAN = "offline_plan"
    CUDA_LIVE = "cuda_live"


class GateCheckStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    DEVICE_NOT_EXECUTED = "DEVICE_NOT_EXECUTED"


def _freeze(paths, rows):
    return MappingProxyType({
        (profile, sparsity, dtype, path): ms
        for profile, sparsity, dtype, *timings in rows
        for path, ms in zip(paths, timings, strict=True) if ms is not None
    })


L4_BASELINE_PATHS = ("A", "B1", "B2", "dense_fa2", "flex_exact64", "sage_1_0_6")
L4_BASELINE_ROWS = (
    ("medium_16k", 70, "fp16", 17.963, 15.318, 13.157, 53.031, 41.734, 44.294),
    ("medium_16k", 80, "fp16", 12.54, 10.835, 9.504, 53.031, 30.739, 44.294),
    ("medium_16k", 90, "fp16", 6.782, 6.563, 6.275, 53.031, 18.45, 44.294),
    ("medium_16k", 70, "bf16", 17.481, 15.1, 13.152, None, None, None),
    ("medium_16k", 80, "bf16", 11.954, 10.723, 9.626, None, None, None),
    ("medium_16k", 90, "bf16", 6.402, 6.469, 6.329, None, None, None),
    ("wan22_480p", 70, "fp16", 119.481, 96.715, 75.852, 359.074, 287.709, 293.748),
    ("wan22_480p", 80, "fp16", 81.221, 67.106, 54.031, 359.074, 221.032, 293.748),
    ("wan22_480p", 90, "fp16", 41.604, 36.689, 31.697, 359.074, 131.307, 293.748),
    ("wan22_480p", 70, "bf16", 115.168, 96.039, 75.864, None, None, None),
    ("wan22_480p", 80, "bf16", 77.996, 66.563, 54.063, None, None, None),
    ("wan22_480p", 90, "bf16", 40.38, 36.807, 31.983, None, None, None),
    ("wan22_720p", 70, "fp16", 636.569, 502.556, 378.679, 1960.37, 1301.508, 1538.814),
    ("wan22_720p", 80, "fp16", 427.478, 337.948, 259.827, 1960.37, 922.016, 1538.814),
    ("wan22_720p", 90, "fp16", 216.222, 178.528, 141.336, 1960.37, 514.48, 1538.814),
    ("wan22_720p", 70, "bf16", 619.577, 497.114, 382.379, None, None, None),
    ("wan22_720p", 80, "bf16", 415.974, 337.274, 262.851, None, None, None),
    ("wan22_720p", 90, "bf16", 211.507, 176.519, 142.777, None, None, None),
)


RTX3090_BASELINE_PATHS = ("PathA_f16pv_fast", "dense_fa2", "flex_exact64")
RTX3090_BASELINE_ROWS = (
    ("wan22_480p", 70, "fp16", 74.058, 298.302, 197.042),
    ("wan22_480p", 80, "fp16", 49.055, 298.302, 147.865),
    ("wan22_480p", 90, "fp16", 24.652, 298.302, 86.199),
    ("wan22_480p", 70, "bf16", 76.656, 302.545, 196.239),
    ("wan22_480p", 80, "bf16", 51.482, 302.545, 148.027),
    ("wan22_480p", 90, "bf16", 26.206, 302.545, 86.687),
    ("wan22_720p", 70, "fp16", 424.499, 1642.031, 946.923),
    ("wan22_720p", 80, "fp16", 279.898, 1642.031, 649.754),
    ("wan22_720p", 90, "fp16", 137.175, 1642.031, 365.771),
    ("wan22_720p", 70, "bf16", 444.217, 1707.236, 977.364),
    ("wan22_720p", 80, "bf16", 293.215, 1707.236, 676.245),
    ("wan22_720p", 90, "bf16", 146.751, 1707.236, 384.456),
)

L4_BASELINES = _freeze(L4_BASELINE_PATHS, L4_BASELINE_ROWS)
RTX3090_BASELINES = _freeze(RTX3090_BASELINE_PATHS, RTX3090_BASELINE_ROWS)
PROFILES = {"medium_16k": 16384, "wan22_480p": 32760, "wan22_720p": 75600}
PROFILE_HEADS = {"medium_16k": 24, "wan22_480p": 40, "wan22_720p": 40}


def _sample_failure(sample, limit, tables):
    if not isinstance(sample, Mapping):
        return "INVALID_SAMPLE"
    latency = sample.get("latency_ms")
    if type(latency) not in (int, float):
        return "INVALID_LATENCY"
    if not 0 < latency < float("inf"):
        return "INVALID_LATENCY"
    arch, profile, sparsity, precision, path = (
        sample.get(field) for field in ("arch", "profile", "sparsity_pct", "precision", "path")
    )
    if type(sparsity) is not int:
        return "INVALID_SAMPLE"
    if not all(isinstance(value, str) for value in (arch, profile, precision, path)):
        return "INVALID_SAMPLE"
    baseline = tables.get(arch, {}).get((profile, sparsity, precision, path))
    if baseline is None:
        return "MISSING_BASELINE"
    if latency > baseline * (1 + limit / 100):
        return "LATENCY_REGRESSION"
    return None


def _performance(mode, samples, limit, tables):
    status = GateCheckStatus
    if samples is None:
        findings = []
        if mode is RegressionMode.WITH_DEVICE_SAMPLES:
            findings.append({"reason": "MISSING_DEVICE_SAMPLES"})
        return status.DEVICE_NOT_EXECUTED, findings
    if not isinstance(samples, (list, tuple)):
        return status.FAILED, [{"reason": "INVALID_DEVICE_SAMPLES"}]
    if not samples:
        return status.FAILED, [{"reason": "MISSING_DEVICE_SAMPLES"}]
    findings = []
    for index, sample in enumerate(samples):
        reason = _sample_failure(sample, limit, tables)
        if reason is not None:
            findings.append({"sample": index, "reason": reason})
    return (status.FAILED if findings else status.PASSED), findings


def verify_package_regression(mode=RegressionMode.OFFLINE_PARITY_ONLY, device_samples=None,
                              max_regression_pct=5.0, out_path=None, *, attention=None):
    """Run parity, leakage, adapter and optional latency checks."""
    from blocksparse_attn3d import _package_checks, _report

    mode = RegressionMode(mode)
    if not 0 <= max_regression_pct <= 5:
        raise ValueError("max_regression_pct must be between 0 and 5")
    checks, metrics = _package_checks(attention)
    baseline_tables = {"sm_89": L4_BASELINES, "sm_86": RTX3090_BASELINES}
    perf, findings = _performance(mode, device_samples, max_regression_pct, baseline_tables)
    status = GateCheckStatus
    verdict = status.PASSED if all(checks.values()) and not findings else status.FAILED
    return _report(dict(mode=mode, verdict=verdict, perf_status=perf, findings=findings,
                        checks={k: status.PASSED if v else status.FAILED for k, v in checks.items()},
                        metrics=metrics), out_path)


def run_repro_benchmark(mode=BenchmarkMode.OFFLINE_PLAN, profile="wan22_480p",
                        sparsity_pct=80, arch="sm_89", out_path=None, *, heads=None):
    """Write a benchmark plan or live timings; heads is for live runs, by default the profile's."""
    mode = BenchmarkMode(mode)
    if profile not in PROFILES or arch not in ("sm_86", "sm_89") or sparsity_pct not in (70, 80, 90):
        raise ValueError("unsupported benchmark profile, architecture or sparsity")
    heads = PROFILE_HEADS[profile] if heads is None else heads
    if type(heads) is not int or heads < 1:
        raise ValueError("heads must be a positive integer")
    from blocksparse_attn3d import _benchmark_details, _report

    details = _benchmark_details(mode, profile, PROFILES[profile], sparsity_pct, arch, heads=heads)
    return _report(details, out_path)
