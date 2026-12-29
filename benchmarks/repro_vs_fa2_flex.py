"""Write the benchmark report. Exit 0 for a completed report, 2 on failure."""
import argparse
from tempfile import NamedTemporaryFile

from blocksparse_attn3d.regression_gate import (
    PROFILES, BenchmarkMode, GateCheckStatus, run_repro_benchmark,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=list(BenchmarkMode), default=BenchmarkMode.OFFLINE_PLAN)
    parser.add_argument("--profile", choices=PROFILES, default="wan22_480p")
    parser.add_argument("--arch", choices=("sm_86", "sm_89"), default="sm_89")
    parser.add_argument("--sparsity", type=int, choices=(70, 80, 90), default=80)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.out is None:
        with NamedTemporaryFile(prefix="bsa-benchmark-", suffix=".json", delete=False) as output:
            args.out = output.name
    report = run_repro_benchmark(
        mode=args.mode, profile=args.profile, sparsity_pct=args.sparsity, arch=args.arch,
        out_path=args.out,
    )
    print(args.out)
    if args.mode == BenchmarkMode.CUDA_LIVE and report["live_status"] != GateCheckStatus.PASSED:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
