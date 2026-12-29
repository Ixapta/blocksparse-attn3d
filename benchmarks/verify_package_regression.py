"""Write the release gate report. Exit 0 on pass and 2 on failure."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from blocksparse_attn3d.regression_gate import (
    GateCheckStatus, RegressionMode, verify_package_regression,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-samples", type=Path)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    samples = None
    mode = RegressionMode.OFFLINE_PARITY_ONLY
    if args.device_samples is not None:
        try:
            samples = json.loads(args.device_samples.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Cannot read device samples: {exc}", file=sys.stderr)
            return 2
        mode = RegressionMode.WITH_DEVICE_SAMPLES
    if args.out is None:
        with NamedTemporaryFile(prefix="bsa-gate-", suffix=".json", delete=False) as output:
            args.out = output.name
    report = verify_package_regression(mode, device_samples=samples, out_path=args.out)
    print(args.out)
    return 0 if report["verdict"] == GateCheckStatus.PASSED else 2


if __name__ == "__main__":
    raise SystemExit(main())
