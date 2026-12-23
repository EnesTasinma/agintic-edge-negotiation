"""Command line: python -m sionna_sim {traces,bler} ..."""

import argparse


def main():
    ap = argparse.ArgumentParser(prog="python -m sionna_sim",
                                 description="NVIDIA Sionna radio-link simulations")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("traces", help="system-level simulation -> Mahimahi traces")
    t.add_argument("--out", default="traces")
    t.add_argument("--summary", default="results/sionna/traces-summary.json")
    t.add_argument("--scenarios", nargs="+", default=["near", "edge", "drive"])
    t.add_argument("--seconds", type=float, default=60.0)
    t.add_argument("--seed", type=int, default=7)

    b = sub.add_parser("bler", help="link-level 5G NR PUSCH BLER vs SNR")
    b.add_argument("--out", default="results/sionna/bler.json")
    b.add_argument("--mcs", type=int, nargs="+", default=[4, 9, 14, 19, 24])
    b.add_argument("--channel", choices=["awgn", "tdl"], default="awgn")
    b.add_argument("--perfect-csi", action="store_true",
                   help="receiver knows the channel (default: LS estimation from DMRS)")
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--max-batches", type=int, default=20)
    b.add_argument("--target-errors", type=int, default=100)
    b.add_argument("--seed", type=int, default=7)

    args = ap.parse_args()
    if args.cmd == "traces":
        from . import system_level
        system_level.main(args)
    else:
        from . import link_level
        link_level.main(args)


if __name__ == "__main__":
    main()
