"""Run Lab 10 and reproduce every numerical table and chart."""

from pathlib import Path

import factorial
import optimise
import replications
import sensitivity
import warmup
from lab10 import figures, replay, tables
from lab10.common import ROOT, parser


def main():
    cli = parser(__doc__)
    cli.add_argument("--tables-only", action="store_true", help="Read existing results without repeating simulations")
    cli.add_argument("--update-report", action="store_true", help="Regenerate the marked tables in reports/lw10.md")
    cli.add_argument("--png-dir", type=Path, help="Also produce PNG charts for the submission document")
    args = cli.parse_args()
    if not args.tables_only:
        warmup.run(args.outdir, args.jobs)
        replications.run(args.outdir, args.jobs)
        _, runs = optimise.run(args.outdir, args.jobs)
        factorial.run(args.outdir, args.jobs, runs=runs)
        sensitivity.run(args.outdir, args.jobs)
        replay.run(args.outdir, args.jobs)
    report = ROOT / "reports" / "lw10.md" if args.update_report else None
    tables.write(args.outdir, report=report)
    figures.write(args.outdir, args.png_dir)
    print(f"Tables and charts: {args.outdir}")


if __name__ == "__main__":
    main()
