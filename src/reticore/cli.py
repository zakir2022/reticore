"""Command-line interface: ``reticore <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def _cmd_check(args) -> int:
    from .io import read_structure, validate

    bad = 0
    for path in args.files:
        rep = validate(read_structure(path, check=False))
        d = rep.to_dict()
        d["file"] = path
        print(
            json.dumps(d)
            if args.json
            else f"{'OK ' if rep.ok else 'BAD'} {path}  {rep.formula}  "
            f"min d = {rep.min_distance:.2f} A  " + "; ".join(rep.errors + rep.warnings)
        )
        bad += not rep.ok
    return 1 if bad else 0


def _cmd_sites(args) -> int:
    from .io import read_structure
    from .sites import find_sites, unique_sites

    atoms = read_structure(args.file)
    sites = find_sites(atoms)
    if not args.all:
        sites = unique_sites(atoms, sites)
    out = [s.to_dict() for s in sites]
    print(json.dumps(out, indent=2))
    return 0


def _cmd_carve(args) -> int:
    from .cluster import carve
    from .io import read_structure

    atoms = read_structure(args.file)
    f = carve(
        atoms,
        args.center,
        shells=args.shells,
        radius=args.radius,
        cap=None if args.cap == "none" else args.cap,
        charge=args.charge,
    )
    f.write(args.output)
    print(json.dumps(f.to_dict(), indent=2))
    return 0


def _cmd_collect(args) -> int:
    from .jobs import collect

    rows = collect(args.bundle)
    done = sum(r["status"] == "done" for r in rows)
    print(f"{len(rows)} jobs, {done} done; wrote results.json and results.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="reticore", description=__doc__)
    p.add_argument("--version", action="version", version=f"reticore {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="validate structure files")
    c.add_argument("files", nargs="+")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=_cmd_check)

    s = sub.add_parser("sites", help="list metal anchoring sites as JSON")
    s.add_argument("file")
    s.add_argument("--all", action="store_true", help="do not merge equivalent sites")
    s.set_defaults(func=_cmd_sites)

    k = sub.add_parser("carve", help="carve a capped cluster around an atom")
    k.add_argument("file")
    k.add_argument("center", type=int, help="index of the central atom")
    k.add_argument("-o", "--output", default="fragment.xyz")
    k.add_argument("--shells", type=int, default=3)
    k.add_argument("--radius", type=float)
    k.add_argument("--cap", choices=["H", "CH3", "none"], default="H")
    k.add_argument("--charge", type=int, default=0)
    k.set_defaults(func=_cmd_carve)

    r = sub.add_parser("collect", help="parse all jobs of a bundle")
    r.add_argument("bundle")
    r.set_defaults(func=_cmd_collect)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
