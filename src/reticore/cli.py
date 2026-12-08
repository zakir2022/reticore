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


def _cmd_ml_dataset(args) -> int:
    from .ml.data import collect, write_dataset

    hold = {}
    for item in args.hold_out or []:
        key, _, vals = item.partition("=")
        hold[key] = vals.split(",")
    frames = collect(args.outputs, every=args.every, max_force=args.max_force)
    man = write_dataset(
        frames, args.output, valid=args.valid, test=args.test, hold_out=hold, seed=args.seed
    )
    for name, s in man["sets"].items():
        print(f"{name:5s} {s['n_frames']:6d} frames from {s['n_runs']:4d} runs  -> {s['file']}")
    return 0 if frames else 1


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

    d = sub.add_parser(
        "ml-dataset",
        help="training set (energies, forces) for ML potentials from GAMESS/VASP/QE outputs",
    )
    d.add_argument("outputs", nargs="+", help="output files or run directories")
    d.add_argument("-o", "--output", default="ml_dataset")
    d.add_argument("--every", type=int, default=1, help="keep every n-th ionic step")
    d.add_argument("--max-force", type=float, default=50.0, help="drop frames above (eV/A)")
    d.add_argument("--valid", type=float, default=0.1)
    d.add_argument("--test", type=float, default=0.1)
    d.add_argument(
        "--hold-out", action="append", metavar="KEY=V1,V2", help="e.g. metal=Mn (repeatable)"
    )
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=_cmd_ml_dataset)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
