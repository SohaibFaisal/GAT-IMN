"""Solve a FEAP-style 3D RVE deck and emit only homogenized stress CSV."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

if __package__:
    from .deck import read_deck
    from .materials import ConvergenceError
    from .solver import FEM
else:
    from deck import read_deck
    from materials import ConvergenceError
    from solver import FEM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("-o","--output",type=Path,help="CSV path, defaults to stdout")
    parser.add_argument("--imn-dir",type=Path)
    parser.add_argument("--dmn-dir",type=Path)
    parser.add_argument("--imn-order",choices=("abaqus","12-23-31"),default="abaqus",
                        help="Shear order used by the exported IMN D tensor")
    parser.add_argument("--plastic-law",choices=("linear","voce"),default="linear",
                        help="Hardening used by unqualified PLSS and PLAS MISES cards")
    parser.add_argument("--pair-tol",type=float,default=1e-7)
    parser.add_argument("--rtol",type=float,default=1e-8)
    parser.add_argument("--atol",type=float,default=1e-9)
    parser.add_argument("--max-iterations",type=int,default=35)
    parser.add_argument("--max-cutbacks",type=int,default=8)
    args = parser.parse_args()
    if (args.pair_tol<=0 or args.atol<0 or args.rtol<0 or args.max_iterations<1
            or args.max_cutbacks<0):
        parser.error("Invalid solver tolerance or iteration setting")
    if args.output and args.input.resolve()==args.output.resolve():
        parser.error("Input deck and output CSV must be different files")
    tmp = None
    try:
        model = read_deck(args.input,args.plastic_law)
        fem = FEM(model,{"deck":args.input.resolve(),"imn":args.imn_dir,"dmn":args.dmn_dir},
                  args.imn_order,args.pair_tol)
        with tempfile.SpooledTemporaryFile(mode="w+",newline="") as staged:
            out = csv.writer(staged,lineterminator="\n")
            out.writerow(("time","S11","S22","S33","S12","S23","S31"))
            for t,s in fem.solve(args.rtol,args.atol,args.max_iterations,args.max_cutbacks):
                out.writerow(f"{v:.12g}" for v in (t,*s))
            staged.seek(0)
            if args.output:
                with tempfile.NamedTemporaryFile(mode="w",dir=args.output.parent,
                                                 newline="",delete=False) as file:
                    tmp = Path(file.name)
                    for line in staged:
                        file.write(line)
                tmp.replace(args.output)
            else:
                for line in staged:
                    sys.stdout.write(line)
    except (ValueError,OSError,ConvergenceError) as error:
        parser.exit(1,f"Error: {error}\n")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__=="__main__":
    main()
