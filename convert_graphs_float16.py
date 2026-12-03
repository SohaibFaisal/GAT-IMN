#!/usr/bin/env python3
"""Convert float64 arrays in GAT-IMN graph archives to float16."""

import argparse
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np


def convert_graph(source: Path, destination: Path, overwrite: bool) -> int | None:
    """Return the number of arrays converted, or None for a non-graph archive."""
    with ZipFile(source) as original:
        names = set(original.namelist())
        if not {"x.npy", "edge_index.npy"} <= names:
            return None

        if destination.exists() and not overwrite:
            raise FileExistsError(f"{destination} already exists (use --overwrite)")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, suffix=".npz", delete=False
        ) as temp:
            temporary_path = Path(temp.name)

        converted = 0
        try:
            with ZipFile(temporary_path, "w", compression=ZIP_DEFLATED) as output:
                for member in original.infolist():
                    array = None
                    if member.filename.endswith(".npy"):
                        with original.open(member) as stream:
                            try:
                                array = np.load(stream, allow_pickle=False)
                            except ValueError as error:
                                # Copy object metadata without deserializing it.
                                if str(error) != "Object arrays cannot be loaded when allow_pickle=False":
                                    raise

                    if array is not None and array.dtype.kind == "f" and array.dtype.itemsize == 8:
                        try:
                            with np.errstate(over="raise"):
                                half = array.astype(np.float16)
                        except FloatingPointError as error:
                            raise ValueError(f"{member.filename} contains values that overflow float16") from error
                        with output.open(member.filename, "w", force_zip64=True) as stream:
                            np.save(stream, half, allow_pickle=False)
                        converted += 1
                    else:
                        with original.open(member) as stream, output.open(
                            member.filename, "w", force_zip64=True
                        ) as target:
                            shutil.copyfileobj(stream, target)

            if overwrite:
                temporary_path.replace(destination)
            else:
                destination.hardlink_to(temporary_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    return converted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder", type=Path)
    parser.add_argument("output_folder", type=Path)
    parser.add_argument("--recursive", action="store_true", help="Include subfolders.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output copies.")
    args = parser.parse_args()
    source = args.input_folder.resolve()
    target = args.output_folder.resolve()
    if not source.is_dir():
        parser.error(f"Input folder does not exist: {source}")
    if target == source or target.is_relative_to(source):
        parser.error("Use an output folder outside the input folder.")

    candidates = source.rglob("*.npz") if args.recursive else source.glob("*.npz")
    graphs = failures = 0
    for path in sorted(candidates):
        if not path.is_file():
            continue
        relative_path = path.relative_to(source)
        destination = target / relative_path
        if destination.resolve().is_relative_to(source):
            print(f"Error: {destination} resolves inside the input folder.", file=sys.stderr)
            failures += 1
            continue
        try:
            count = convert_graph(path, destination, args.overwrite)
        except (OSError, ValueError, EOFError, RuntimeError, BadZipFile) as error:
            print(f"Error: {relative_path}: {error}", file=sys.stderr)
            failures += 1
            continue
        if count is not None:
            graphs += 1
            print(f"{relative_path}: {count} float64 array(s) converted")

    print(f"Graph archives written: {graphs}. Errors: {failures}.")
    return int(bool(failures) or not graphs)


if __name__ == "__main__":
    sys.exit(main())
