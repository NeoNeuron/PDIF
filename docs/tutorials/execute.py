"""Execute the tutorial notebooks in place, so their outputs can be committed.

The documentation build does not run the notebooks (they call the compiled
calPDIF binary), so run this after changing a tutorial:

    python docs/tutorials/execute.py                 # all notebooks
    python docs/tutorials/execute.py 01_quickstart   # selected ones

Simulated data and estimation results go to docs/tutorials/data/, which is
git-ignored. Pass --clean to delete it first and recompute everything.

Needs nbformat, nbclient and a "python3" ipykernel kernel, all installed by
`pip install -r docs/requirements.txt`, plus the compiled calPDIF binary.
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="notebook names (default: all)")
    parser.add_argument("--clean", action="store_true", help="delete cached data first")
    parser.add_argument("--timeout", type=int, default=1200, help="per-cell timeout (s)")
    args = parser.parse_args()

    if args.clean:
        shutil.rmtree(HERE / "data", ignore_errors=True)

    if args.names:
        paths = [HERE / (Path(n).stem + ".ipynb") for n in args.names]
    else:
        paths = sorted(HERE.glob("[0-9]*.ipynb"))

    # Let the kernel import pdif from this checkout when it is not installed.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in [str(ROOT), os.environ.get("PYTHONPATH", "")] if p
    )
    os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
    # Progress bars from tqdm only clutter the stored outputs.
    os.environ.setdefault("TQDM_DISABLE", "1")

    for path in paths:
        start = time.time()
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=args.timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(HERE)}},
        )
        client.execute()
        for cell in nb.cells:
            cell.metadata.pop("execution", None)
        nbformat.write(nb, path)
        print(f"{path.name}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
