import shutil
import subprocess
from pathlib import Path

import setuptools

ROOT = Path(__file__).parent.resolve()

# Avoids duplication of requirements
with open(ROOT / "requirements.txt") as file:
    requirements = file.read().splitlines()

# Build the C++ causality-estimation binary as part of every setup.py
# invocation (sdist, wheel, editable install, ...). setuptools' build_meta
# backend re-executes this whole file as a script for each PEP 517 hook, so
# this module-level step fires uniformly for `pip install .`,
# `pip install -e .`, and `pip install git+<url>` alike -- no cmdclass
# plumbing needed, and it works identically whether pip's editable install
# ends up pointing straight back at this source tree or at a built wheel.
# Requires Eigen/Boost/OpenMP already installed on the host (see README.md),
# same system dependency the old manual `make all` step needed.
_binary = ROOT / "bin" / "calCausality"
subprocess.run(["make", "bin/calCausality"], cwd=ROOT, check=True)
_dest_dir = ROOT / "causal4" / "bin"
_dest_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(_binary, _dest_dir / "calCausality")

setuptools.setup(
    name="causal4",
    author="Kai Chen",
    author_email="kchen513@sjtu.edu.cn",

    version="0.1.0",
    url="https://github.com/NeoNeuron/causal4-core",

    description="Software package for studies of 4 causality measures (standalone causality-estimation core).",

    install_requires=requirements,
    packages=setuptools.find_packages(),
    package_data={"causal4": ["bin/calCausality"]},
    include_package_data=True,
    zip_safe=False,
)
