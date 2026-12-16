# Installation

`pdif` is a Python package that drives a compiled C++ estimator, `calPDIF`.
`pip install` builds that binary for you, so you need a C++ compiler and three
C++ libraries before you install the package.

## 1. Install the C++ dependencies

The estimator uses [Eigen](https://eigen.tuxfamily.org) for linear algebra,
[Boost](https://www.boost.org) (`program_options` only) for its command line,
and OpenMP to process pairs in parallel.

::::{tab-set}

:::{tab-item} macOS
```bash
brew install boost eigen libomp
```

Apple Clang from the Xcode Command Line Tools is the compiler. It has no
built-in OpenMP, which is why `libomp` is needed. The `makefile` finds the
Homebrew paths of all three libraries on its own. Homebrew GCC is not needed and
is best avoided, since mixing its `libstdc++` with Homebrew's Boost (built
against `libc++`) can break the binary.
:::

:::{tab-item} Linux (Ubuntu)
```bash
sudo apt-get update
sudo apt-get install libeigen3-dev libboost-all-dev
```

GCC ships with OpenMP, so nothing else is needed.
:::

:::{tab-item} Windows (MSYS2)
Install [MSYS2](https://www.msys2.org/), then from an **MSYS2 MINGW64** shell:

```bash
pacman -S mingw-w64-x86_64-gcc mingw-w64-x86_64-make \
          mingw-w64-x86_64-boost mingw-w64-x86_64-eigen3
```

Only the MinGW-w64 toolchain is supported; native MSVC builds are not.
:::

::::

## 2. Install the package

```bash
pip install git+https://github.com/NeoNeuron/PDIF.git
```

For development, install from a clone in editable mode:

```bash
git clone https://github.com/NeoNeuron/PDIF.git
cd PDIF
pip install -e .
```

Both commands run `make bin/calPDIF` and copy the binary into the installed
package as `pdif/bin/calPDIF`. The Python dependencies (NumPy, SciPy, pandas,
scikit-learn, numba, matplotlib, seaborn, networkx, tqdm, joblib) are installed
at the same time. Any Python 3.9+ interpreter with prebuilt NumPy wheels works.

## 3. Check the installation

```python
import pdif
print(pdif.c_program, pdif.c_program.exists())
```

The second value must be `True`. If it is `False`, the compile step failed:
rerun `pip install` with `-v` to see the compiler output, which almost always
points to a missing Eigen, Boost or OpenMP header.

You can also call the binary directly:

```bash
"$(python -c 'import pdif; print(pdif.c_program)')" --help
```

## Building only the C++ estimator

To work on the C++ side without touching Python packaging, use the `makefile`
in the repository root:

```bash
make all -j      # builds bin/calPDIF
make debug -j    # same, with -DDEBUG
make clean       # removes bin/
```

## Building this documentation

The documentation is a Sphinx site using the
[PyData Sphinx Theme](https://pydata-sphinx-theme.readthedocs.io). It imports
`pdif` from the checkout and does not run the tutorials, so it needs neither a
compiler nor the binary:

```bash
pip install -r docs/requirements.txt
make -C docs html          # output in docs/_build/html
```

The tutorials are committed with their outputs. After editing one, re-execute
it (this does need the binary):

```bash
python docs/tutorials/execute.py
```
