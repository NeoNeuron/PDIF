# Command-line estimator

{class}`~pdif.pdif.CausalityEstimator` is a thin wrapper around the compiled
`calPDIF` binary. You can also call the binary yourself, for example from a
cluster job script. Its path is `pdif.c_program`:

```bash
CALPDIF="$(python -c 'import pdif; print(pdif.c_program)')"
"$CALPDIF" --help
```

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `-f`, `--spike_train_filename` | | recording name; the binary reads `<path><name>_spike_train.npy`, then `.dat` |
| `-p`, `--path` | `./` | folder of the inputs; end it with `/` |
| `-N` | `2` | number of nodes |
| `--order` | `"1 1"` | history lengths `"k l"` of target and source |
| `-T`, `--Tmax` | `1e7` | recording length to use |
| `--DT` | `1e5` | chunk length read at a time (the Python wrapper uses `1e3`) |
| `--auto_Tmax` | off | read `Tmax` from the last event in the file |
| `--dt` | `0.5` | bin width |
| `--delay` | `0` | time delay $\tau$ |
| `-s`, `--shuffle` | off | shuffle each binary train in time (surrogate run) |
| `--mask_file` | | mask file name, relative to `--path` |
| `-j`, `--n_thread` | `1` | number of OpenMP threads |
| `-c`, `--config` | | read options from an `.ini` file; command-line options take precedence |
| `-v`, `--verbose` | off | print progress and timings |

For example, to estimate PDIF for a 100-node recording at $\tau = 1.5$ ms:

```bash
"$CALPDIF" -p data/ -f mynet -N 100 --order "1 1" -T 1e7 --DT 1e3 \
    --dt 0.5 --delay 1.5 -j 8 -v
```

The result goes to `data/causality_data/` with the name described in
{doc}`data-formats`, so the Python side finds and reuses it.

## Configuration files

{meth}`~pdif.pdif.CausalityEstimator.save_ini` writes the settings of an
estimator to an `.ini` file in its folder, which you can pass to `-c`. The path
of the `.ini` file is relative to the current directory, and the file already
holds `path`, so `-p` is not needed:

```python
est.save_ini("causality.ini")
```

```bash
"$CALPDIF" -c data/causality.ini --delay 1.5 -v
```
