# -*- coding:utf-8 -*-
# Author: Kai Chen
# Description: API for Causality calculation;
# %%
import numpy as np
import os
import re
import pandas as pd
from . import c_program
from tqdm import tqdm
from typing import Optional, Union
from pathlib import PosixPath, Path
import shutil

def mask_tag(mask_file:Union[str, PosixPath, None])->str:
    """Filename tag identifying which mask a causality run used.

    A masked run only estimates the neuron pairs listed in its mask file, so two
    runs differing only in `mask_file` (e.g. different subnetworks of the same
    network) produce different results and must not share an output filename.
    The tag is the mask filename's basename without its extension; '-' is
    remapped to '_' because '-' separates fields of the causality filename.
    Mirrors `make_mask_tag` in source/main.cpp -- keep the two in sync.

    Args:
        mask_file: mask filename, or None for an unmasked (full N*N) run.

    Returns:
        str: 'mask=<tag>', or '' when no mask is used.
    """
    if mask_file is None:
        return ''
    return 'mask=' + Path(mask_file).stem.replace('-', '_')

_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_CAUSALITY_FNAME_RE = re.compile(
    r"TGIC2\.0-K=(?P<k>\d+)_(?P<l>\d+)"
    rf"bin=(?P<dt>{_NUM})"
    rf"delay=(?P<delay>{_NUM})"
    rf"(?:T=(?P<T>{_NUM}))?"
    r"(?:mask=(?P<mask>[^-]*))?"
    r"-(?P<fname>.*?)(?P<shuffle>_shuffle)?$"
)

class CausalityFileName(str):
    """
        Typical example: TGIC2.0-K=1_1bin=0.50delay=0.00T=6.35e+03-minnie65_v661.npy
        (old version : TGIC2.0-K=1_1bin=0.50delay=0.00T=6.35e+03-minnie65_v661.dat)
        (masked run  : TGIC2.0-K=1_1bin=0.50delay=0.00T=6.35e+03mask=mask_3-minnie65_v661.npy)
    """
    def __new__(cls, value):
        inst = super().__new__(cls, value)
        name = Path(value).name
        for suffix in ('.npy', '.dat'):
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
        match = _CAUSALITY_FNAME_RE.fullmatch(name)
        if match is None:
            raise ValueError(f"Unrecognized causality filename: {value}")
        inst.__dict__.update({
            'order':   (int(match['k']), int(match['l'])),
            'dt':      float(match['dt']),
            'delay':   float(match['delay']),
            'T':       None if match['T'] is None else float(match['T']),
            'mask':    match['mask'] if match['mask'] else None,
            'fname':   match['fname'],
            'shuffle': match['shuffle'] is not None,
        })
        return inst

def get_fname(dtype:str, midterm:str, order:tuple, bin:float, delay:float,
              spk_fname:str, T:float=None, p:float=None, s:float=None,
              f:float=None, u:float=None, mask_file:str=None, **kwargs)->str:
    """Generate filename of causal values.

    Args:
        dtype (str): type of dynamical systems.
        midterm (str): midterm of path of data files.
        order (tuple): conditional order in causal measures, (k, l)
        bin (float): bin size for binarization of spike trains
        delay (float): delay length, m.
        spk_fname (str): filename of spike trains.
        T (float): time duration of recorded data.
        p (float, optional): wiring probability of network. Defaults to None.
        s (float, optional): coupling strength. Defaults to None.
        f (float, optional): FFWD Poisson strength. Defaults to None.
        u (float, optional): FFWD Poisson frequency. Defaults to None.
        mask_file (str, optional): mask filename, if the run was restricted to
            the pairs it lists. Defaults to None (full N*N estimation).

    Returns:
        : str of filename
    """

    DIRPATH = f"./{dtype:s}/" + midterm
    for kw in ('LN-', 'U-', 'G-', 'E-'):
        DIRPATH=DIRPATH.replace(kw, '')
    prefix = f"TGIC2.0-K={order[0]:d}_{order[1]:d}" \
        + f"bin={bin:.2f}delay={delay:.2f}"
    if T is not None:
        prefix += f"T={T:.2e}"
    prefix += mask_tag(mask_file)
    prefix += "-"
    if spk_fname is not None:
        spk_name_new = spk_fname[:-4] if spk_fname.endswith('.dat') else spk_fname
    else:
        if dtype == 'Lorenz':
            dtype='L'
        elif dtype == 'Logistic':
            dtype='Log'
        if s < 1e-3 and s>0:
            spk_name_new = f"{dtype:s}p={p:.2f}s={s:.5f}f={f:.3f}u={u:.3f}"
        else:
            spk_name_new = f"{dtype:s}p={p:.2f}s={s:.3f}f={f:.3f}u={u:.3f}"
    return DIRPATH + prefix + f"{spk_name_new:s}.dat"

class CausalityEstimator(object):
    r"""
    CausalityEstimator is a class for estimating causal relationships from spike train data.

    Attributes:
        path (Union[str, PosixPath]): The folder path where the spike train data file is located.
        spk_fname (str): The filename of the spike train data file.
        N (int): The number of neurons in the network.
        T (float): The time duration of the recorded data, in milliseconds.
        order (tuple): The order of conditional probability, represented as a tuple (k, l).
        dt (float): The bin size for binarization of spike trains, in milliseconds.
        delay (float): The delay length, m, used in the estimation process.
        DT (float): The time unit for output data, in milliseconds.
        n_thread (int): The number of threads to use for parallel computation.
        shuffle (bool): Whether to shuffle the data before estimation.
        mask_file (Union[str, PosixPath]): The mask file for estimation. If None, no mask is used.
            mask file should inside the path folder, with suffix '.npy' or '.dat'.
            The mask name is encoded into the output filename (see `mask_tag`), so runs
            over different masks -- e.g. different subnetworks of one network -- write to
            separate files instead of overwriting each other.

    Methods:
        __post_init__(): Initializes additional attributes and ensures the path is a PosixPath.
        save_ini(fname): Saves the configuration of the estimator to an .ini file.
        get_optimal_delay(delay_range, dry_run, mode): Finds the optimal delay for estimation.
        causality_fname(delay): Generates the filename for causality data based on the delay.
        _check_exist(delay): Checks if the causality data file exists for a given delay.
        _run_estimation(delay, regen, verbose, **kwargs): Runs the estimation process.
        fetch_data(delay, new_run, verbose): Fetches the causality data from a file.
    
    Notes:
        Original data structure, for y-->x. In the following notation,
        p( , , ) = p(x_{n+1}, x-, y-).

        - dat[0]  : TE value
        - dat[1]  : pre-synaptic neuron (y) index
        - dat[2]  : post-synaptic neuron (x) index
        - dat[3]  : p(x_{n+1}=1)
        - dat[4]  : p(y_{n}=1)
        - dat[5]  : p0 = p(1,0,0)
        - dat[6]  : dpl(or more) = p(x=1|x- = 0, y-_l = 1) - p(x=1|x- = 0, y-_l = 0)
        - dat[7]  : \Delta p_m := p(x = 1, y- = 1)/p(x = 1)/p(y- = 1) - 1
        - dat[7+order]  : TE(l=5)
        - dat[8+order]  : GC
        - dat[9+order] : \sum{TDMI}
        - dat[10+order] : \sum{NCC^2}
        - dat[11+order] : approx for 2*\sum{TDMI}
        - dat[11+order+i] for i=1..k : dpxi = p(x=1 | x-[k-i] = 1, y- = 0) - p0
        - dat[11+order+k+i] for i=1..l : dpxyi = p(x=1 | x-[k-1] = 1, y-[l-i] = 1) - p(x=1 | x-[k-1] = 1, y- = 0)

        Total N*N*(2*l+12+k).
    """

    def __init__(self, path:Union[str, PosixPath],
                 spk_fname:str, N:int, T:float,
                 order:tuple=(1, 1), dt:float=0.5,
                 delay:float=None, DT:float=1e3,
                 n_thread:int=10, shuffle:bool=False,
                 mask_file:Union[str, PosixPath]=None,
                 **kwargs):
        self.path = path
        self.spk_fname = Path(spk_fname).name.split('_spike_train')[0]
        self.N = N
        self.T = T
        self.order = order
        self.dt = dt
        self.delay = delay
        self.DT = DT
        self.n_thread = n_thread
        self.shuffle = shuffle
        self.mask_file = mask_file

        if isinstance(self.path, str):
            self.path = Path(self.path)
        self.causality_fpath = self.path / 'causality_data'
        self.causality_fpath.mkdir(exist_ok=True, parents=True)
        if isinstance(self.mask_file, PosixPath):
            self.mask_file = str(self.mask_file.name)

    def save_ini(self, fname:str='causality.ini'):
        with open(self.path/fname, "w") as file:
            myDict={'N': self.N, 'dt': self.dt,
                    'order': self.order, 'delay': self.delay, 
                    'spike_train_filename': self.spk_fname,
                    'path': str(self.path)+'/', 'n_thread': self.n_thread}
            if self.T is None:
                myDict.update({'DT': 1e3, 'auto_Tmax': 1})  #TODO: fix DT choosing issue
            else:
                myDict.update({'Tmax': self.T, 'DT': self.DT, 'auto_Tmax': 0})
            for key, val in myDict.items():
                if isinstance(val, tuple):
                    file.write(f"{key:s} = {val[0]} {val[1]}\n")
                else:
                    file.write(f"{key:s} = {val}\n")

    def get_optimal_delay(self, delay_range: list, dry_run: int = False, mode: int = 0, verbose:bool=False) -> Optional[float]:
        """
        Finds the optimal delay by running estimations for different delay values and selecting the delay with the highest sum of TDMI.

        Args:
            delay_range (list): A list of delay values to consider.
            dry_run (int, optional): If True, performs a dry run without estimating new values. Defaults to False.
            mode (int, optional):
                mode 0: find the argmax of averaged TDMI over all pairs.
                mode 1: find mean of peaks of TDMI over all pairs.
                Defaults to 0.

        Returns:
            float: The optimal delay value, one of the entries of ``delay_range``,
            or None when ``dry_run`` is True.

        Raises:
            ValueError: If the mode is not 0 or 1.
            
        """
        dfs = []
        print('>> start searching the optimal delay ...')
        missing = []
        for delay in delay_range:
            if not self._check_exist(delay):
                missing.append(delay)
        if len(missing) == 0:
            print('All files exist.')
        if dry_run:
            print('Dry run, no new estimation.')
            if len(missing) > 0:
                print(f"Delay not estimated: {missing}")
            return None
        if len(missing) > 0:
            print(f"Estimating missing delays: {missing}")
            for delay in tqdm(missing):
                self._run_estimation(delay, regen=False, verbose=verbose)
        for delay in delay_range:
            # self._run_estimation(delay, regen=False, verbose=verbose)
            df = self.fetch_data(delay, new_run=False)
            # using sum(MI) as the estimation standards
            dfs.append(df['sum(MI)'].to_list())
        dfs = np.asarray(dfs)   # shape (len(delay_range), Num_paris)
        if mode == 0:
            self.delay = delay_range[np.argmax(dfs.mean(1))]
        elif mode == 1:
            self.delay = delay_range[int(np.argmax(dfs, axis=0).mean())]
        else:
            raise ValueError("mode should be 0 or 1.")
        return self.delay

    def causality_fname(self, delay:float=None):
        if delay is None and self.delay is None:
            raise ValueError("delay is not specified.")
        else:
            delay = self.delay if delay is None else delay
            prefix = f"TGIC2.0-K={self.order[0]:d}_{self.order[1]:d}" \
                    + f"bin={self.dt:.2f}delay={delay:.2f}" \
                    + f"T={self.T:.2e}" + mask_tag(self.mask_file)
            if self.shuffle:
                return prefix + f"-{self.spk_fname:s}_shuffle.npy"
            else:
                return prefix + f"-{self.spk_fname:s}.npy"

    def _check_exist(self, delay:float=None):
        causality_full_fname = self.causality_fpath / self.causality_fname(delay)
        if causality_full_fname.exists():
            return causality_full_fname
        else:
            # compatibity for old version
            if causality_full_fname.with_suffix('.dat').exists():
                return causality_full_fname.with_suffix('.dat')
            else:
                old_causality_full_name = self.path / self.causality_fname(delay)
                if old_causality_full_name.exists():
                    shutil.move(old_causality_full_name, causality_full_fname)
                    return causality_full_fname
                elif old_causality_full_name.with_suffix('.dat').exists():
                    shutil.move(old_causality_full_name.with_suffix('.dat'),
                                causality_full_fname.with_suffix('.dat'))
                    return causality_full_fname.with_suffix('.dat')
                else:
                    self._warn_untagged_legacy(delay)
                    return False

    def _warn_untagged_legacy(self, delay:float=None):
        """Point out results predating the `mask=` filename tag.

        Masked outputs used to be named as if unmasked, so every mask over one
        network shared a single file. Such a file cannot be adopted here: there
        is no way to tell which mask produced it. Flag it instead of silently
        recomputing, so the mismatch is traceable.
        """
        if self.mask_file is None:
            return
        untagged = self.causality_fname(delay).replace(mask_tag(self.mask_file), '')
        for candidate in (self.causality_fpath / untagged,
                          (self.causality_fpath / untagged).with_suffix('.dat')):
            if candidate.exists():
                print(f"INFO: found {candidate.name}, an untagged result predating the "
                      f"'{mask_tag(self.mask_file)}' filename tag. It is ignored because the "
                      "mask that produced it is unknown; re-estimating under the tagged name.")
                return

    def _run_estimation(self, delay:float=None, regen:bool=False, verbose:bool=False, **kwargs):
        """ Run the estimation process.

        Args:
            delay (float, optional): The delay parameter. If not provided, the self.delay value will be used.
            regen (bool, optional): Whether to regenerate the output files. Defaults to False.
            verbose (bool, optional): Whether to print verbose output. Defaults to False.

        Returns:
            str: The output filename of causality data.
        """
        if delay is None:
            delay = self.delay
        pm = dict(
            N = self.N,
            order = self.order,
            T = self.T if self.T is not None else 0,
            DT = self.DT,
            dt = self.dt,
            delay = delay,
            path = str(self.path),
            spk_fname = self.spk_fname,
            n_thread = self.n_thread,
        )
        if self.mask_file is not None:
            pm['mask_file'] = self.mask_file
        if self.T is None:
            pm['auto_Tmax'] = 1 
            output_fname = run(verbose=verbose, force_regen=regen, shuffle=self.shuffle, **pm)
            self.T = CausalityFileName(output_fname).T
            return output_fname
        else:
            return run(verbose=verbose, force_regen=regen, shuffle=self.shuffle, **pm, **kwargs)

    def fetch_data(self, delay:float=None, new_run:bool=False, verbose=True):
        """ Fetches the causality data from a file.

        Args:
            delay (float, optional): The delay parameter. If not specified, the optimal delay will be used.
            new_run (bool, optional): Flag indicating whether to run new estimation if causality file not exist.
                                      Defaults to False.

        Returns:
            DataFrame: A pandas DataFrame containing the fetched causality data.

        Raises:
            FileNotFoundError: If the causality file does not exist.

        """
        # if (shuffle_flag)
            # strcat(str, "_shuffle");
        # check the delay parameter
        if delay is None:
            if self.delay is None:
                if verbose:
                    print("INFO: delay is not specified. " +
                        "Use CausalityEstimator.get_optimal_delay to " +
                        "search the optimal delay.")
                    print("INFO: default searching range: np.arange(0, 11*self.dt, dt).")
                self.get_optimal_delay(np.arange(11)*self.dt)
            delay = self.delay
        # check existence of causality data file
        fname = self._check_exist(delay)
        
        if fname:
            # Data-format versions, by number of columns (l = order[1], k = order[0]):
            #   v0 (original)      : l+12         -- no dpx, no dpxy
            #   v2 (+dpx+dpxy, current): 2*l+12+k  -- adds dpx1..dpxk and dpxy1..dpxyl
            l, k = self.order[1], self.order[0]
            ncol_v0 = l + 12
            ncol_v2 = 2 * l + 12 + k

            if fname.suffix == '.npy':
                data = np.load(fname)
            elif fname.suffix == '.dat':
                data = np.fromfile(fname, dtype=np.float64)
                for ncol in (ncol_v2, ncol_v0):
                    if data.shape[0] % ncol == 0:
                        data = data.reshape((-1, ncol))
                        break
                else:
                    data = data[:-9].reshape((-1, ncol_v0))
                    print(f"this is an out-of-dated datafile, containing accuracy and threshold, won't be loaded.")
                # update the file format
                np.save(fname.with_suffix('.npy'), data)
                fname.unlink()
            else:
                raise ValueError("Unsupported file type.")

            base_columns = ['TE', 'pre_id', 'post_id', 'px', 'py', 'p0'] + \
                      [f'dp{i}' for i in range(1, l+1)] + \
                      ['Delta_p', 'TE(l=5)', 'GC', 'sum(MI)', 'sum(CC2)', '2sum(MI)']
            ncol_actual = data.shape[1]
            if ncol_actual == ncol_v2:
                columns = base_columns + [f'dpx{i}' for i in range(1, k+1)] + [f'dpxy{i}' for i in range(1, l+1)]
            elif ncol_actual == ncol_v0:
                columns = base_columns
                if verbose:
                    print("INFO: this causality file predates the dpx1..dpxk and dpxy1..dpxyl columns "
                          "(generated by an older calPDIF build); those columns are absent.")
            else:
                raise ValueError(
                    f"Unrecognized causality data width: {ncol_actual} columns for order={self.order}. "
                    f"Expected {ncol_v0} (original) or {ncol_v2} (+dpx+dpxy).")

            df = pd.DataFrame(data, columns=columns)
            df = df.astype({'pre_id':int, 'post_id':int})
            return df
        else:
            if new_run:
                if verbose:
                    print("Initialize new run ...")
                self._run_estimation(delay, verbose=verbose)
                return self.fetch_data(delay, new_run=False)
            else:
                raise FileNotFoundError("Causality file does not exist.")

import subprocess as sp
def run(verbose=False, shuffle=False, force_regen=False, **kwargs):
    '''
    Run estimation of causal values.

    Parameters
    ----------
    force_regen : bool
        Re-run calPDIF even if its output file is already there. When
        False, an existing estimation is reused and the run log saved beside it
        is replayed, so callers still see the timing of the original run.
    return_log : bool, passed through kwargs
        Return (output_file, log_text) instead of just output_file. log_text is
        empty for a reused estimation whose .log predates this being saved.

    Returns
    -------
    Path, or (Path, str) when return_log is set.
    '''
    flag_map = dict(
        cfg_file = "-c %s",
        spk_fname = "-f %s",
        N = "-N %d",
        order = '--order %d,%d', # Trick: use comma to separate two order numbers;
        T = "--Tmax %f",
        DT = "--DT %f",
        auto_Tmax = "--auto_Tmax",
        dt = "--dt %f",
        delay = "--delay %f",
        path = "-p %s",
        mask_file = "--mask_file %s",
        n_thread = "-j %d",
    )
    cml_options = str(c_program)
    for key in kwargs:
        if key in flag_map:
            if '%' in flag_map[key]:
                cml_options += ' ' + flag_map[key]%kwargs[key]
            else:
                cml_options += ' ' + flag_map[key]
    cml_options += ' -v'
    if shuffle:
        cml_options += ' -s'
    output_dir = Path(kwargs['path']) / 'causality_data'
    stem = f"TGIC2.0-K={kwargs['order'][0]:d}_{kwargs['order'][1]:d}" \
        + f"bin={kwargs['dt']:.2f}delay={kwargs['delay']:.2f}" \
        + f"T={kwargs['T']:.2e}" + mask_tag(kwargs.get('mask_file')) \
        + f"-{kwargs['spk_fname']:s}" + ('_shuffle' if shuffle else '')
    output_file = output_dir / (stem + '.npy')
    log_file = output_dir / (stem + '.log')
    # calPDIF writes .npy; .dat is the pre-npy naming, kept so old results
    # still count as existing and are not needlessly recomputed.
    existing = next((f for f in (output_file, output_dir / (stem + '.dat'))
                     if f.exists()), None)
    log_text = ''
    if force_regen or existing is None:
        #* Trick: replace comma with space
        cml_options_list = [item.replace(',', ' ') if ',' in item and len(item) < 7 else item for item in cml_options.split(' ')]
        result = sp.run(cml_options_list, capture_output=True, universal_newlines=True)
        log_text = result.stdout
        for line in log_text.splitlines():
            if verbose:
                print('>>', line)
            if 'save to file' in line:
                output_file = Path(line.split(':')[-1].strip())
        if result.returncode != 0:
            print(result.stderr)
        else:
            # Keep the run log beside its output: it carries the timing the
            # benchmark harness reports, which is otherwise lost once a later
            # call reuses the estimation instead of repeating it.
            log_file.write_text(log_text)
    else:
        output_file = existing
        if log_file.exists():
            log_text = log_file.read_text()
        if verbose:
            print(f'File {str(output_file):s} exists.')
    if kwargs.get('return_log', False):
        return output_file, log_text
    else:
        return output_file
# %%