"""
    Author: Kai Chen
    Modified from https://github.com/yschen13/DDC
"""
# %%
import numpy as np
from numba import njit
from pathlib import PosixPath, Path
from typing import Union, Callable

@njit
def dCov(x, dt):
    """ Calculate the dCov (distance covariance) between two sets of variables.

    Args:
        x (numpy.ndarray): Input data array of shape (n_variables, num_time_steps).
        dt (float): Time interval between consecutive samples.
        cov_kws (dict, optional): Additional keyword arguments to be passed to the `np.cov` function.

    Returns:
        numpy.ndarray: The dCov matrix of shape (n_variables, n_variables).

    """
    N = x.shape[0]
    dx = (x[:,2:] - x[:,:-2])/dt/2
    return np.cov(dx, x[:,1:-1])[:N,N:]
    
@njit
def DDC(x, dt):
    """ Calculate linear DDC estimatior for a given dataset.

    Args:
        x (np.ndarray): The input dataset, size (n_variables, num_time_steps)
        dt (float): Time interval between consecutive samples in the dataset.
        cov_kws (dict, optional): Additional keyword arguments to be passed to the `np.cov` function.

    Returns:
        array-like: The DDC matrix.

    """
    cov = np.cov(x)
    dcov = dCov(x, dt)
    return dcov @ np.linalg.inv(cov)

def estimate_ddc_block_memory(N:int, block_len:int, dtype_size:int=8) -> int:
    """ Rough peak-memory estimate (bytes) for processing one DDC_long block.

    Accounts for the raw block array (N x block_len), dCov's internal
    intermediates (dx, the x[:,1:-1] slice, and np.cov's internal
    concatenation of the two -- roughly 3x the block array), and the
    N x N cov/dcov accumulators.

    Args:
        N (int): Number of variables (channels) in the block.
        block_len (int): Number of time samples in the block.
        dtype_size (int, optional): Bytes per element (8 for float64).

    Returns:
        int: Estimated peak memory in bytes for one block.
    """
    block_bytes = N * block_len * dtype_size
    return block_bytes + 3 * block_bytes + 2 * N * N * dtype_size


def get_system_ram_bytes() -> int:
    """ Total installed system RAM, in bytes. """
    import psutil
    return psutil.virtual_memory().total


def suggest_n_blocks(N:int, total_samples:int, max_memory_bytes:float, dtype_size:int=8) -> int:
    """ Smallest n_blocks such that estimate_ddc_block_memory for the
    resulting block_len stays within max_memory_bytes.

    Args:
        N (int): Number of variables (channels).
        total_samples (int): Total number of time samples to be split into blocks.
        max_memory_bytes (float): Memory budget in bytes for a single block.
        dtype_size (int, optional): Bytes per element (8 for float64).

    Returns:
        int: The smallest n_blocks (>= 1) that fits within the budget.
    """
    n_blocks = 1
    while estimate_ddc_block_memory(N, -(-total_samples // n_blocks), dtype_size) > max_memory_bytes:
        n_blocks += 1
        if n_blocks > total_samples:
            break
    return n_blocks


def DDC_long(fname:Union[str, PosixPath], N:int,
             indices:np.ndarray=None, index_offset:int=1,
             n_blocks:int=10, preprocess:Callable=lambda x: x,
             T:float=None, max_memory_gb:float=None, ram_fraction:float=None):
    if max_memory_gb is not None and ram_fraction is not None:
        raise ValueError("Pass at most one of max_memory_gb, ram_fraction, not both.")
    if ram_fraction is not None:
        max_memory_gb = get_system_ram_bytes() * ram_fraction / 1e9
    n_vars = len(indices) if indices is not None else N
    if indices is not None:
        cov = np.zeros((len(indices),len(indices)))
        dcov = np.zeros((len(indices),len(indices)))
    else:
        cov = np.zeros((N,N))
        dcov = np.zeros((N,N))
    offset = 0
    if Path(fname).name.endswith('.npy'):
        # raise ValueError('Please not use npy file for DDC_long')
        dat = np.load(fname, mmap_mode='r')
        dt = dat[1,0]-dat[0,0]
        Tn = dat.shape[0] if T is None else min(dat.shape[0], int(T/dt))
        n_blocks = _report_and_maybe_bump_n_blocks(n_vars, Tn, n_blocks, max_memory_gb)
        dTn = int(Tn//n_blocks)
        for i in range(n_blocks):
            dat = np.load(fname, mmap_mode='r')
            if indices is not None:
                dat = preprocess(dat[i*dTn:(i+1)*dTn,index_offset+indices].T)
            else:
                dat = preprocess(dat[i*dTn:(i+1)*dTn,index_offset:].T)
            cov += np.cov(dat)
            dcov += dCov(dat, dt)
    else:
        header = np.fromfile(fname, dtype=float, count=(N+1)*2).reshape(-1,N+1)
        dt = header[1,0]-header[0,0]
        fsize = PosixPath(fname).stat().st_size
        total_samples = fsize // (N+1) // 8
        Tn = total_samples if T is None else min(total_samples, int(T/dt))
        n_blocks = _report_and_maybe_bump_n_blocks(n_vars, Tn, n_blocks, max_memory_gb)
        batch = Tn // n_blocks
        for _ in range(n_blocks):
            dat = np.fromfile(fname, dtype=float, count=(N+1)*batch, offset=offset).reshape(-1,N+1)
            offset += 8*batch*(N+1)
            dt = dat[1,0]-dat[0,0]
            if indices is not None:
                dat = preprocess(dat[:,index_offset+indices].T)
            else:
                dat = preprocess(dat[:,index_offset:].T)
            cov += np.cov(dat)
            dcov += dCov(dat, dt)
    cov /= n_blocks
    dcov /= n_blocks
    return dcov @ np.linalg.inv(cov)


def _report_and_maybe_bump_n_blocks(n_vars:int, total_samples:int, n_blocks:int, max_memory_gb:float=None) -> int:
    """ Print the estimated peak memory for one DDC_long block, and (if
    max_memory_gb is given and exceeded) auto-increase n_blocks to fit. """
    block_len = total_samples // n_blocks
    mem_bytes = estimate_ddc_block_memory(n_vars, block_len)
    print(f"[INFO] DDC_long: n_blocks={n_blocks}, block_len={block_len} samples, "
          f"est. peak memory ≈ {mem_bytes/1e9:.2f} GB")
    if max_memory_gb is not None and mem_bytes > max_memory_gb*1e9:
        new_n_blocks = suggest_n_blocks(n_vars, total_samples, max_memory_gb*1e9)
        print(f"[INFO] DDC_long: n_blocks auto-increased {n_blocks} -> {new_n_blocks} "
              f"to fit max_memory_gb={max_memory_gb:.2f} GB")
        return new_n_blocks
    return n_blocks


@njit
def dReLU(x, dt, theta):
    """ Calculate rectify linear DDC estimatior for a given dataset.

    Args:
        x (np.ndarray): The input dataset, size (n_variables, num_time_steps)
        dt (float): Time interval between consecutive samples in the dataset.
        theta (float): threshold for rectify linear function.
        cov_kws (dict, optional): Additional keyword arguments to be passed to the `np.cov` function.

    Returns:
        array-like: The DDC matrix.

    """
    N = x.shape[0]
    cov = np.cov(np.maximum(x, theta), x)[:N,N:]
    dcov = dCov(x, dt)
    return dcov @ np.linalg.inv(cov)


def dReLU_long(fname:Union[str, PosixPath], N:int, theta:float, n_blocks:int=10):
    cov = np.zeros((N,N))
    dcov = np.zeros((N,N))
    offset = 0
    if Path(fname).name.endswith('.npy'): 
        dat = np.load(fname, mmap_mode='r', allow_pickle=True)
        dt = dat[1,0]-dat[0,0]
        Tn = dat.shape[0]
        dTn = int(Tn//n_blocks)
        for i in range(2):
            tmp = dat[i*dTn:(i+1)*dTn,1:].T
            cov += np.cov(np.maximum(tmp, theta), tmp)[:N,N:]
            dcov += dCov(tmp, dt)
    else:
        fsize = PosixPath(fname).stat().st_size
        batch = fsize // (N+1) // 8 // n_blocks
        for _ in range(n_blocks):
            dat = np.fromfile(fname, dtype=float, count=(N+1)*batch, offset=offset).reshape(-1,N+1)
            offset += 8*batch*(N+1)
            dt = dat[1,0]-dat[0,0]
            tmp = dat[:,1:].T
            cov += np.cov(np.maximum(tmp, theta), tmp)[:N,N:]
            dcov += dCov(tmp, dt)
    cov /= n_blocks
    dcov /= n_blocks
    return dcov @ np.linalg.inv(cov)

def c_sensitivity(GT, FC):
    """c-sensitivity index
    #TODO: check the correctness of original definition of DDC

    Args:
        GT (np.ndarray): Ground truth of adjacency matrix
        FC (np.ndarray): functional connectivity matrix, estimation of connectivity matrix

    Returns:
        c-sens index: float
    """
    TP_value = np.abs(FC.flatten()[GT.flatten()!=0])
    FP_value = np.abs(FC.flatten()[GT.flatten()==0])
    FP_95q = np.quantile(FP_value,0.95)
    return np.sum(TP_value>FP_95q)/len(TP_value)