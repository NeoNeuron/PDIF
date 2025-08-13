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

def DDC_long(fname:Union[str, PosixPath], N:int,
             indices:np.ndarray=None, index_offset:int=1,
             n_blocks:int=10, preprocess:Callable=lambda x: x):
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
        Tn = dat.shape[0]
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
        fsize = PosixPath(fname).stat().st_size
        batch = fsize // (N+1) // 8 // n_blocks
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