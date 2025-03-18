"""
    Author: Kai Chen
    Modified from https://github.com/yschen13/DDC
"""
# %%
import numpy as np
from numba import njit
from pathlib import PosixPath
from typing import Union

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

@njit
def DDC_long(fname:Union[str, PosixPath], N:int, batch:int, cov_kws:dict={}):
    cov = np.zeros((N,N))
    dcov = np.zeros((N,N))
    offset = 0
    if fname.endswith('.npy'): 
        raise ValueError('Please not use npy file for DDC_long')
        dat = np.load(fname, mmap_mode='r')
        for _ in range(10):
            dat = np.fromfile(fname, dtype=float, count=(N+1)*batch, offset=offset).reshape(-1,N+1)
            offset += 8*batch*(N+1)
            dt = dat[1,0]-dat[0,0]
            cov += np.cov(dat[:,1:].T,**cov_kws)
            dcov += dCov(dat[:,1:].T, dt, **cov_kws)
    else:
        for _ in range(10):
            dat = np.fromfile(fname, dtype=float, count=(N+1)*batch, offset=offset).reshape(-1,N+1)
            offset += 8*batch*(N+1)
            dt = dat[1,0]-dat[0,0]
            cov += np.cov(dat[:,1:].T,**cov_kws)
            dcov += dCov(dat[:,1:].T, dt, **cov_kws)
    cov /= 10
    dcov /= 10
    return dcov @ np.linalg.inv(cov)


def dReLU(x, dt, theta, cov_kws:dict={}):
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
    cov = np.cov(np.maximum(x, theta), x,**cov_kws)[:N,N:]
    dcov = dCov(x, dt, cov_kws)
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