from typing import Union
from pathlib import PosixPath

import numpy as np
import os

def save2bin(fname, data, fmode='wb', verbose=False):
    if data.size < 100_000_000:
        with open(fname, fmode) as f:
            data.tofile(f)
    else:
        print('save by trunks')
        lines_per_load = int(100_000_000 / data.shape[1])
        if fmode == 'wb':
            with open(fname, fmode) as f:
                pass
        with open(fname, 'ab') as f:
            i = 0
            while i < data.shape[0]:
                data[i:i+lines_per_load].tofile(f)
                i += lines_per_load
    if verbose:
        print(f">> save to {str(fname):s}")

def read_array_header(fobj):
    """
    Reads the header of a NumPy array from a file-like object.

    Parameters:
        fobj (file-like object): The file-like object to read the array header from.

    Returns:
        tuple: A tuple containing:
            - version (tuple): The version of the .npy file format.
            - header (dict): A dictionary with the following keys:
                - 'shape' (tuple): The shape of the array.
                - 'fortran_order' (bool): Whether the array data is stored in Fortran-contiguous order.
                - 'descr' (str): The data type descriptor of the array.
    """

    version = np.lib.format.read_magic(fobj)
    func_name = 'read_array_header_' + '_'.join(str(v) for v in version)
    func = getattr(np.lib.format, func_name)
    shape, f_order, dtype = func(fobj)
    return version, {'shape': shape, 'fortran_order': f_order, 'descr': dtype.str}

def write_array_header(fobj, version, header):
    """
    Writes the header of a NumPy array to a file-like object.
    
    Parameters:
        fobj (file-like object): The file-like object to write the array header to.
        version (tuple): The version of the .npy file format.
        header (dict): A dictionary with the following keys:
            - 'shape' (tuple): The shape of the array.
            - 'fortran_order' (bool): Whether the array data is stored in Fortran-contiguous order.
            - 'descr' (str): The data type descriptor of the array.
    
    Returns:
        fobj (file-like object): The file-like object with the array header written to it.

    """

    func_name = 'write_array_header_' + '_'.join(str(v) for v in version)
    func = getattr(np.lib.format, func_name)
    func(fobj, header)
    return fobj

def chunked_npy_operation(operation_fn:callable,
    ifname:Union[str, PosixPath], ofname:Union[str, PosixPath],
    num_chunks:int=1, **kwargs):
    """
    Perform chunked voltage operation on a given input file.
    Input and output files are in .npy format, with the same shape and dtpye.
    Args:
        operation_fn (callable): The function to perform the voltage operation.
        ifname (Union[str, PosixPath]): The input file name or path.
        ofname (Union[str, PosixPath]): The output file name or path.
        num_chunks (int, optional): The number of chunks to divide the input file into. Defaults to 1.
        verbose (bool, optional): Whether to display verbose output. Defaults to False.
        **kwargs: Additional keyword arguments to be passed to the operation function.
    Returns:
        None
    """
    with open(ifname, 'rb') as f:
        version, header = read_array_header(f)

    ofile = open(ofname, 'wb')
    ofile = write_array_header(ofile, version, header)

    data = np.load(ifname, mmap_mode='c')
    num_samples = data.shape[0]
    chunk_size = num_samples // num_chunks
    for i in range(num_chunks):
        start = i * chunk_size
        end = start + chunk_size if i < num_chunks - 1 else num_samples
        chunk = data[start:end]
        # Call the original function on the chunk
        chunk_modified = operation_fn(chunk, **kwargs)
        chunk_modified.tofile(ofile)
    ofile.close()

def chunked_voltage_operation(operation_fn:callable,
    ifname:Union[str, PosixPath], ofname:Union[str, PosixPath],
    N:int, N_out:int=None, num_chunks:int=1, **kwargs):
    """
    Perform chunked voltage operation on a given input file.
    Input file is in ``*.dat`` format, and output file is in .npy format, with the same shape and dtpye.

    Args:
        operation_fn (callable): The function to perform the voltage operation.
        ifname (Union[str, PosixPath]): The input file name or path.
        ofname (Union[str, PosixPath]): The output file name or path.
        N (int): The number of voltage values per chunk.
        num_chunks (int, optional): The number of chunks to divide the input file into. Defaults to 1.
        verbose (bool, optional): Whether to display verbose output. Defaults to False.
        **kwargs: Additional keyword arguments to be passed to the operation function.
    Returns:
        None
    """

    N_out = N if N_out is None else N_out
    Tn = int(os.path.getsize(ifname)/8/(N+1))
    chunk_size = int(Tn // num_chunks)
    version = (1, 0)
    header = {'descr': '<f8', 'fortran_order': False, 'shape': (Tn, N_out+1)}
    with open(ofname, 'wb') as ofile:
        ofile = write_array_header(ofile, version, header)
        for i in range(num_chunks):
            count = int((N+1)*chunk_size) if i < num_chunks-1 else -1
            buff = np.fromfile(ifname, dtype=float, count=count,
                offset=int((N+1)*chunk_size*i*8)).reshape((-1, N+1))
            # Call the original function
            buff = operation_fn(buff, **kwargs)
            buff.tofile(ofile)
            
def load_spike_data(spk_file_path:str, xrange:tuple=(0,1000), verbose=True, **kwargs):
    """plot sample raster plot given network parameters

    Args:
        spk_file_path (str): relative path of spike files
        xrange (tuple, optional): range of xaxis. Defaults to (0,1000).

    Returns:
        spike_data: np.ndarray, (num_spikes, 2)
    """
    if xrange is None:
        spk_data = np.fromfile(spk_file_path, dtype=float).reshape(-1,2)
    else:
        data_len = 1000
        spk_data = [np.fromfile(spk_file_path, dtype=float, count=2*data_len).reshape(-1,2)]
        offset_counter = 2*data_len*8   # unit in Byte
        while spk_data[-1][-1,0] < xrange[1]:
            buff = np.fromfile(spk_file_path, dtype=float, count=2*data_len, offset=offset_counter).reshape(-1,2)
            offset_counter += 2*data_len*8
            if buff.size == 0:
                print('reaching end of file')
                break
            else:
                spk_data.append(buff)
        spk_data = np.concatenate(spk_data, axis=0)

        mask = (spk_data[:,0] > xrange[0]) * (spk_data[:,0] < xrange[1])
        spk_data = spk_data[mask]

    if verbose:
        N = np.unique(spk_data[:,1]).shape[0]
        print(f"mean firing rate is {spk_data.shape[0]/(spk_data[-1,0]-spk_data[0,0])/N*1000.:.3f} Hz")
    return spk_data


def fetch_voltage(file_dir, N, voltage_range:tuple=(0,1000)):
    """load voltage data from file

    Args:
        path (str, PosixPath): directory of data file
        N (int): number of neurons
        voltage_range (tuple): time range of voltage data to fetch.
            Defaults to (0,1000).

    Returns:
        voltage (np.ndarray): (num_times, num_neuron+1)
    """

    buff = np.fromfile(file_dir, dtype=float, count=2*(N+1)).reshape(2,-1)
    dt = buff[1,0] - buff[0,0]
    if voltage_range is None:
        vol_data = np.fromfile(file_dir, dtype=float).reshape(-1,N+1)
    else:
        offset = int(np.ceil(voltage_range[0]/dt))*8*(N+1)
        L = int(np.ceil((voltage_range[1]-voltage_range[0])/dt))
        vol_data = np.fromfile(file_dir, dtype=float, count=L*(N+1), offset=offset).reshape(L,-1)
        vol_data = vol_data[(vol_data[:,0]>=voltage_range[0])*(vol_data[:,0]<voltage_range[1])]
    return vol_data