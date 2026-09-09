import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from datetime import datetime
from pathlib import Path
from multiprocessing import Process, Manager, Queue
from multiprocessing.shared_memory import SharedMemory
from typing import Tuple
from .Causality import CausalityEstimator
from .io import save2bin, load_spike_data, fetch_voltage
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.svm import SVC, LinearSVC


def spk2bin(spike_train:np.ndarray, dt:float, tmax:float=None)->np.ndarray:
    tmax = spike_train.max() if tmax is None else tmax
    spk_bin = np.zeros(np.ceil(tmax/dt).astype(int)+1)
    spk_bin[(spike_train/dt).astype(int)] = 1
    return spk_bin


def prepare_save_spikes(ts, spk0, *args, **kwargs):
    """convert a binary spiking raster to an array of spike 
        evnets data of network. Desiged for compatibility 
        with BrainPy simulation.

    Args:
        ts (array): time sequence of simulation
        spk0 (array): bool array of spiking raster of network

    Returns:
        array: spiking events of the network
    """
    spk0 = np.array(spk0)
    spk_idx = np.array(np.where(spk0))
    spk_time_total = np.zeros_like(spk_idx, dtype=float)
    spk_time_total[0,:] = ts[spk_idx[0,:]]
    spk_time_total[1,:] = spk_idx[1,:]
    if args:
        n = spk0.shape[1]
        for spk in args:
            spk = np.array(spk)
            spk_idx = np.array(np.where(spk))
            spk_time = np.zeros_like(spk_idx, dtype=float)
            spk_time[0,:] = ts[spk_idx[0,:]]
            spk_time[1,:] = spk_idx[1,:] + n
            spk_time_total = np.concatenate([spk_time_total, spk_time], axis=1)
            n += spk.shape[1]
        spk_time_total = spk_time_total[:,np.argsort(spk_time_total[0])]
    return spk_time_total

def conn2bin(net, sparse=True):
    """convert the connectviity matrix in EI network based on BrainPy
        to a whole connectivity matrix

    Args:
        net (bp.Networks): EI network built with BrainPy
        sparse (bool, optional): store in sparse matrix. Defaults to True.

    Returns:
        conn_mat (array): connectivity matrix
    """
    if not hasattr(net, 'I'):
        E2E = net.E2E
        if not sparse:
            conn_mat = E2E.conn.require('conn_mat').astype(float)
        else:
            pre_ids_all, post_ids_all = E2E.conn.require('pre_ids', 'post_ids')
            weights_all = np.ones_like(pre_ids_all)*net.w_e2e
            conn_mat = np.vstack([pre_ids_all, post_ids_all, weights_all])
    else:
        E2E, E2I, I2E, I2I = net.E2E, net.E2I, net.I2E, net.I2I
        if not sparse:
            Erows = np.concatenate([E2E.conn.require('conn_mat').astype(float), E2I.conn.require('conn_mat').astype(float)], axis=1)
            Irows = np.concatenate([I2E.conn.require('conn_mat').astype(float), I2I.conn.require('conn_mat').astype(float)], axis=1)
            conn_mat = np.concatenate([Erows, Irows], axis=0).astype(float)
        else:
            pre_ids_all, post_ids_all = E2E.conn.require('pre_ids', 'post_ids')
            weights_all = np.ones_like(pre_ids_all)*net.w_e2e
            pre_ids, post_ids = E2I.conn.require('pre_ids', 'post_ids')
            weights = np.ones_like(pre_ids)*net.w_e2i
            post_ids += net.num_e
            pre_ids_all = np.concatenate([pre_ids_all, pre_ids])
            post_ids_all = np.concatenate([post_ids_all, post_ids])
            weights_all = np.concatenate([weights_all, weights])
            pre_ids, post_ids = I2E.conn.require('pre_ids', 'post_ids')
            weights = np.ones_like(pre_ids)*(-net.w_i2e)
            pre_ids += net.num_e
            pre_ids_all = np.concatenate([pre_ids_all, pre_ids])
            post_ids_all = np.concatenate([post_ids_all, post_ids])
            weights_all = np.concatenate([weights_all, weights])
            pre_ids, post_ids = I2I.conn.require('pre_ids', 'post_ids')
            weights = np.ones_like(pre_ids)*(-net.w_i2i)
            pre_ids += net.num_e
            post_ids += net.num_e
            pre_ids_all = np.concatenate([pre_ids_all, pre_ids])
            post_ids_all = np.concatenate([post_ids_all, post_ids])
            weights_all = np.concatenate([weights_all, weights])
            conn_mat = np.vstack([pre_ids_all, post_ids_all, weights_all])
    return conn_mat

def plot_spk_fft(spk_data:np.ndarray, dt:float=0.5, ax:Axes=None,
    label:str=None)->Axes:

    signal = spk2bin(spk_data, dt=dt).astype(float)
    # if signal length longer than 100 seconds
    if signal.shape[0]>1e5:
        fourier = np.fft.fft(signal[:100000])
        n = 100000
    else:
        fourier = np.fft.fft(signal)
        n = signal.size
    timestep = dt/1000.
    freq = np.fft.fftfreq(n, d=timestep)
    freq_mask = (freq<=200)*(freq>0)
    ax.plot(
        freq[freq_mask], 
        gaussian_filter1d(np.abs(fourier[freq_mask])**2,sigma=50),
        label=label,
        )
    if label is not None:
        ax.legend(fontsize=14)
    return ax 

def Linear_R2(x:np.ndarray, y:np.ndarray, pval:np.ndarray)->float:
    """Compute R-square value for poly fitting.

    Args:
        x (np.ndarray): variable of function
        y (np.ndarray): image of function
        pval (np.ndarray): parameter of linear fitting

    Returns:
        float: R square value
    """
    mask = ~np.isnan(x)*~np.isnan(y)*~np.isinf(x)*~np.isinf(y)# filter out nan
    deg = len(pval)
    if deg < 2:
        raise ValueError(f'len(pval) must be greater than 2, (len(pval) = {deg:d})')
    y_predict = np.zeros_like(y[mask])
    for i in np.arange(deg, dtype=int):
        y_predict += pval[i]*x[mask]**(deg-i-1)
    R = np.corrcoef(y[mask], y_predict)[0,1]
    return R**2

def polyR2(x, y, pval)->float:
    return Linear_R2(x, y, pval)

def force_refractory(spike_time:np.ndarray, t_ref:float)->np.ndarray:
    """Using forced-refractory period to down sample given spike train

    Args:
        spike_time (np.ndarray): (n,2) array of spike sequence.
            First entry is spike time, and second one is index of spiking neurons
            in each row.
        t_ref (float): refractory period time, unit ms.

    Returns:
        np.ndarray: downsampled spike train (spike times).
    """

    node_ids = np.unique(spike_time[:,1])
    # n_unit = node_ids.shape[0]

    data_out = spike_time.copy()
    data_out[:,0] *= 1000.0 # convert second to ms

    for unit_id in node_ids:
        buffer = data_out[data_out[:,1] == unit_id,0].copy()
        previous_spike = buffer[0]
        for i in range(1, buffer.shape[0]):
            if buffer[i]-previous_spike >= t_ref:
                previous_spike = buffer[i]
            else:
                buffer[i] = np.nan
        data_out[data_out[:,1] == unit_id,0] = buffer.copy()
    
    return data_out[~np.isnan(data_out[:,0]),:].copy()

# Calculate spike trigered activities
def STA(xdata:np.ndarray, spk_data:np.ndarray, pair:np.ndarray, data_len:int, half_window:int):
    """Calculate spike triggered activities.

    Args:
        xdata (np.ndarray): continuous-valued time series.
        spk_data (np.ndarray): spike train data.
        pair (np.ndarray): indices of pair of neurons 
        data_len (int): length of data
        half_window (int): size of half of the sliding window.

    Returns:
        delay: array of relative delays
        sta: array of sta
    """
    sta = np.zeros(2*half_window+1)
    delay = (np.arange(2*half_window+1)-half_window)*0.01
    for spk in spk_data[spk_data[:,1]==pair[0],0]:
        spk_time_id = int(spk/0.01)
        if spk_time_id-half_window < 0:
            pass
        elif spk_time_id+half_window+1>data_len:
            pass
        else:
            sta += xdata[spk_time_id-half_window:spk_time_id+half_window+1,pair[1]+1]
    sta /= np.sum(spk_data[:,1]==1)
    return delay,sta

def svm_1d(X:np.ndarray, y:np.ndarray):
    """Perform SVM classification on 1d data.

    Args:
        X (np.ndarray): data to classify, 1d.
        y (np.ndarray): label of data.

    Returns:
        threshold (float): classification boundary of 1d data X.
    """
    # libsvm's SVC scales roughly O(n^2)-O(n^3) with sample count and stalls on
    # large, near-separable 1d data (every point near the boundary becomes a
    # support vector). LinearSVC solves the same linear-kernel problem with
    # liblinear's coordinate descent, which stays fast regardless of n.
    clf = LinearSVC(C=1000, tol=1.0, dual=False, max_iter=5000).fit(X.reshape(-1,1), y)
    return -clf.intercept_[0] / clf.coef_[0][0]

def kmeans_1d(X:np.ndarray, init='k-means++', return_label:bool=False):
    """Perform kmeans clustering on 1d data.

    Args:
        X (np.ndarray): data to cluster, 1d.
        return_label (bool, optional): _description_. Defaults to False.

    Returns:
        threshold (float): clustering boundary of 1d data X.
        labels (np.ndarray, optional): kmeans label.
    """
    kmeans = KMeans(n_clusters=2, max_iter=1000, init=init).fit(X.reshape(-1,1))
    km_center_order = np.argsort(kmeans.cluster_centers_.flatten())
    # threshold = 0.5*(X[kmeans.labels_==km_center_order[0]].max() + X[kmeans.labels_==km_center_order[1]].min())
    # pop1, pop2 = X[kmeans.labels_==km_center_order[0]], X[kmeans.labels_==km_center_order[1]]
    # mean1, mean2 = pop1.mean(), pop2.mean()
    # std1, std2 = pop1.std(), pop2.std()
    # threshold = mean1 + (std1)/(std1+std2)*(mean2-mean1)
    svc = SVC(kernel='linear', max_iter=100, tol=1.0).fit(X.reshape(-1,1), kmeans.labels_)
    threshold = svc.support_vectors_.mean()
    if return_label:
        return threshold, kmeans.labels_
    else:
        return threshold

def Gaussian(x, mu, sigma2):
    """Standand Gaussian template function, normalized.

    Args:
        x (array-like): 1-d input data.
        mu (float): mean
        sigma2 (float): variance, square of standard deviation

    Returns:
        array-like: function value
    """
    return np.exp(-(x-mu)**2/(2*sigma2))/np.sqrt(2*np.pi*sigma2)

def Double_Gaussian(x, p, mu1, mu2, sigma1, sigma2):
    """Double Gaussian like template function, normalized.

    Args:
        x (array-like): 1d input data
        p (float): proportion of right-side Gaussian
        mu1 (float): mean of left Gaussian
        mu2 (float): mean of right Gaussian
        sigma1 (float): variance of left Gaussian
        sigma2 (float): variance of right Gaussian

    Returns:
        array-like: function value
    """
    return (1-p)*Gaussian(x, mu1, sigma1) + p*Gaussian(x, mu2, sigma2)

def Double_Gaussian_Analysis(counts, bins, p0=None):
    if p0 is None:
        p0 = [0.5, -7, -5, 1, 1]
    try:
        popt, _ = curve_fit(Double_Gaussian, bins[:-1], counts, p0=p0)
        # calculate threshold, find crossing point of two Gaussian
        if popt[1] >= popt[2]:
            popt[1], popt[2] = popt[2], popt[1]
            popt[3], popt[4] = popt[4], popt[3]
        x_grid = np.linspace(popt[1], popt[2], 10000)
        optimal_threshold = x_grid[np.argmin(np.abs((1-popt[0])*Gaussian(x_grid, popt[1], popt[3])-popt[0]*Gaussian(x_grid, popt[2], popt[4])))]

        false_cumsum = np.cumsum(Gaussian(bins[:-1], popt[1], popt[3]))
        false_cumsum /= false_cumsum[-1]
        true_cumsum = np.cumsum(Gaussian(bins[:-1], popt[2], popt[4]))
        true_cumsum /= true_cumsum[-1]
        fpr = 1-false_cumsum
        tpr = 1-true_cumsum
        return popt, optimal_threshold, fpr, tpr
    except:
        return None, None, None, None

def EM(data, p0=None):
    if p0 is None:
        gmm = GaussianMixture(n_components=2, covariance_type='full')
    else:
        gmm = GaussianMixture(n_components=2, covariance_type='full',
                              weights_init=[p0[0], 1-p0[0]], means_init=[[p0[1]], [p0[2]]], 
                              precisions_init=[[[1/p0[3]]], [[1/p0[4]]]], max_iter=2)
    gmm.fit(data.reshape(-1,1))
    if gmm.means_[0,0] <= gmm.means_[1,0]:
        popt = [gmm.weights_[1], gmm.means_[0,0], gmm.means_[1,0], gmm.covariances_[0,0,0], gmm.covariances_[1,0,0]]
    else:
        popt = [gmm.weights_[0], gmm.means_[1,0], gmm.means_[0,0], gmm.covariances_[1,0,0], gmm.covariances_[0,0,0]]
    # calculate threshold, find crossing point of two Gaussian
    x_grid = np.linspace(popt[1], popt[2], 10000)
    optimal_threshold = x_grid[np.argmin(np.abs((1-popt[0])*Gaussian(x_grid, popt[1], popt[3])-popt[0]*Gaussian(x_grid, popt[2], popt[4])))]

    bins = np.linspace(data.min(), data.max(), 100)
    false_cumsum = np.cumsum(Gaussian(bins, popt[1], popt[3]))
    false_cumsum /= false_cumsum[-1]
    true_cumsum = np.cumsum(Gaussian(bins, popt[2], popt[4]))
    true_cumsum /= true_cumsum[-1]
    fpr = 1-false_cumsum
    tpr = 1-true_cumsum
    return popt, optimal_threshold, fpr, tpr

def mp_logger(q:Queue, logfile:Path):
    """write log to file in multiprocessing.Pool.

    Args:
        q (Queue): multiprocessing.Manager().Queue().
        logfile (Path): filename of log file.
    """
    with logfile.open('w') as out:
        while True:
            val = q.get()
            if val is None: break
            if isinstance(val, list):
                for item in val:
                    out.write('['+datetime.now().strftime('%Y-%m-%d %H:%M:%S')+']:\t')
                    out.write(item + '\n')
            else:
                out.write('['+datetime.now().strftime('%Y-%m-%d %H:%M:%S')+']:\t')
                out.write(val + '\n')
            out.write('-'*10+'\n')

def shrink_datafile(path:Path, f:float, fu:float, T:float, log_queue:Queue=None, dry_run:bool=True):
    """delete spike events with spike time greater than given value.

    Args:
        path (Path): folder path of spike data.
        f (float): Poisson feedforward strength.
        fu (float): products of Poisson strength and frequency.
        T (float): The upper bound of spike events to shrink.
        log_queue (Queue, optional): multiprocessing.Manager().Queue() to buffer logging info. Defaults to None.
        dry_run (bool, optional): Flag to dry_run, generating logging without any other operation. Defaults to True.
    """
    filename = Path(f"HHp=0.25s=0.020f={f:.3f}u={fu/f:.3f}_spike_train.dat")
    raw_data = np.fromfile(path/filename, dtype=float).reshape(-1,2)
    if raw_data[-1, 0] > T:
        new_data = raw_data[raw_data[:,0]<=T,:]
        if log_queue is not None:
            log_queue.put([
                "processing file: '" + str(path/filename) + "' ...",
                f"raw file contains {raw_data.shape[0]:d} events, and last spike time is {raw_data[-1,0]:f}.",
                f"new file contains {new_data.shape[0]:d} events, and last spike time is {new_data[-1,0]:f}.",
                ])
        if not dry_run:
            save2bin(path/filename, new_data)

# cutting off the reduandent spike trains
def compress_data(path:Path=Path('./HH/data/EE/N=3/'), T:float=1e7, dry_run:bool=True):
    f_list = np.arange(16)*0.01 + 0.05
    fu_list = np.arange(21)*0.002 + 0.01
    ff, fufu = np.meshgrid(f_list, fu_list)

    m = Manager()
    queue = m.Queue()
    log_process = Process(target=mp_logger, args=(queue, path/'compress_data.log'))
    log_process.start()
    Parallel(n_jobs=8)(
        delayed(shrink_datafile)(path, f, fu, T, queue, dry_run) for f, fu in zip(ff.flatten(), fufu.flatten()))
    queue.put(None)
    log_process.join()
    log_process.close()

def scan_fu_process(f:float, fu:float, pm_causal:dict,
    run_times:int, shuffle:bool, use_exists:bool=True):
    _pm_causal = pm_causal.copy()
    _pm_causal['spk_fname']=_pm_causal['spk_fname'].split('f=')[0]+f'f={f:.3f}u={fu/f:.3f}'
    N = _pm_causal['N']
    _pm_causal['shuffle'] = shuffle
    cau = CausalityEstimator(**_pm_causal)
    arr = np.zeros((run_times, N, N), dtype=float)
    for idx in range(run_times):
        cau._run_estimation(regen=not use_exists)
        arr[idx] = cau.fetch_data()['TE'].to_numpy().reshape(N,N)
    return arr

def scan_s_process(s:float, pm_causal:dict,
    run_times:int, shuffle:bool, use_exists:bool=False):
    _pm_causal = pm_causal.copy()
    fname = _pm_causal['spk_fname']
    begin = fname.find('s=')
    end = fname.find('f=')
    _pm_causal['spk_fname'] = fname.replace(fname[begin:end], f's={s:.3f}')
    N = _pm_causal['N']
    _pm_causal['shuffle'] = shuffle
    arr = np.zeros((run_times, N, N), dtype=float)
    cau = CausalityEstimator(**_pm_causal)
    for idx in range(run_times):
        cau._run_estimation(regen=not use_exists)
        arr[idx] = cau.fetch_data()['TE'].to_numpy().reshape(N,N)
    return arr

from scipy import signal
from typing import Union

def spk_power_spectrum(pm:dict, fs: float=1000, idx:Union[int, list]=None,
                       T_range:tuple=(0,1000)) -> np.ndarray:
    """
    Calculates the power spectrum of a binary spike train.

    Args:
        pm (dict): Parameter dictionary.
        fs (float): Sampling frequency of the spike train.
        idx (Union[int, list]): 
            Index of the neuron to calculate the power spectrum.
            None for calculating the average power spectrum.
            Defaults to None.
        T_range (tuple): Time range of the spike train.

    Returns:
        freq (np.ndarray): Frequency array.
        psd (np.ndarray): Power spectrum.
    """
    N = int(pm['Ne']+pm['Ni'])
    spk_fname = f"{pm['path_input']}EE/N={N:d}/{pm['fname']:s}_spike_train.dat"
    n_time = 100
    with open(spk_fname, 'rb') as f:
        data_buff = f.read(8*2*N*n_time)
        spk_data = np.frombuffer(data_buff, dtype=np.float64).reshape(-1,2)
        while spk_data[-1,0] < T_range[1]:
            data_buff = f.read(8*2*N*n_time)
            data_len = int(len(data_buff)/16)
            if data_len == 0:
                print('reaching end of file')
                break
            spk_data_more = np.frombuffer(data_buff, dtype=np.float64).reshape(-1,2)
            spk_data = np.concatenate((spk_data, spk_data_more), axis=0)
    T_mask = (spk_data[:,0]>=T_range[0]) & (spk_data[:,0]<=T_range[1])
    spk_data = spk_data[T_mask,:]
    
    if idx is None:
        idx = np.arange(N)
    if hasattr(idx, '__len__'):
        for i in idx:
            binary_spk = np.zeros(int(spk_data[-1,0]/1e3*fs)+1, dtype=float)
            binary_spk[(spk_data[spk_data[:,1]==i,0]/1e3*fs).astype(int)] = 1
            # Calculate the Fourier transform of the spike train
            freq, _psd = signal.welch(
                binary_spk, fs, 
                nperseg=binary_spk.shape[0]/2, noverlap=binary_spk.shape[0]/4)
            psd = _psd if i==idx[0] else psd+_psd
        return freq, psd/len(idx)
    elif isinstance(idx, int):
        binary_spk = np.zeros(int(spk_data[-1,0]/1e3*fs)+1, dtype=float)
        binary_spk[(spk_data[spk_data[:,1]==idx,0]/1e3*fs).astype(int)] = 1
        # Calculate the Fourier transform of the spike train
        return signal.welch(
            binary_spk, fs,
            nperseg=binary_spk.shape[0]/2, noverlap=binary_spk.shape[0]/4)
    else:
        raise TypeError('idx must be int or list of int.')

# match cell-type, connectivity, masking to causality data
def match_features(data:pd.DataFrame, N:int, conn_file:str=None, weight_on:bool=False,
        Ni:int=0, EI_types:dict=None, verbose=True) -> pd.DataFrame:
    """match causality data other network features, and transform causal values to log10-scale.
        TE and TDMI are modified according to the quantitative relations.

    Args:
        data (pd.DataFrame): causality data.
        N (int): number of (excitatory) neurons.
        conn_file (str): filename of connectivity matrix.
            Both dense and sparse matrix supported. If None, then connection property won't be added.
        weight_on (bool): whether conn_file contain weight information. Only for sparse matrix.
        Ni (int, optional): number of inhibitory neurons, if nonzero, the total number of neuron N+Ni.
            Defaults to 0.
        EI_types (dict, optional): {'neuron_id':[...], 'EI_type':[...]}. Defaults to None.

    Returns:
        data_match: DataFrame of integrated data.
    """
    
    data_match = data.copy()
    
    # Transform causality column in data to log10-scale
    new_columns_map = {
        'log-TE': 'TE',
        'log-GC': 'GC',
        'log-MI': 'sum(MI)',
        'log-CC': 'sum(CC2)',
        'log-dp': 'Delta_p',
    }
    for key, val in new_columns_map.items():
        if val in data_match:
            data_match[key] = np.log10(np.abs(data_match[val]))
            if key in ('log-TE', 'log-MI'):
                data_match[key] += np.log10(2)

    N = N + Ni

    # match EI types
    if EI_types is None:
        data_match['pre_cell_type'] = ['E' if ele else 'I' for ele in data_match['pre_id'] < N-Ni]
        data_match['post_cell_type'] = ['E' if ele else 'I' for ele in data_match['post_id'] < N-Ni]
    else:
        if verbose:
            print('>> matching: EI types.')
        assert isinstance(EI_types, dict), 'EI_types should be a dict!'
        df_tmp = pd.DataFrame({'pre_id':EI_types['neuron_id'], 'pre_cell_type':EI_types['EI_type']})
        data_match = data_match.merge(df_tmp, how='left', on='pre_id')
        df_tmp = pd.DataFrame({'post_id':EI_types['neuron_id'], 'post_cell_type':EI_types['EI_type']})
        data_match = data_match.merge(df_tmp, how='left', on='post_id')

    # load connectivity matrix 
    if conn_file is not None:
        conn_file = Path(conn_file)
        if conn_file.suffix == '.npy':
            conn_raw = np.load(conn_file)
            if conn_raw.shape[0] != conn_raw.shape[1]:
                if verbose:
                    print('>> matching: sparse connectivity matrix.')
                if conn_raw.shape[0] == 2:
                    pre_id, post_id = (conn_raw).astype(int)
                elif conn_raw.shape[1] == 2:
                    pre_id, post_id = (conn_raw.T).astype(int)
            else:
                if verbose:
                    print('>> matching: dense connectivity matrix.')
                conn = conn_raw.astype(bool)
                pre_id, post_id = np.where(conn)
            conn_weight = None
        elif conn_file.suffix == '.dat':
            conn_raw = np.fromfile(conn_file, dtype=float)
            conn_weight = None
            if conn_raw.shape[0] >= N*N:
                if verbose:
                    print('>> matching: dense connectivity matrix.')
                conn = conn_raw[:int(N*N)].reshape(N,N).astype(bool)
                pre_id, post_id = np.where(conn)

                if conn_raw.shape[0] > N*N:
                    conn_weight = conn_raw[int(N*N):].reshape(N,N).astype(float)
                    conn_weight = conn_weight[pre_id, post_id]
            else:
                if verbose:
                    print('>> matching: sparse connectivity matrix.')
                if weight_on:
                    conn_raw = conn_raw.reshape(3,-1)
                    pre_id, post_id, conn_weight = conn_raw
                else:
                    conn_raw = conn_raw.reshape(2,-1)
                    pre_id, post_id = conn_raw

        conn_pairs = pd.DataFrame(
            {'pre_id':pre_id, 'post_id':post_id, 'connection':np.ones_like(pre_id, dtype=int)})
        # Merge conn_pairs with data
        data_match = data_match.merge(conn_pairs, how='left', on=['pre_id', 'post_id'])
        # Fill missing rows in 'connection' column with 0
        data_match['connection'] = data_match['connection'].fillna(0).astype(int)

        # merge connection strength if exist
        if conn_weight is not None:
            weight_pairs = pd.DataFrame(
                {'pre_id':pre_id, 'post_id':post_id, 'weight':conn_weight})
            data_match = data_match.merge(weight_pairs, how='left', on=['pre_id', 'post_id'])
            data_match['weight'].fillna(0, inplace=True)
            if verbose:
                print('>> matching: connection weights.')

    # drop inf and nan rows, mainly self-connections
    data_match.drop('TE(l=5)', inplace=True, errors='ignore', axis=1)   # drop TE(l=5) column, which is not used in analysis
    data_match.replace([np.inf, -np.inf], np.nan, inplace=True)
    data_match.dropna(inplace=True)
    return data_match


def find_first2peaks(data):
    peak_ids, _ = find_peaks(data, height=0)
    if len(peak_ids) < 2:
        return peak_ids
    peak_vals = data[peak_ids]
    peak_ids_ids = np.argsort(peak_vals)
    return peak_ids[peak_ids_ids[-2:]]


from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, average_precision_score,
)


def binary_classification_metrics(y_true, y_pred) -> dict:
    """
    Compute accuracy, precision, recall, false discovery rate, F1 score, and
    confusion matrix for a binary reconstruction against ground truth.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).

    Returns:
        dict with keys 'accuracy', 'precision', 'recall', 'fdr', 'f1',
        and 'confusion_matrix' (array [[tn, fp], [fn, tp]]).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    fdr = fp / (tp + fp) if (tp + fp) > 0 else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else np.nan)
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'fdr': fdr,
        'f1': f1,
        'confusion_matrix': np.array([[tn, fp], [fn, tp]]),
    }


def reconstruction_analysis(data: pd.DataFrame,
                            hist_range: tuple = None,
                            nbins: int = 100,
                            fit_p0: list = None,
                            EI_mask: str = None,
                            hist_type: str = 'log', # not implemented yet
                            weight_hist_type: str = 'linear',
                            algorithm:str='curve_fit') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform reconstruction analysis on the given data.

    Args:
        data (pd.DataFrame): The input data for analysis.
        hist_range (tuple, optional): The range of histogram value. Defaults to None.
        nbins (int, optional): The number of bins for histogram. Defaults to 100.
        fit_p0 (list, optional): The initial parameters for bimodal Gaussian fitting.
                                 Defaults to None.
        EI_mask (str, optional): The mask for filtering data based on cell E/I type.
                                 Defaults to None.
        hist_type (str, optional): The type of histogram for causality values and dp values.
                                   Defaults to 'log'. [TODO] not implemented yet.
        weight_hist_type (str, optional): The type of histogram for connection strength.
                                          Defaults to 'linear'.
        algorithm (str, optional): The algorithm for fitting GMM. Options: 'curve_fit', 'EM'.
                                   Defaults to 'fit'.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            A tuple containing the reconstructed data and the analysis results.
            Note: if ground truth is not available, then the reconstruction performance won't be evaluated.

    Raises:
        ValueError: If the EI_mask is invalid.

    """
    fig_data_keys = ['roc_gt', 'roc_blind', 'pr_curve_gt',
        'hist', 'hist_conn', 'hist_disconn', 'hist_error', 'edges',
        'log_norm_fit_pval', 'th_gauss', 'th_svm',
        'acc_gauss', 'acc_svm', 'ppv_gauss', 'ppv_svm',
        'precision_gauss', 'precision_svm', 'recall_gauss', 'recall_svm',
        'fdr_gauss', 'fdr_svm', 'f1_gauss', 'f1_svm',
        'confmat_gauss', 'confmat_svm',
        'auc_gauss', 'auc_svm', 'pr_auc_gt',
    ]
    data_fig = {key: {} for key in fig_data_keys}
    data_recon = data.copy()

    if EI_mask is not None:
        if EI_mask == 'E':
            data_recon = data_recon[data_recon['pre_cell_type'].eq('E')]
        elif EI_mask == 'I':
            data_recon = data_recon[data_recon['pre_cell_type'].eq('I')]
        else:
            raise ValueError('EI_mask error!')

    # merge connection strength if exist
    if 'weight' in data_recon:
        if weight_hist_type == 'log':
            counts, bins = np.histogram(
                np.log10(data_recon[data_recon['connection'].eq(1)]['weight']), bins=40)
        elif weight_hist_type == 'linear':
            counts, bins = np.histogram(
                data_recon[data_recon['connection'].eq(1)]['weight'], bins=40)
        else:
            raise ValueError('weight_hist_type error!')
        for key in data_fig.keys():
            if key == 'hist':
                data_fig[key]['conn']  = counts.copy()
            elif key == 'edges':
                data_fig[key]['conn'] = bins[:-1].copy()
            else:
                data_fig[key]['conn'] = np.nan

    if 'connection' in data_recon:
        ratio = data_recon['connection'].mean()

    if hist_range is None:
        # determine histogram value range
        hist_range = (np.floor(data_recon[['log-TE', 'log-GC', 'log-MI', 'log-CC']].min().min()),
                      np.ceil(data_recon[['log-TE', 'log-GC', 'log-MI', 'log-CC']].max()).max())

    counts, bins = np.histogram(data_recon['log-dp'], bins=nbins, density=True)
    for key in data_fig.keys():
        if key == 'hist':
            data_fig[key]['dp']  = counts.copy()
        elif key == 'edges':
            data_fig[key]['dp'] = bins[:-1].copy()
        else:
            data_fig[key]['dp'] = np.nan

    for key in ('CC', 'MI', 'GC', 'TE'):
        if 'connection' in data_recon:
            counts_total = np.zeros(nbins)
            for i, hist_key in enumerate(('hist_disconn', 'hist_conn')):
                buffer = data_recon[data_recon['connection'].eq(i)][f'log-{key}']
                if len(buffer)>0:
                    counts, bins = np.histogram(buffer, bins=nbins, range=hist_range, density=True)
                else:
                    counts, bins = np.histogram(buffer, bins=nbins, range=hist_range)
                    counts = counts.astype(float)
                counts *= np.abs(1-i-ratio)
                counts_total += counts.copy()
                data_fig[hist_key][key] = counts.copy()
            data_fig['edges'][key] = bins[:-1].copy()
            data_fig['hist'][key] = counts_total.copy()
        else:
            counts_total, bins = np.histogram(data_recon[f'log-{key}'], bins=nbins, range=hist_range, density=True)
            data_fig['edges'][key] = bins[:-1].copy()
            data_fig['hist'][key] = counts_total.copy()
            data_fig['hist_conn'][key] = np.nan
            data_fig['hist_disconn'][key] = np.nan

        # SVM classification causal values
        if fit_p0 is None:
            if 'connection' in data_recon:
                disconn_peak_id = data_fig['hist_disconn'][key].argmax()
                conn_peak_id = data_fig['hist_conn'][key].argmax()
                fit_p0 = [0.5, bins[disconn_peak_id], bins[conn_peak_id], .1, .1]
            else:
                peak_ids = find_first2peaks(data_fig['hist'][key])
                if len(peak_ids) == 1:
                    fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[0]], .1, .1]
                else:
                    fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[1]], .1, .1]
        try:
            th_svm = svm_1d(data_recon[f'log-{key}'].to_numpy(), data_recon['connection'].to_numpy())
            data_fig['th_svm'][key] = th_svm
            data_recon[f'recon-svm-{key}'] = (data_recon[f'log-{key}'] >= th_svm).astype(int)
            if 'connection' in data_recon:
                metrics = binary_classification_metrics(data_recon['connection'], data_recon[f'recon-svm-{key}'])
                data_fig['acc_svm'][key] = metrics['accuracy']
                data_fig['ppv_svm'][key] = metrics['precision']
                data_fig['precision_svm'][key] = metrics['precision']
                data_fig['recall_svm'][key] = metrics['recall']
                data_fig['fdr_svm'][key] = metrics['fdr']
                data_fig['f1_svm'][key] = metrics['f1']
                data_fig['confmat_svm'][key] = metrics['confusion_matrix']
            else:
                data_fig['acc_svm'][key] = np.nan
                data_fig['ppv_svm'][key] = np.nan
                data_fig['precision_svm'][key] = np.nan
                data_fig['recall_svm'][key] = np.nan
                data_fig['fdr_svm'][key] = np.nan
                data_fig['f1_svm'][key] = np.nan
                data_fig['confmat_svm'][key] = np.nan
        except:
            print("Warning: no ground truth, SVM classification failed!")
            data_recon[f'recon-svm-{key}'] = np.nan
            data_fig['th_svm'][key] = np.nan
            data_fig['acc_svm'][key] = np.nan
            data_fig['ppv_svm'][key] = np.nan
            data_fig['precision_svm'][key] = np.nan
            data_fig['recall_svm'][key] = np.nan
            data_fig['fdr_svm'][key] = np.nan
            data_fig['f1_svm'][key] = np.nan
            data_fig['confmat_svm'][key] = np.nan

        # Double Gaussian Anaylsis
        if algorithm == 'curve_fit':
            popt, th_gauss, fpr, tpr = Double_Gaussian_Analysis(counts_total, bins, p0=fit_p0)
        elif algorithm == 'EM':
            popt, th_gauss, fpr, tpr = EM(data_recon[f'log-{key}'].to_numpy(), p0=fit_p0)
        if popt is not None:
            data_fig['th_gauss'][key] = th_gauss
            data_fig['log_norm_fit_pval'][key] = popt
            data_fig['roc_blind'][key] = np.vstack((fpr, tpr))
            # plot double Gaussian based ROC
            auc = -np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2)
            data_fig['auc_gauss'][key] = auc

            # calculate reconstruction accuracy
            data_recon[f'recon-gauss-{key}'] = (data_recon[f'log-{key}'] >= th_gauss).astype(int)
            if 'connection' in data_recon:
                metrics = binary_classification_metrics(data_recon['connection'], data_recon[f'recon-gauss-{key}'])
                error_mask = np.logical_xor(data_recon['connection'], data_recon[f'recon-gauss-{key}'])
                data_fig['acc_gauss'][key] = metrics['accuracy']
                data_fig['ppv_gauss'][key] = metrics['precision']
                data_fig['precision_gauss'][key] = metrics['precision']
                data_fig['recall_gauss'][key] = metrics['recall']
                data_fig['fdr_gauss'][key] = metrics['fdr']
                data_fig['f1_gauss'][key] = metrics['f1']
                data_fig['confmat_gauss'][key] = metrics['confusion_matrix']
                counts_error, _ = np.histogram(data_recon[f'log-{key}'][error_mask], bins=nbins, range=hist_range, density=True)
                data_fig['hist_error'][key] = counts_error.copy()
            else:
                data_fig['acc_gauss'][key] = np.nan
                data_fig['ppv_gauss'][key] = np.nan
                data_fig['precision_gauss'][key] = np.nan
                data_fig['recall_gauss'][key] = np.nan
                data_fig['fdr_gauss'][key] = np.nan
                data_fig['f1_gauss'][key] = np.nan
                data_fig['confmat_gauss'][key] = np.nan
                data_fig['hist_error'][key] = np.nan
        else:
            print("Warning: Double Gaussian Anaylsis failed!")
            data_recon[f'recon-gauss-{key}'] = np.nan
            data_fig['th_gauss'][key] = np.nan
            data_fig['log_norm_fit_pval'][key] = np.nan
            data_fig['roc_blind'][key] = np.nan
            data_fig['auc_gauss'][key] = np.nan
            data_fig['acc_gauss'][key] = np.nan
            data_fig['ppv_gauss'][key] = np.nan
            data_fig['precision_gauss'][key] = np.nan
            data_fig['recall_gauss'][key] = np.nan
            data_fig['fdr_gauss'][key] = np.nan
            data_fig['f1_gauss'][key] = np.nan
            data_fig['confmat_gauss'][key] = np.nan
            data_fig['hist_error'][key] = np.nan

        if 'connection' in data_recon:
            fpr, tpr, _ = roc_curve(data_recon['connection'], data_recon[f'log-{key}'])
            data_fig['roc_gt'][key] = np.vstack((fpr, tpr))
            try:
                auc = roc_auc_score(data_recon['connection'], data_recon[f'log-{key}'])
            except ValueError:
                print("Warning: only one class, AUC calculation error!")
                auc = np.nan
            try:
                pr_precision, pr_recall, _ = precision_recall_curve(data_recon['connection'], data_recon[f'log-{key}'])
                data_fig['pr_curve_gt'][key] = np.vstack((pr_precision, pr_recall))
                data_fig['pr_auc_gt'][key] = average_precision_score(data_recon['connection'], data_recon[f'log-{key}'])
            except ValueError:
                print("Warning: only one class, PR-AUC calculation error!")
                data_fig['pr_curve_gt'][key] = np.nan
                data_fig['pr_auc_gt'][key] = np.nan
        else:
            data_fig['roc_gt'][key] = np.nan
            data_fig['pr_curve_gt'][key] = np.nan
            data_fig['pr_auc_gt'][key] = np.nan
            auc = np.nan
        data_fig['auc_svm'][key] = auc

    # Reorder columns in data
    if 'connection' in data_recon:
        new_columns = ['pre_id', 'post_id', 'connection', 'recon-svm-TE', 'recon-gauss-TE', 'log-TE', 'log-GC', 'log-MI', 'log-CC', 'log-dp']
    else:
        new_columns = ['pre_id', 'post_id', 'recon-svm-TE', 'recon-gauss-TE', 'log-TE', 'log-GC', 'log-MI', 'log-CC', 'log-dp']
    other_columns = [col for col in data_recon.columns if col not in new_columns]
    data_recon = data_recon[new_columns + other_columns]
        
    return data_recon, pd.DataFrame(data_fig)

def reconstruction_analysis_TE(data: pd.DataFrame,
                            hist_range: tuple = None,
                            nbins: int = 100,
                            fit_p0: list = None,
                            EI_mask: str = None,
                            hist_type: str = 'log', # not implemented yet
                            weight_hist_type: str = 'linear',
                            algorithm:str='curve_fit') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform reconstruction analysis on the given data.

    Args:
        data (pd.DataFrame): The input data for analysis.
        hist_range (tuple, optional): The range of histogram value. Defaults to None.
        nbins (int, optional): The number of bins for histogram. Defaults to 100.
        fit_p0 (list, optional): The initial parameters for bimodal Gaussian fitting.
                                 Defaults to None.
        EI_mask (str, optional): The mask for filtering data based on cell E/I type.
                                 Defaults to None.
        hist_type (str, optional): The type of histogram for causality values and dp values.
                                   Defaults to 'log'. [TODO] not implemented yet.
        weight_hist_type (str, optional): The type of histogram for connection strength.
                                          Defaults to 'linear'.
        algorithm (str, optional): The algorithm for fitting GMM. Options: 'curve_fit', 'EM'.
                                   Defaults to 'fit'.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            A tuple containing the reconstructed data and the analysis results.
            Note: if ground truth is not available, then the reconstruction performance won't be evaluated.

    Raises:
        ValueError: If the EI_mask is invalid.

    """
    fig_data_keys = ['roc_gt', 'roc_blind', 'pr_curve_gt',
        'hist', 'hist_conn', 'hist_disconn', 'hist_error', 'edges',
        'log_norm_fit_pval', 'th_gauss', 'th_svm',
        'acc_gauss', 'acc_svm', 'ppv_gauss', 'ppv_svm',
        'precision_gauss', 'precision_svm', 'recall_gauss', 'recall_svm',
        'fdr_gauss', 'fdr_svm', 'f1_gauss', 'f1_svm',
        'confmat_gauss', 'confmat_svm',
        'auc_gauss', 'auc_svm', 'pr_auc_gt',
    ]
    data_fig = {key: {} for key in fig_data_keys}
    data_recon = data.copy()

    if EI_mask is not None:
        if EI_mask == 'E':
            data_recon = data_recon[data_recon['pre_cell_type'].eq('E')]
        elif EI_mask == 'I':
            data_recon = data_recon[data_recon['pre_cell_type'].eq('E')]
        else:
            raise ValueError('EI_mask error!')

    # merge connection strength if exist
    if 'weight' in data_recon:
        if weight_hist_type == 'log':
            counts, bins = np.histogram(
                np.log10(data_recon[data_recon['connection'].eq(1)]['weight']), bins=40)
        elif weight_hist_type == 'linear':
            counts, bins = np.histogram(
                data_recon[data_recon['connection'].eq(1)]['weight'], bins=40)
        else:
            raise ValueError('weight_hist_type error!')
        for key in data_fig.keys():
            if key == 'hist':
                data_fig[key]['conn']  = counts.copy()
            elif key == 'edges':
                data_fig[key]['conn'] = bins[:-1].copy()
            else:
                data_fig[key]['conn'] = np.nan

    if 'connection' in data_recon:
        ratio = data_recon['connection'].mean()

    if hist_range is None:
        # determine histogram value range
        if hist_type == 'log':
            hist_range = (np.floor(data_recon['log-TE'].min()),
                          np.ceil(data_recon['log-TE'].max()))
        elif hist_type == 'linear':
            hist_range = (data_recon['TE'].min(),
                          data_recon['TE'].max())

    counts, bins = np.histogram(data_recon['log-dp'], bins=nbins, density=True)
    for key in data_fig.keys():
        if key == 'hist':
            data_fig[key]['dp']  = counts.copy()
        elif key == 'edges':
            data_fig[key]['dp'] = bins[:-1].copy()
        else:
            data_fig[key]['dp'] = np.nan

    if hist_type == 'log':
        data_key = f'log-TE'
    else:
        data_key = 'TE'
    key = 'TE'
    if 'connection' in data_recon:
        counts_total = np.zeros(nbins)
        for i, hist_key in enumerate(('hist_disconn', 'hist_conn')):
            buffer = data_recon[data_recon['connection'].eq(i)][data_key]
            if len(buffer)>0:
                counts, bins = np.histogram(buffer, bins=nbins, range=hist_range, density=True)
            else:
                counts, bins = np.histogram(buffer, bins=nbins, range=hist_range)
                counts = counts.astype(float)
            counts *= np.abs(1-i-ratio)
            counts_total += counts.copy()
            data_fig[hist_key][key] = counts.copy()
        data_fig['edges'][key] = bins[:-1].copy()
        data_fig['hist'][key] = counts_total.copy()
    else:
        counts_total, bins = np.histogram(data_recon[data_key], bins=nbins, range=hist_range, density=True)
        data_fig['edges'][key] = bins[:-1].copy()
        data_fig['hist'][key] = counts_total.copy()
        data_fig['hist_conn'][key] = np.nan
        data_fig['hist_disconn'][key] = np.nan

    # SVM classification causal values
    if fit_p0 is None:
        if 'connection' in data_recon:
            disconn_peak_id = data_fig['hist_disconn'][key].argmax()
            conn_peak_id = data_fig['hist_conn'][key].argmax()
            fit_p0 = [0.5, bins[disconn_peak_id], bins[conn_peak_id], 1e-5, 1e-5]
            print(fit_p0)
        else:
            peak_ids = find_first2peaks(data_fig['hist'][key])
            if len(peak_ids) == 1:
                fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[0]], 1e-5, 1e-5]
            else:
                fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[1]], 1e-5, 1e-5]
    try:
        th_svm = svm_1d(data_recon[data_key].to_numpy(), data_recon['connection'].to_numpy())
        data_fig['th_svm'][key] = th_svm
        data_recon[f'recon-svm-{key}'] = (data_recon[data_key] >= th_svm).astype(int)
        if 'connection' in data_recon:
            metrics = binary_classification_metrics(data_recon['connection'], data_recon[f'recon-svm-{key}'])
            data_fig['acc_svm'][key] = metrics['accuracy']
            data_fig['ppv_svm'][key] = metrics['precision']
            data_fig['precision_svm'][key] = metrics['precision']
            data_fig['recall_svm'][key] = metrics['recall']
            data_fig['fdr_svm'][key] = metrics['fdr']
            data_fig['f1_svm'][key] = metrics['f1']
            data_fig['confmat_svm'][key] = metrics['confusion_matrix']
        else:
            data_fig['acc_svm'][key] = np.nan
            data_fig['ppv_svm'][key] = np.nan
            data_fig['precision_svm'][key] = np.nan
            data_fig['recall_svm'][key] = np.nan
            data_fig['fdr_svm'][key] = np.nan
            data_fig['f1_svm'][key] = np.nan
            data_fig['confmat_svm'][key] = np.nan
    except:
        print("Warning: no ground truth, SVM classification failed!")
        data_recon[f'recon-svm-{key}'] = np.nan
        data_fig['th_svm'][key] = np.nan
        data_fig['acc_svm'][key] = np.nan
        data_fig['ppv_svm'][key] = np.nan
        data_fig['precision_svm'][key] = np.nan
        data_fig['recall_svm'][key] = np.nan
        data_fig['fdr_svm'][key] = np.nan
        data_fig['f1_svm'][key] = np.nan
        data_fig['confmat_svm'][key] = np.nan

    # Double Gaussian Anaylsis
    if algorithm == 'curve_fit':
        popt, th_gauss, fpr, tpr = Double_Gaussian_Analysis(counts_total, bins, p0=fit_p0)
    elif algorithm == 'EM':
        popt, th_gauss, fpr, tpr = EM(data_recon[data_key].to_numpy(), p0=fit_p0)
    if popt is not None:
        data_fig['th_gauss'][key] = th_gauss
        data_fig['log_norm_fit_pval'][key] = popt
        data_fig['roc_blind'][key] = np.vstack((fpr, tpr))
        # plot double Gaussian based ROC
        auc = -np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2)
        data_fig['auc_gauss'][key] = auc

        # calculate reconstruction accuracy
        data_recon[f'recon-gauss-{key}'] = (data_recon[data_key] >= th_gauss).astype(int)
        if 'connection' in data_recon:
            metrics = binary_classification_metrics(data_recon['connection'], data_recon[f'recon-gauss-{key}'])
            error_mask = np.logical_xor(data_recon['connection'], data_recon[f'recon-gauss-{key}'])
            data_fig['acc_gauss'][key] = metrics['accuracy']
            data_fig['ppv_gauss'][key] = metrics['precision']
            data_fig['precision_gauss'][key] = metrics['precision']
            data_fig['recall_gauss'][key] = metrics['recall']
            data_fig['fdr_gauss'][key] = metrics['fdr']
            data_fig['f1_gauss'][key] = metrics['f1']
            data_fig['confmat_gauss'][key] = metrics['confusion_matrix']
            counts_error, _ = np.histogram(data_recon[data_key][error_mask], bins=nbins, range=hist_range, density=True)
            data_fig['hist_error'][key] = counts_error.copy()
        else:
            data_fig['acc_gauss'][key] = np.nan
            data_fig['ppv_gauss'][key] = np.nan
            data_fig['precision_gauss'][key] = np.nan
            data_fig['recall_gauss'][key] = np.nan
            data_fig['fdr_gauss'][key] = np.nan
            data_fig['f1_gauss'][key] = np.nan
            data_fig['confmat_gauss'][key] = np.nan
            data_fig['hist_error'][key] = np.nan
    else:
        print("Warning: Double Gaussian Anaylsis failed!")
        data_recon[f'recon-gauss-{key}'] = np.nan
        data_fig['th_gauss'][key] = np.nan
        data_fig['log_norm_fit_pval'][key] = np.nan
        data_fig['roc_blind'][key] = np.nan
        data_fig['auc_gauss'][key] = np.nan
        data_fig['acc_gauss'][key] = np.nan
        data_fig['ppv_gauss'][key] = np.nan
        data_fig['precision_gauss'][key] = np.nan
        data_fig['recall_gauss'][key] = np.nan
        data_fig['fdr_gauss'][key] = np.nan
        data_fig['f1_gauss'][key] = np.nan
        data_fig['confmat_gauss'][key] = np.nan
        data_fig['hist_error'][key] = np.nan

    if 'connection' in data_recon:
        fpr, tpr, _ = roc_curve(data_recon['connection'], data_recon[data_key])
        data_fig['roc_gt'][key] = np.vstack((fpr, tpr))
        try:
            auc = roc_auc_score(data_recon['connection'], data_recon[data_key])
        except ValueError:
            print("Warning: only one class, AUC calculation error!")
            auc = np.nan
        try:
            pr_precision, pr_recall, _ = precision_recall_curve(data_recon['connection'], data_recon[data_key])
            data_fig['pr_curve_gt'][key] = np.vstack((pr_precision, pr_recall))
            data_fig['pr_auc_gt'][key] = average_precision_score(data_recon['connection'], data_recon[data_key])
        except ValueError:
            print("Warning: only one class, PR-AUC calculation error!")
            data_fig['pr_curve_gt'][key] = np.nan
            data_fig['pr_auc_gt'][key] = np.nan
    else:
        data_fig['roc_gt'][key] = np.nan
        data_fig['pr_curve_gt'][key] = np.nan
        data_fig['pr_auc_gt'][key] = np.nan
        auc = np.nan
    data_fig['auc_svm'][key] = auc

    # Reorder columns in data
    if 'connection' in data_recon:
        new_columns = ['pre_id', 'post_id', 'connection', 'recon-svm-TE', 'recon-gauss-TE', 'log-TE', 'log-GC', 'log-MI', 'log-CC', 'log-dp']
    else:
        new_columns = ['pre_id', 'post_id', 'recon-svm-TE', 'recon-gauss-TE', 'log-TE', 'log-GC', 'log-MI', 'log-CC', 'log-dp']
    other_columns = [col for col in data_recon.columns if col not in new_columns]
    data_recon = data_recon[new_columns + other_columns]
        
    return data_recon, pd.DataFrame(data_fig)


def _reconstruction_analysis(
    data: pd.DataFrame, x:str, gt:str='connection', hist_range: tuple = None, nbins: int = 100,
    fit_p0: list = None, EI_mask: str = None, hist_type: str = 'linear', # not implemented yet
    weight_hist_type: str = 'linear',
    algorithm:str='curve_fit') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform reconstruction analysis on the given data.

    Args:
        data (pd.DataFrame): The input data for analysis.
        hist_range (tuple, optional): The range of histogram value. Defaults to None.
        nbins (int, optional): The number of bins for histogram. Defaults to 100.
        fit_p0 (list, optional): The initial parameters for bimodal Gaussian fitting.
                                 Defaults to None.
        EI_mask (str, optional): The mask for filtering data based on cell E/I type.
                                 Defaults to None.
        hist_type (str, optional): The type of histogram for causality values and dp values.
                                   Defaults to 'log'. [TODO] not implemented yet.
        weight_hist_type (str, optional): The type of histogram for connection strength.
                                          Defaults to 'linear'.
        algorithm (str, optional): The algorithm for fitting GMM. Options: 'curve_fit', 'EM'.
                                   Defaults to 'fit'.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            A tuple containing the reconstructed data and the analysis results.
            Note: if ground truth is not available, then the reconstruction performance won't be evaluated.

    Raises:
        ValueError: If the EI_mask is invalid.

    """
    # fig_data_keys = ['roc_gt', 'roc_blind', 
    #     'hist', 'hist_conn', 'hist_disconn', 'hist_error', 'edges', 
    #     'log_norm_fit_pval', 'th_gauss', 'th_svm', 
    #     'acc_gauss', 'acc_svm', 'ppv_gauss', 'ppv_svm',
    #     'auc_gauss', 'auc_svm',
    # ]
    data_fig = {}
    data_recon = data.copy()
    
    # if EI_mask is not None:
    #     if EI_mask == 'E':
    #         data_recon = data_recon[data_recon['pre_cell_type'].eq('E')]
    #     elif EI_mask == 'I':
    #         data_recon = data_recon[data_recon['pre_cell_type'].eq('E')]
    #     else:
    #         raise ValueError('EI_mask error!')

    # merge connection strength if exist
    # if 'weight' in data_recon:
    #     if weight_hist_type == 'log':
    #         counts, bins = np.histogram(
    #             np.log10(data_recon[data_recon[gt].eq(1)]['weight']), bins=40)
    #     elif weight_hist_type == 'linear':
    #         counts, bins = np.histogram(
    #             data_recon[data_recon[gt].eq(1)]['weight'], bins=40)
    #     else:
    #         raise ValueError('weight_hist_type error!')
    #     for key in data_fig.keys():
    #         if key == 'hist':
    #             data_fig[key]['conn']  = counts.copy()
    #         elif key == 'edges':
    #             data_fig[key]['conn'] = bins[:-1].copy()
    #         else:
    #             data_fig[key]['conn'] = np.nan

    if gt is not None and gt in data_recon:
        ratio = data_recon[gt].mean()

    if hist_type == 'log':
        value_key = f'log-{x}'
    else:
        value_key = x
    if hist_range is None:
        # determine histogram value range
        if hist_type == 'log':
            hist_range = (np.floor(data_recon[value_key].min()),
                          np.ceil(data_recon[value_key].max()))
        else:
            hist_range = (data_recon[value_key].min(),
                          data_recon[value_key].max())

    if gt is not None and gt in data_recon:
        counts_total = np.zeros(nbins)
        for i, hist_key in enumerate(('hist_disconn', 'hist_conn')):
            buffer = data_recon[data_recon[gt].eq(i)][value_key]
            if len(buffer)>0:
                counts, bins = np.histogram(buffer, bins=nbins, range=hist_range, density=True)
            else:
                counts, bins = np.histogram(buffer, bins=nbins, range=hist_range)
                counts = counts.astype(float)
            counts *= np.abs(1-i-ratio)
            counts_total += counts.copy()
            data_fig[hist_key] = counts.copy()
        data_fig['edges'] = bins[:-1].copy()
        data_fig['hist'] = counts_total.copy()
    else:
        counts_total, bins = np.histogram(data_recon[value_key], bins=nbins, range=hist_range, density=True)
        data_fig['edges'] = bins[:-1].copy()
        data_fig['hist'] = counts_total.copy()
        data_fig['hist_conn'] = np.nan
        data_fig['hist_disconn'] = np.nan

    # SVM classification causal values
    if fit_p0 is None:
        if gt is not None and gt in data_recon:
            disconn_peak_id = data_fig['hist_disconn'].argmax()
            conn_peak_id = data_fig['hist_conn'].argmax()
            fit_p0 = [0.5, bins[disconn_peak_id], bins[conn_peak_id], 1e-4, 1e-4]
        else:
            peak_ids = find_first2peaks(data_fig['hist'])
            if len(peak_ids) == 1:
                fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[0]], 1e-4, 1e-4]
            else:
                fit_p0 = [0.5, bins[peak_ids[0]], bins[peak_ids[1]], 1e-4, 1e-4]
    try:
        th_svm = svm_1d(data_recon[value_key].to_numpy(), data_recon[gt].to_numpy())
        data_fig['th_svm'] = th_svm
        data_recon[f'recon-svm-{x}'] = (data_recon[value_key] >= th_svm).astype(int)
        if gt is not None and gt in data_recon:
            metrics = binary_classification_metrics(data_recon[gt], data_recon[f'recon-svm-{x}'])
            data_fig['acc_svm'] = metrics['accuracy']
            data_fig['ppv_svm'] = metrics['precision']
            data_fig['precision_svm'] = metrics['precision']
            data_fig['recall_svm'] = metrics['recall']
            data_fig['fdr_svm'] = metrics['fdr']
            data_fig['f1_svm'] = metrics['f1']
            data_fig['confmat_svm'] = metrics['confusion_matrix']
        else:
            data_fig['acc_svm'] = np.nan
            data_fig['ppv_svm'] = np.nan
            data_fig['precision_svm'] = np.nan
            data_fig['recall_svm'] = np.nan
            data_fig['fdr_svm'] = np.nan
            data_fig['f1_svm'] = np.nan
            data_fig['confmat_svm'] = np.nan
    except:
        print("Warning: no ground truth, SVM classification failed!")
        data_recon[f'recon-svm-{x}'] = np.nan
        data_fig['th_svm'] = np.nan
        data_fig['acc_svm'] = np.nan
        data_fig['ppv_svm'] = np.nan
        data_fig['precision_svm'] = np.nan
        data_fig['recall_svm'] = np.nan
        data_fig['fdr_svm'] = np.nan
        data_fig['f1_svm'] = np.nan
        data_fig['confmat_svm'] = np.nan

    # Double Gaussian Anaylsis
    if algorithm == 'curve_fit':
        popt, th_gauss, fpr, tpr = Double_Gaussian_Analysis(counts_total, bins, p0=fit_p0)
    elif algorithm == 'EM':
        # print(fit_p0)
        popt, th_gauss, fpr, tpr = EM(data_recon[value_key].to_numpy(), p0=fit_p0)
    if popt is not None:
        data_fig['th_gauss'] = th_gauss
        data_fig['log_norm_fit_pval'] = popt
        data_fig['roc_blind'] = np.vstack((fpr, tpr))
        # plot double Gaussian based ROC
        auc = -np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])/2)
        data_fig['auc_gauss'] = auc

        # calculate reconstruction accuracy
        data_recon[f'recon-gauss-{x}'] = (data_recon[value_key] >= th_gauss).astype(int)
        if gt is not None and gt in data_recon:
            metrics = binary_classification_metrics(data_recon[gt], data_recon[f'recon-gauss-{x}'])
            error_mask = np.logical_xor(data_recon[gt], data_recon[f'recon-gauss-{x}'])
            data_fig['acc_gauss'] = metrics['accuracy']
            data_fig['ppv_gauss'] = metrics['precision']
            data_fig['precision_gauss'] = metrics['precision']
            data_fig['recall_gauss'] = metrics['recall']
            data_fig['fdr_gauss'] = metrics['fdr']
            data_fig['f1_gauss'] = metrics['f1']
            data_fig['confmat_gauss'] = metrics['confusion_matrix']
            counts_error, _ = np.histogram(data_recon[value_key][error_mask], bins=nbins, range=hist_range, density=True)
            data_fig['hist_error'] = counts_error.copy()
        else:
            data_fig['acc_gauss'] = np.nan
            data_fig['ppv_gauss'] = np.nan
            data_fig['precision_gauss'] = np.nan
            data_fig['recall_gauss'] = np.nan
            data_fig['fdr_gauss'] = np.nan
            data_fig['f1_gauss'] = np.nan
            data_fig['confmat_gauss'] = np.nan
            data_fig['hist_error'] = np.nan
    else:
        print("Warning: Double Gaussian Anaylsis failed!")
        data_recon[f'recon-gauss-{x}'] = np.nan
        data_fig['th_gauss'] = np.nan
        data_fig['log_norm_fit_pval'] = np.nan
        data_fig['roc_blind'] = np.nan
        data_fig['auc_gauss'] = np.nan
        data_fig['acc_gauss'] = np.nan
        data_fig['ppv_gauss'] = np.nan
        data_fig['precision_gauss'] = np.nan
        data_fig['recall_gauss'] = np.nan
        data_fig['fdr_gauss'] = np.nan
        data_fig['f1_gauss'] = np.nan
        data_fig['confmat_gauss'] = np.nan
        data_fig['hist_error'] = np.nan

    # K-means unsupervised clustering
    try:
        th_kmeans = kmeans_1d(data_recon[value_key].to_numpy(), init='k-means++')
        data_fig['th_kmeans'] = th_kmeans
        data_recon[f'recon-kmeans-{x}'] = (data_recon[value_key] >= th_kmeans).astype(int)
        if gt is not None and gt in data_recon:
            metrics = binary_classification_metrics(data_recon[gt], data_recon[f'recon-kmeans-{x}'])
            data_fig['acc_kmeans'] = metrics['accuracy']
            data_fig['ppv_kmeans'] = metrics['precision']
            data_fig['precision_kmeans'] = metrics['precision']
            data_fig['recall_kmeans'] = metrics['recall']
            data_fig['fdr_kmeans'] = metrics['fdr']
            data_fig['f1_kmeans'] = metrics['f1']
            data_fig['confmat_kmeans'] = metrics['confusion_matrix']
        else:
            data_fig['acc_kmeans'] = np.nan
            data_fig['ppv_kmeans'] = np.nan
            data_fig['precision_kmeans'] = np.nan
            data_fig['recall_kmeans'] = np.nan
            data_fig['fdr_kmeans'] = np.nan
            data_fig['f1_kmeans'] = np.nan
            data_fig['confmat_kmeans'] = np.nan
    except:
        print("Warning: kmeans classification failed!")
        data_recon[f'recon-kmeans-{x}'] = np.nan
        data_fig['th_kmeans'] = np.nan
        data_fig['acc_kmeans'] = np.nan
        data_fig['ppv_kmeans'] = np.nan
        data_fig['precision_kmeans'] = np.nan
        data_fig['recall_kmeans'] = np.nan
        data_fig['fdr_kmeans'] = np.nan
        data_fig['f1_kmeans'] = np.nan
        data_fig['confmat_kmeans'] = np.nan

    if gt is not None and gt in data_recon:
        fpr, tpr, _ = roc_curve(data_recon[gt], data_recon[value_key])
        data_fig['roc_gt'] = np.vstack((fpr, tpr))
        try:
            auc = roc_auc_score(data_recon[gt], data_recon[value_key])
        except ValueError:
            print("Warning: only one class, AUC calculation error!")
            auc = np.nan
        try:
            pr_precision, pr_recall, _ = precision_recall_curve(data_recon[gt], data_recon[value_key])
            data_fig['pr_curve_gt'] = np.vstack((pr_precision, pr_recall))
            data_fig['pr_auc_gt'] = average_precision_score(data_recon[gt], data_recon[value_key])
        except ValueError:
            print("Warning: only one class, PR-AUC calculation error!")
            data_fig['pr_curve_gt'] = np.nan
            data_fig['pr_auc_gt'] = np.nan
    else:
        data_fig['roc_gt'] = np.nan
        data_fig['pr_curve_gt'] = np.nan
        data_fig['pr_auc_gt'] = np.nan
        auc = np.nan
    data_fig['auc_svm'] = auc

    return data_recon, pd.Series(data_fig)



def optimal_delay_estimator(estimator:CausalityEstimator, delays:np.array):
    original_delay = estimator.delay
    estimator.get_optimal_delay(delays, mode=1)
    tmp = []
    tmp_df = []
    for delay_ in delays:
        estimator.delay = delay_
        data = estimator.fetch_data()
        data['delay'] = delay_
        tmp.append(data['sum(MI)'].values)
        tmp_df.append(data)
    data = np.asarray(tmp)  # shape (n_delays, n_pairs)
    pairwise_optimal_delays = np.argmax(data, axis=0)
    for i in range(len(delays)):
        tmp_df[i] = tmp_df[i].iloc[np.nonzero(pairwise_optimal_delays==i)[0]]
    estimator.delay = original_delay
    return pd.concat(tmp_df)


from numba import njit

@njit
def apply_refractory(ref_L, spike_mask):
    """
    Apply refractory period to a spike mask.

    Args:
        ref_L (int): The length of the refractory period.
        spike_mask (ndarray): shape (num_times, num_neurons) 
            A boolean masking array representing the spike times.

    Returns:
        spike_mask (ndarray): The updated spike mask with the refractory period applied.

    """
    for unit_id in range(spike_mask.shape[1]):
        previous_spike = None
        for i in range(spike_mask.shape[0]):
            if spike_mask[i, unit_id]:
                if previous_spike is None or i - previous_spike >= ref_L:
                    previous_spike = i
                else:
                    spike_mask[i, unit_id] = False
    return spike_mask

def binarize(file_dir, N:int, threshold:float,
             ref:Union[float, None]=None, T:float=1e7,
             mode:str='spike', sfx:str=None,
             verbose:bool=True,
             preprocess_fn:callable=None,
             force_regen:bool=False, 
             dry_run:bool=False, **kwargs)->tuple:
    """Binarized continuous time series.

    Args:
        file_dir (str, PosixPath): directory of voltage data file
        N (int, optional): number of nodes. Defaults to 2.
        threshold (float, optional): threshold for pulse-output generation.
        ref (float, optional): time of refractory period. Defaults to None.
        T (float, optional): whole stimulation period. Defaults to 1e7.
        mode (str, optional): binarization mode.
            'spike' for pulse-output binarization, 'hard' for brutal binarization.
            ref is only available for 'spike' mode. Defaults to 'spike'.
        sfx (str, optional): suffix for spike_train filename. Defaults to None.
        preprocess_fn (callable, optional): function to preprocess the data before binarization.
        force_regen (bool, optional): force regenerate pulse-output data 
                even if corresponding data files already exit. Defaults to False.

    Returns:
        out_file (str, PosixPath): path to the output spike train file
    """

    file_dir = Path(file_dir)
    if not file_dir.exists():
        raise FileNotFoundError(f"Voltage file '{file_dir.name}' not found!")
    if mode == 'hard':
        fname = file_dir.stem.split('_')[0]
        if sfx is not None:
            fname += '_' + sfx
        fname += f'_th={threshold:.2f}'
        out_file = file_dir.parent / (fname + '_hard_spike_train.dat')
    elif mode == 'spike':
        fname = file_dir.stem.split('_')[0]
        if sfx is not None:
            fname += '_' + sfx
        fname += f'_th={threshold:.2f}'
        if ref is not None:
            fname += f'ref={ref:.2f}'
        out_file = file_dir.parent / (fname + '_spike_train.dat')

    if dry_run:
        return out_file

    # read dt value
    if file_dir.suffix == '.dat':
        buff = np.fromfile(file_dir, dtype=float, count=2*(N+1)).reshape(2,N+1)
        dt = buff[1,0] - buff[0,0]
    elif file_dir.suffix == '.npy':
        buff = np.load(file_dir, mmap_mode='r')
        dt = buff[1,0] - buff[0,0]
    if ref is not None:
        ref_L = int(np.ceil(ref/dt))
        if ref % dt == 0:
            ref_L += 1
    # set number of data points
    Tn = int(np.ceil(T/dt))

    if force_regen or not out_file.exists():
        # partition data into small chunks
        buff_size = 1e8  # number of measurements in buffer, requires arround 0.745 GiB RAM
        buff_lines = int(buff_size/N)
        if Tn < buff_lines:
            tranges = [[0, Tn],]
        else:
            period_time = buff_lines*dt
            if Tn%buff_lines == 0:
                n_iters = int(Tn // buff_lines)
            else:
                n_iters = int(Tn // buff_lines) + 1
            tranges = np.vstack((np.arange(n_iters)*period_time, np.ones(n_iters)*buff_lines)).T
            tranges[-1,1] = Tn - (n_iters-1)*buff_lines
        if verbose:
            print("Binarization time ranges (start, period):")
            print(tranges)

        offset_counter = 0
        for start, period in tranges:
            if file_dir.suffix == '.dat':
                buff = np.fromfile(file_dir, dtype=float, count=int(period*(N+1)), offset=offset_counter).reshape(-1,N+1)
                offset_counter += int(period*(N+1)*8)
            elif file_dir.suffix == '.npy':
                buff = np.load(file_dir, mmap_mode='c')[offset_counter:offset_counter+int(period)]
                offset_counter += int(period)
            time = buff[:,0]
            x = buff[:,1:]

            if preprocess_fn is not None:
                x = preprocess_fn(x)

            if mode == 'spike':
                spike_mask = (np.diff(x>threshold, axis=0) == 1)    # shape (num_times-1, num_neurons)
                if ref is not None:
                    spike_mask = apply_refractory(ref_L, spike_mask)
            elif mode == 'hard':
                spike_mask = x[:-1] > threshold                          # shape (num_times, num_neurons)
                
            spike_time, spike_idx = np.meshgrid(time[:-1], np.arange(N), indexing='ij')
            spike_data = np.vstack((spike_time[spike_mask], spike_idx[spike_mask])).T

            if verbose:
                print(f"Binarized time series saved to '{out_file.name}'")
            if start == 0:
                save2bin(out_file, spike_data, 'wb', verbose=verbose)
            else:
                save2bin(out_file, spike_data, 'ab', verbose=verbose)
    return out_file


import matplotlib.pyplot as plt
import seaborn as sns
def ACF(data, nlags:int=100, method:str='fft', plot:bool=False):
    """Calculate the autocorrelation function of the given data.

    Args:
        data (np.ndarray): The input data.
        nlags (int, optional): The number of lags for ACF calculation. Defaults to 100.
        plot (bool, optional): Whether to plot the ACF. Defaults to False.

    Returns:
        np.ndarray: The autocorrelation function of the input data.
    """
    data = data - np.mean(data)
    if method == 'fft':
        n = len(data)
        f = np.fft.fft(data, n=2*n)
        acf = np.fft.ifft(f * np.conjugate(f))[:n].real
    else:
        acf = np.correlate(data, data, mode='full')
        acf = acf[acf.size//2:]
    acf /= acf[0]
    if plot:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.plot(np.abs(acf[:nlags]))
        ax.set_xlabel('Lag', fontsize=20)
        ax.set_ylabel('ACF', fontsize=20)
        ax.set_title('Autocorrelation Function', fontsize=20)
        sns.despine()
    return acf[:nlags]

from scipy.linalg import hankel
def zero_norm(data:np.ndarray, nlags:int):
    """Check the zero-norm condition of pulse-output data

    Args:
        data (np.ndarray): The pulse-output data.
        nlags (int): The number of lags for time delayed embedding.

    Returns:
        ratio (float): percentage of embedding vectors that satisfy the zero-norm condition.
    """
    if nlags <= 1:
        return 1
    else:
        spike_sum = hankel(data[:-nlags+1], data[-nlags:]).sum(1)
        return np.mean(spike_sum <= 1)


if __name__ == '__main__':
    pass