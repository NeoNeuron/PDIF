# %%
import numpy as np
import matplotlib.pyplot as plt
from .utils import save2bin
from pathlib import Path
# import brainpy as bp
# import brainpy.math as bm
# bm.set_platform('cpu')
# from scipy.ndimage.filters import uniform_filter1d
# def get_sync_threshold(freq, N=100, binsize=2, T=1e3, dt=0.02):
#     async_pop = bp.neurons.PoissonGroup(N, freqs=freq)
#     runner = bp.DSRunner(async_pop, dt=dt, monitors=['spike'], progress_bar=False)
#     runner.run(T)
#     spike_data = np.asarray(np.nonzero(runner.mon['spike'])).astype(float)
#     spike_data[0] = runner.mon.ts[spike_data[0].astype(int)]
#     counts, bins = np.histogram(spike_data[0], bins=np.arange(0, T+binsize, binsize))
#     return uniform_filter1d(counts, size=3).max()

def random_downsample(ifname, ofname, path, ra):
    spk_data = np.fromfile(path/ifname, dtype=float).reshape(-1,2)
    idx = np.random.rand(spk_data.shape[0]) < ra
    spk_data = spk_data[idx]
    save2bin(path/ofname, spk_data)

def downsample(fname:str, ofname:str, path:str, ra:float, force_regen=False):
    """downsample spike train data

    Args:
        fname (str): filename of raw spike train data
        ofname (str): filename of downsampled spike train data
        path (str): path of spike train data
        ra (float): downsample threshold
    """
    binsize = 10
    n_spk_buff = 100_000
    total_spk_counts = 0
    del_spk_counts = 0
    ifpath = Path(path) / fname
    ofpath = Path(path) / ofname
    if ofpath.exists() and not force_regen:
        total_spk_counts = int(ifpath.stat().st_size/8/2)
        del_spk_counts = int((ifpath.stat().st_size-ofpath.stat().st_size)/8/2)
        print(f">> {ofpath} already exists ...")
        print(f">> raw size :      {total_spk_counts:12.0f} spikes")
        print(f">> filtered size : {del_spk_counts:12.0f} spikes")
        print(f">> {100*del_spk_counts/total_spk_counts:.2f}% spikes have been deleted!")
        return 0
    # initialize output file
    with open(ofpath, 'wb') as f:
        pass
    threshold = None
    slices = None
    current_end_edge = 0.0

    offset = 0
    while True:
        # load data
        spk_buff = np.fromfile(ifpath, dtype=float, count=n_spk_buff*2, offset=offset).reshape(-1,2)
        if spk_buff.size == 0:
            break
        offset += n_spk_buff*8*2
        tmax = spk_buff[-1,0]
        edges = current_end_edge + \
            np.arange(int((tmax-current_end_edge)/binsize)+1)*binsize
        current_end_edge = edges[-1]
        # histogram exclude (current_end_edge, tmax]

        # calculate temporal histogram
        if slices is not None and isinstance(slices, np.ndarray):
            spk_buff = np.vstack([slices, spk_buff])
        counts, _ = np.histogram(spk_buff[:,0], bins=edges)
        if threshold is None:
            threshold = counts.mean()+ra*counts.std()

        # filter bins and save to file
        sync_bin_idx = counts>threshold
        slices = np.array(np.vsplit(spk_buff, np.cumsum(counts)), dtype=object)
        new_spks = np.vstack(slices[:-1][~sync_bin_idx])
        save2bin(ofpath, new_spks, fmode='ab')

        # post-process
        slices = slices[-1]
        del_spk_counts += counts[sync_bin_idx].sum()
        total_spk_counts += counts.sum()

    # process last slices
    if slices.shape[0] <= threshold:
        save2bin(ofpath, slices, fmode='ab')
    else:
        del_spk_counts += slices.shape[0]
    total_spk_counts += slices.shape[0]
    print(f">> {total_spk_counts:d} spikes in total ...")
    print(f">> {del_spk_counts:d} spikes to delete ...")
    print(f">> {100*del_spk_counts/total_spk_counts:.2f}% spikes have been deleted!")
def population_synchrony_index(fname:str, path:str, N:int, binsize:float=10.0, count:int=200_000):
    """Golomb-Rinzel population synchrony index (chi).

    chi ~ 0 for an asynchronous population, chi ~ 1 for a fully synchronous
    one. Defined as the ratio of the variance (across time bins) of the
    population-averaged spike count to the average (across neurons) of each
    neuron's own spike-count variance:

        chi = sqrt( Var_t[r_pop(t)] / mean_i[Var_t[r_i(t)]] )

    where r_i(t) is neuron i's spike count in a time bin of width `binsize`,
    and r_pop(t) = mean_i r_i(t). This is a bin-count based measure -- to be
    comparable with the `ra` threshold used by `downsample()` (which flags
    time bins whose spike count exceeds `mean + ra*std`), `binsize` should
    match `downsample()`'s bin width (hardcoded to 10 ms there).

    This is a diagnostic (a single-window summary statistic); it is not
    wired into any downsampling decision.

    References:
        Golomb, D., & Rinzel, J. (1993). Dynamics of globally coupled
            inhibitory neurons with heterogeneity. Physical Review E, 48(6), 4810.
        Brunel, N. (2000). Dynamics of sparsely connected networks of
            excitatory and inhibitory spiking neurons. Journal of
            Computational Neuroscience, 8(3), 183-208.

    Args:
        fname (str): filename of spike train data.
        path (str): directory containing `fname`.
        N (int): number of neurons.
        binsize (float, optional): bin width in ms. Must match the bin
            width used by `downsample()` for the two to be comparable.
            Defaults to 10.0.
        count (int, optional): number of float64 values to read via
            `np.fromfile`'s `count` (i.e. `count//2` spike events), following
            the windowed-read convention already used elsewhere in this repo
            (e.g. `np.fromfile(..., count=20000)` in the fig_nc scripts).
            chi is a stationary statistic, so a window is sufficient --
            unlike `downsample()`, this does not need to scan the whole file.
            Defaults to 200_000 (100k spike events).

    Returns:
        float: chi, or nan if every neuron has zero spike-count variance in
        the window (e.g. the window is too short, or contains no spikes).
    """
    spk = np.fromfile(Path(path)/fname, dtype=float, count=count).reshape(-1, 2)
    t0, t1 = spk[:, 0].min(), spk[:, 0].max()
    edges = np.arange(t0, t1 + binsize, binsize)
    counts, _, _ = np.histogram2d(spk[:, 0], spk[:, 1], bins=(edges, np.arange(N + 1)))
    var_pop = counts.mean(axis=1).var()
    mean_var_each = counts.var(axis=0).mean()
    if mean_var_each == 0:
        return float('nan')
    return np.sqrt(var_pop / mean_var_each)

#%%
# def downsample_v2(fname:str, ofname:str, path:str, N:int, force_regen=False):
#     """downsample spike train data

#     Args:
#         fname (str): filename of raw spike train data
#         ofname (str): filename of downsampled spike train data
#         path (str): path of spike train data
#         ra (float): downsample threshold
#     """
#     binsize = 10
#     n_spk_buff = 100_000
#     total_spk_counts = 0
#     del_spk_counts = 0
#     ifpath = Path(path+fname)
#     ofpath = Path(path+ofname)
#     if ofpath.exists() and not force_regen:
#         total_spk_counts = int(ifpath.stat().st_size/8/2)
#         del_spk_counts = int((ifpath.stat().st_size-ofpath.stat().st_size)/8/2)
#         print(f">> {ofpath} already exists ...")
#         print(f">> raw size :      {total_spk_counts:12.0f} spikes")
#         print(f">> filtered size : {del_spk_counts:12.0f} spikes")
#         print(f">> {100*del_spk_counts/total_spk_counts:.2f}% spikes have been deleted!")
#         return 0
#     with open(ofpath, 'wb') as f:
#         pass

#     threshold = None
#     slices = None
#     current_end_edge = 0.0

#     offset = 0
#     while True:
#         # load data
#         spk_buff = np.fromfile(ifpath, dtype=float, count=n_spk_buff*2, offset=offset).reshape(-1,2)
#         if spk_buff.size == 0:
#             break
#         offset += n_spk_buff*8*2
#         if threshold is None:
#             firing_rate = spk_buff.shape[0]/spk_buff[-1,0]/N*1e3
#             threshold = np.mean([get_sync_threshold(firing_rate, N, binsize) for _ in range(10)])
#             print(f">> threshold = {threshold:.2f} ...")
#         tmax = spk_buff[-1,0]
#         edges = current_end_edge + \
#             np.arange(int((tmax-current_end_edge)/binsize)+1)*binsize
#         current_end_edge = edges[-1]
#         # histogram exclude (current_end_edge, tmax]

#         # calculate temporal histogram
#         if slices is not None and isinstance(slices, np.ndarray):
#             spk_buff = np.vstack([slices, spk_buff])
#         counts, _ = np.histogram(spk_buff[:,0], bins=edges)
#         counts = uniform_filter1d(counts, size=3)

#         # filter bins and save to file
#         sync_bin_idx = counts>threshold
#         slices = np.array(np.vsplit(spk_buff, np.cumsum(counts)), dtype=object)
#         new_spks = np.vstack(slices[:-1][~sync_bin_idx])
#         save2bin(ofpath, new_spks, fmode='ab')

#         # post-process
#         slices = slices[-1]
#         del_spk_counts += counts[sync_bin_idx].sum()
#         total_spk_counts += counts.sum()

#     # process last slices
#     if slices.shape[0] <= threshold:
#         save2bin(ofpath, slices, fmode='ab')
#     else:
#         del_spk_counts += slices.shape[0]
#     total_spk_counts += slices.shape[0]
#     print(f">> {total_spk_counts:d} spikes in total ...")
#     print(f">> {del_spk_counts:d} spikes to delete ...")
#     print(f">> {100*del_spk_counts/total_spk_counts:.2f}% spikes have been deleted!")
#%%
from .utils import load_spike_data
# * visualize the difference after filtering
def visualize_downsample(path, fname, ofname, xlim=(0,100)):
    spk_raw      = load_spike_data(Path(path)/fname, xlim)
    spk_filtered = load_spike_data(Path(path)/ofname, xlim)
    spk_data = {'raw':spk_raw, 'filtered':spk_filtered}

    plt.figure(figsize=(10,4))
    plt.plot(spk_raw[:,0], spk_raw[:,1],'|',color='navy',ms=10, label='raw')
    plt.plot(spk_filtered[:,0], spk_filtered[:,1], 'o', 
         markeredgecolor='orange', markerfacecolor='none',
        label='after downsampling')
    if xlim is not None:
        plt.xlim(*xlim)
    plt.xlabel('Time (ms)')
    plt.ylabel('Neuronal Indices')
    plt.legend()
    return spk_data
# %%
if __name__ == '__main__':
# %%
    PATH = 'HH/data/EE/N=100/'
    fname  = 'P0.35HHp=0.25s=0.020f=0.100u=0.100_spike_train.dat'
    ofname = 'HHp=0.25s=0.020f=0.100u=0.100P=0.35_spike_train.dat'
    ra = 0.5
    downsample(fname, ofname, PATH, ra)

    visualize_downsample(PATH, fname, ofname)
