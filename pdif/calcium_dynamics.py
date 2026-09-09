import numpy as np
from numba import njit

@njit
def ca_signal(spike_times, trange=1.0e6, tau=1.0e3, dt=50, ACa=50):
    """Generate a calcium signal trace from spike times.
    Args:
        spike_times (array-like): Array of spike times.
        trange (float or tuple, optional): Time range for the signal. If a single float is provided, it is interpreted as the end time with the start time being 0. Default is 1.0e6.
        tau (float, optional): Decay time constant for the calcium signal in milliseconds. Default is 1.0e3.
        dt (float, optional): Time step for the histogram bins in milliseconds. Default is 50.
        ACa (float, optional): Amplitude of the calcium signal per spike. Default is 50.
    Returns:
        tuple: A tuple containing:
            - ca_trace (numpy.ndarray): The calcium signal trace.
            - edges (numpy.ndarray): The edges of the histogram bins.
    """
    
    if isinstance(trange, int):
        trange = (0.0, trange)
    spk_counts, edges = np.histogram(
        spike_times, bins=np.arange(trange[0], trange[1]+dt, dt))
    # spk_counts[spk_counts>=1] = 1
    t = np.arange(int(5*tau/dt))*dt # unit in ms
    kernel = np.exp(-t/tau)
    ca_trace = np.convolve(spk_counts*ACa, kernel, mode='full')[:1-len(kernel)]
    return ca_trace, edges[1:]

def ca_data(spike_data, trange=1.0e6, tau=1.0e3, dt=50, ACa=50):
    @njit
    def wrapper():
        ca_traces = []
        for node_id in np.unique(spike_data[:,1]):
            spike_times = spike_data[spike_data[:,1]==node_id, 0]
            ca_trace, edges = ca_signal(spike_times, trange, tau, dt, ACa)
            ca_traces.append(ca_trace)
        return ca_traces, edges
    ca_traces, edges = wrapper()
    return np.vstack(ca_traces).T, edges

def ca_flurescence(ca_trace, Kd=300, gamma=0.03):
    return ca_trace/(ca_trace+ Kd) + np.random.randn(*ca_trace.shape)*gamma