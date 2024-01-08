import h5py
import json
import os
import sys

import numpy as np

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment

lorentzian = lambda x, I, x0, gamma:1 - I * (gamma / 2)**2 / ((x - x0)**2 + (gamma / 2)**2)
HFLorentzian = lambda x, I0, x0, gamma0, I1, gamma1: 1 - I0 * (gamma0 / 2)**2 / ((x - x0)**2 + (gamma0 / 2)**2) - I1 * (gamma1 / 2)**2 / ((x - (x0+3e6))**2 + (gamma1 / 2)**2)
twoToneLorentzian = lambda x, I0, x0, gamma0, I1, gamma1, I2, gamma2: lorentzian(x, I0, x0, gamma0) + lorentzian(x, I1, x0+3e6, gamma1) + lorentzian(x, I2, x0-3e6, gamma2) - 2

class Analysis():
    def __init__(self, exp: Experiment):
        self._spectra = exp.exp_data # raw spectra
        self._original = exp.data # qs3 fits
        self._keys = exp.data.keys()

        self.data = None
        self.newFit = None

        self.saveData = False
        self.savePlots = False
        pass

    def getFails(self):
        data = self._original['odmr:resonanceFrequency0']
        nans = []
        for i in range(len(data)):
            for j in range(len(data[i])):
                if np.isnan(data[i][j]):
                    nans.append((i,j))
        print('Missing pixels: ', len(nans))
        return nans
    
    def updateDataPath(self, path: str = None):
        pass

def normalize(data: np.ndarray):
    """Normalizaion of NV fluorescence in case of missing reference trace

    Args:
        data (np.ndarray): _description_

    Returns:
        _type_: _description_
    """
    norm_data = data / np.mean(data[:11])
    return norm_data

def ommit(data: np.ndarray, frequency: np.ndarray, points: tuple):
    """ommit explicit points in a data array and its corresponding frequency array.
    Use only for small amount of points"""
    ret_data = data.tolist()
    ret_freq = frequency.tolist()
    print(len(ret_data))
    for i in points:
        print(i)
        ret_data.pop(i)
        ret_freq.pop(i)
    return np.asarray(ret_data), np.asarray(ret_freq)

def randomOmmit(data: np.ndarray, frequency: np.ndarray, N: int):
    """randomly ommit N points in a data array and its corresponding frequency array"""
    ret_data = data.tolist()
    ret_freq = frequency.tolist()
    for i in range(N):
        kick = np.random.choice(np.arange(0, len(ret_data)))
        ret_data.pop(kick)
        ret_freq.pop(kick)
    return np.asarray(ret_data), np.asarray(ret_freq)

def rolling(data: np.ndarray, window: int=3):
    """Generates rolling average along an array (default along axis 0), 
    of a given window size

    Args:
        data (np.ndarray): 1-dim array of length n
        window (int, optional): rolling average size. Defaults to 3.

    Returns:
        np.ndarray: averaged data of length n, concatenated with the 
                    original data points at the boundaries
    """
    n = len(data)
    i = int(window//2)
    kernel = []
    for j in range(0, (n+1-window)):
        k = j + window
        kernel.append(np.sum(data[j:k])/window)
    rolled = np.concatenate((data[:i], np.asarray(kernel), data[-i:]))
    return rolled

def mean_neighbors(pt: tuple, a: np.ndarray):
    """Computes the average of the neighboring pixels, handling special cases
    like boundaries and up to two consecutive failed fits.  
    Use only in case of a little failed fits.

    Args:
        pt (tuple): xy coordinate in scan where fit failed
        a (np.ndarray): 2 dim. data set
        dim (tuple): length of

    Returns:
        float: value of missing pixel
    """
    av = []
    dim = a.shape
    neighbors = [pt[0]-1, pt[0]+1, pt[1]-1, pt[1]+1]
    for i, n in enumerate(neighbors):
        #check point is no boundary
        if n>0 and (n<dim[0] and n<dim[1]):
            if i<2 and not np.isnan(a[n, pt[1]]):
                av.append(a[n, pt[1]])
            elif not np.isnan(a[pt[0], n]):
                av.append(a[pt[0], n])
    return np.mean(av)