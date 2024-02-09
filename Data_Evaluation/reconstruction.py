import os
import sys
import uncertainties

import numpy as np
from scipy.optimize import curve_fit
from copy import deepcopy

sys.path.append('..')
from analysis import Analysis

GAMMA_E = 28.024951e9 # Hz/T

def bnv(a: Analysis, gamma: float=GAMMA_E, peak: int=0, ret: bool=False):
    """Computes the magnetic field strenght on the NV axis. Computation can be done even if the gyromagnetic ratio scales due to misalignment of the bias field.

    Args:
        a (Analysis): measurement data, accessed via the Analysis class.
        gamma (float, optional): effective gyromagnetic ratio, in case of a misaligned bias field. Defaults to GAMMA_E, for perfect ZF splitting
        peak (int, optional): peak to be used to compute the field on the NV axis. Defaults to 0.
        ret (bool, optional): if set to true returns the computed numpy.ndarray. Defaults to False.

    Returns:
        numpy.ndarray: computed magnetic field strength on the NV axis. Has the size of the loaded experiment data
    """
    a.bnv = (a.data[f'odmr:resonanceFrequency{peak}']) - np.mean(a.data[f'odmr:resonanceFrequency{peak}'])/gamma
    if ret: 
        return a.bnv

def b_xyz():
    pass