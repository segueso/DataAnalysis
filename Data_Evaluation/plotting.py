import os
import sys

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment
from analysis import Analysis

# Calibration of stages:
RT = 295 # K
RT_Z_SCALING = 0.75*0.02/0.032 # um/V
RT_XY_SCALING = 7.5*3/2.08 # um/V
V_RT = 3 # V, max Voltage at RT w/o gain (4V)

LT = 11.922 # K
LT_Z_SCALING = 0.08*0.02/0.009 # um/V
LT_XY_SCALING = 1.2*3/1.25 # um/V
V_LT = 7.5 # V, max Voltage at LT w/o gain (10V)

def xy_voltage_interpolation(temp: float):
    return V_LT + (temp - LT) / (RT - LT) * (V_RT - V_LT)

def xy_range_interpolation(temp: float):
    """Based on QS3 method & Patrick's implementation:
    Based on official attocube documentation (07.2021). Interpolates based on the voltage and scan range limits.
    
    Args:
        T (float): operation temperature.

    Returns:

    """
    rRT = V_RT * RT_XY_SCALING
    rLT = V_LT * LT_XY_SCALING
    vT = xy_voltage_interpolation(temp)

    return vT * (rLT / V_LT + (temp - LT) / (RT - LT) * (rRT / V_RT - rLT / V_LT))

def extent_interpolation(extent: tuple, temp: float):
    xy_scaling = (xy_range_interpolation(temp) - 0) / (xy_voltage_interpolation(temp) - 0)
    scaled = tuple([z * xy_scaling for z in extent])
    return scaled

def plot_spectrum(name, a: Analysis, px: tuple):
    f, c = a.get_trace(px)
    plt.figure(figsize=(6, 3))
    plt.title(f'{name}\nODMR Spectrum, pixel: {px}')
    plt.plot(f*1e-9, c, '.-', color='tab:blue', alpha=.5, label='raw data')
    plt.xlabel('$f$ (GHz)')
    plt.ylabel('PL (a.u.)')
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_raw(name, data, lines, **kwargs):
    kw = {'cmap': 'inferno', 
          'interpolation': None,
          'origin': 'lower',
          'extent': lines}
    kw.update(kwargs)
    print(kw)
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, **kw)
    plt.xlabel('x (px)')
    plt.ylabel('y (px)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def plot_scan(name, data, extent, **kwargs):
    kw = {'cmap': 'inferno', 
          'interpolation': None,
          'origin': 'lower',
          'extent': extent}
    kw.update(kwargs)
    print(kw)
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, **kw)
    plt.xlabel('x ($\mu$m)')
    plt.ylabel('y ($\mu$m)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def plot_scanset(name, data, extent):
    fig = plt.figure()


def saveFigure(path: str, name: str, dir_name: str='plots', timestamp: bool=False, extension: str=None):
    savedir = os.path.join(path, dir_name)
    if extension is None:
        extension = ['svg', 'pdf', 'png', 'jpg']
        for fmt in extension:
            fmtdir = os.path.join(savedir, fmt)
            if not os.path.exists(fmtdir):
                os.makedirs(fmtdir)
            if timestamp:
                t = datetime.now()
                tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
                plotName = os.path.join(fmtdir, tmstp + '_' + name)
            else:
                plotName = os.path.join(fmtdir, name)
            plt.savefig(plotName + '.' + fmt)
    else:
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        if timestamp:
            t = datetime.now()
            tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
            plotName = os.path.join(savedir, tmstp + '_' + name)
        else:
            plotName = os.path.join(savedir, name)
        plt.savefig(plotName+extension)
    pass