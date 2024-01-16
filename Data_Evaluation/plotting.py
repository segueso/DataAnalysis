import os
import sys

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment
from analysis import Analysis

# Calibration of stages:
# RT => 300 K
RT_Z_SCALING = 0.75*0.02/0.032
RT_XY_SCALING = 7.5*3/2.08
# LT => 6 K
LT_Z_SCALING = 0.08*0.02/0.009
LT_XY_SCALING = 1.2*3/1.25

def plot_spectrum(name, a: Analysis, px: tuple):
    f, c = a.get_trace(px)
    plt.figure(figsize=(6, 3))
    plt.title(f'ODMR Spectrum, pixel: {px}')
    plt.plot(f*1e-9, c, '.-', color='tab:blue', alpha=.5, label='raw data')
    plt.xlabel('$f$ (GHz)')
    plt.ylabel('PL (a.u.)')
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_scan(name, data, extent, **kwargs):
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, origin='lower', cmap='inferno', extent=extent, interpolation=None)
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