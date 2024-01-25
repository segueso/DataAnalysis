import os
import sys

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment
from analysis import Analysis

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
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, **kw)
    plt.xlabel('x (px)')
    plt.ylabel('y (px)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def plot(name, data, extent, **kwargs):
    kw = {'cmap': 'inferno', 
          'interpolation': None,
          'origin': 'lower',
          'extent': extent}
    kw.update(kwargs)
    plt.figure()
    plt.title(f'{name}')
    plt.imshow(data.T*1e-9, **kw)
    plt.xlabel('x ($\mu$m)')
    plt.ylabel('y ($\mu$m)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def plot_scanset(name, data, extent):
    fig = plt.figure()


def saveFigure(path: str, name: str, dir_name: str='plots', timestamp: bool=False, extension: str=None):
    """Standardize routine to save plotted data.
    Data structure:
    \n-path
    \n|- dir_name
    \n|\t|- extension
    \n|\t|\t|- (tmstp_)name.extension
    \n|
    \n...

    Args:
        path (str): path to highest instance in data structure
        name (str): follows format data_measurement_sample-temperature_version
        dir_name (str, optional): _description_. Defaults to 'plots'.
        timestamp (bool, optional): adds a timestamp to data up to seconds. Defaults to False.
        extension (str, optional): saves the data to a given format. Defaults to None, using svg, pdf, png and jpg
    """
    savedir = os.path.join(path, dir_name)
    if extension is None:
        extension = ['svg', 'pdf', 'png', 'jpg'] # default formats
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
        fmtdir = os.path.join(savedir, extension)
        if not os.path.exists(fmtdir):
            os.makedirs(fmtdir)
        if timestamp:
            t = datetime.now()
            tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
            plotName = os.path.join(fmtdir, tmstp + '_' + name)
        else:
            plotName = os.path.join(fmtdir, name)
        plt.savefig(plotName + '.' + extension)