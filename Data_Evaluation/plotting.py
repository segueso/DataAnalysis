import os
import sys

from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
# import matplotlib.patches as patches

sys.path.append('..') # look for modules in parent directory
from load_exp import Image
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

def plot_fraw(name, data, lines, **kwargs):
    kw = {'cmap': 'inferno', 
          'interpolation': None,
          'origin': 'upper',
          'extent': lines}
    kw.update(kwargs)
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, **kw)
    plt.xlabel('x (px)')
    plt.ylabel('y (px)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def quick_plot(name, data, extent, **kwargs):
    extent_um = tuple(1e6 * z for z in extent) #scaling
    kw = {'cmap': 'viridis', 
          'interpolation': None,
          'origin': 'upper',
          'extent': extent_um}
    kw.update(kwargs)
    plt.figure()
    plt.title(f'{name}')
    plt.imshow(data.T, **kw)
    plt.xlabel('x ($\mu$m)')
    plt.ylabel('y ($\mu$m)')
    plt.colorbar()
    plt.show()

#####################################
#  methods for Image class members  #
#####################################  

def data_to_image(a: Analysis, data: str):
    # img = Image(resolution=a., size=)
    # return img
    pass

def plot_scanset(name, data, extent):
    fig = plt.figure()
    pass

def find_nearest(x0: np.ndarray, x: float):
    idx = np.argmin(np.abs(x0 - x))
    return int(idx)

def arb_linecut(a: Analysis, data, pt1: tuple, pt2: tuple):
    """Obtain linecut along arbitrary linear function defined between two points

    Args:
        a (Analysis): data
        data (numpy.ndarray): 
        pt1 (tuple): (x, y) 1st point defining linecut, in meter
        pt2 (tuple): (x, y) 2nd point defining linecut, in meter

    Returns:
        numpy.ndarray: arbitrary linecut data, has dimension of x axis
        numpy.poly1d: fit function of arbitrary linecut
        tuple(numpy.ndarray, numpy.ndarray): x & y indices for data linecut
    """
    x = a.get_x()
    y = a.get_y()
    params = np.polyfit(np.array([pt1[0], pt2[0]]), np.array([pt1[1], pt2[1]]), 1)
    line = np.poly1d(params)

    x_lim = np.sort(np.array([find_nearest(pt1[0], x), find_nearest(pt2[0], x)]))
    y_lim = np.sort(np.array([find_nearest(pt1[1], y), find_nearest(pt2[1], y)]))
    print('    x0: ', x_lim[0], 'xN: ', x_lim[-1])
    print('    y0: ', y_lim[0], 'yN: ', y_lim[-1])
    length = int(np.hypot(x_lim[-1] - x_lim[0], y_lim[-1] - y_lim[0])) + 1
    x_idx = np.linspace(x_lim[0], x_lim[-1], length)
    y_idx = np.linspace(y_lim[0], y_lim[-1], length)

    cut = data[x_idx.astype(int), y_idx.astype(int)]

    return cut, line, (x_lim, y_lim)#(x_idx, y_idx)

#############
#  saving   #
#############

def saveFigure(path: str, name: str, dir_name: str='plots', timestamp: bool=False, extension: str=None):
    """Standardize routine to save plotted data.

    Args:
        path (str): path to highest instance in data structure
        name (str): follows format `data_measurement_sample-temperature_version`
        dir_name (str, optional): Name of the main plot directory. Defaults to `plots`.
        timestamp (bool, optional): adds a timestamp to data up to seconds. Defaults to False.
        extension (str, optional): saves the data to a given format. Defaults to None, using `svg`, `pdf`, `png` and `jpg`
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
    elif extension == 'auto':
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        if timestamp:
            t = datetime.now()
            tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
            plotName = os.path.join(savedir, tmstp + '_' + name)
        else:
            plotName = os.path.join(savedir, name)
        plt.savefig(plotName + '.png')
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

################
#  Colormaps   #
################

def vartma():
    # RGB values normalized to [0, 1]
    end_color = (179/255, 0/255, 134/255)
    upper = (207/255, 54/255, 140/255)  
    middle = (0, 0, 0)
    lower = (13/255, 144/255, 224/255)
    start_color = (0/255, 136/255, 204/255)

    return LinearSegmentedColormap.from_list('vartmaBlab', [(0, start_color),(0.15, lower), (0.5, middle), (0.85, upper), (1, end_color)], N=255)

plt.colormaps.register(cmap=vartma(), name='vartmaBlab') # register colormap