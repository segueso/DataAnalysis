# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.15.2
#   kernelspec:
#     display_name: dataEval
#     language: python
#     name: python3
# ---

# +
import os
import h5py

import matplotlib.pyplot as plt
import numpy as np

from lxml import etree
from datetime import datetime
from scipy.optimize import curve_fit


# -

# # Definition of classes and methods for data analysis
# ### Data Classes for data import

class Image:
    """Class for representing an image and basic image processing"""
    def __init__(self, resolution=(1,1), size=(1,1), origin=(0,0)):
        # if isinstance(size, QSizeF):
        #     size = size.width(), size.height()
        # if isinstance(origin, Point):
        #     origin = origin.x(), origin.y()
        # self._rect = QRectF(*origin, *size)
        self._size = size
        self._origin = origin
        self._left = origin[0]
        self._right = origin[0] + size[0]
        self._bottom = origin[1] + size[1]
        self._top = origin[1]
        self._center = (origin[0] + size[0]/2, origin[1] + size[1]/2)
        self.data = np.empty(resolution, np.float64)
        self.unit = ''

    def resolution(self):
        """The resolution of the image"""
        return self.data.shape

    def origin(self):
        """The center of the image"""
        return self._origin
    
    def center(self):
        """Center of the image"""
        return self._center
    
    def size(self):
        """The size of the image (in world coordinates)"""
        return self._size
    
    def x(self):
        """x-coordinates of rows"""
        return np.linspace(self._left, self._right, self.resolution()[0], endpoint=False)

    def y(self):
        """y-coordinates of lines"""
        return np.linspace(self._top, self._bottom, self.resolution()[1], endpoint=False)
    
    def imshow(self, ax=None, cmap='RdBu', centerColormap=False, quantile=1.0, **kwargs):
        if ax is None:
            ax = plt.gca()
        extent = self._left, self._right, self._top, self._bottom
        if quantile is not None:
            vmax = np.nanquantile(self.data, quantile)
            vmin = np.nanquantile(self.data, 1-quantile)
            kwargs.update(vmax=vmax, vmin=vmin)
        if centerColormap:
            vmax = max(vmax, -vmin)
            kwargs.update(vmax=vmax, vmin=-vmax)
        im = ax.imshow(self.data.T, origin='lower', aspect='equal', extent=extent, cmap=plt.get_cmap(cmap),
                       interpolation='none', **kwargs)
        return im


def loadConfocalScan(datapath):
    with open(datapath) as stream:
        imageTree = etree.parse(stream)
        imageChild = imageTree.getroot()[0]
        attrib = imageChild.attrib
        center = float(attrib['xCenter']), float(attrib['yCenter'])
        width = float(attrib['scanSize'])
        height = float(attrib['scanHeight'])
        integrationTime = float(attrib['timePerPoint'])
        try:  # ensure compatibility with old scans
            scannerOrigin = float(attrib['scannerOriginX']), float(attrib['scannerOriginY'])
        except KeyError:
            scannerOrigin = 0, 0
        from ast import literal_eval
        resolution = literal_eval(attrib['resolution'])

        image = Image(resolution=resolution,
                      size=(width, height),
                      origin=(scannerOrigin[0] + center[0] - width/2, scannerOrigin[1] + center[1] - height/2)
                      )
        image.data = np.fromstring(imageChild.text, dtype=np.float64, sep='\t').reshape(resolution)
        return image


def loadH5(file):
        """load time tags and normalize to start at 0s"""
        data = h5py.File(file, 'r')['data']
        timetags = data - data[0]
        return timetags


# ### Time Taggers Analysis

def bin_into_n_periods(time_data, frequency, n_periods=1, time_step=1e-6):
    """
    time_data: list of time tags of individual counts. Assumed to start at 0 and increase monotonously.
    frequency: fold back into period with given frequency.
    time_step: Binning of counts into individual time steps.
    """

    period = 1 / frequency * n_periods
    num_periods = np.floor(time_data[-1] / period)

    timetags_folded = np.sort(np.mod(time_data, period))

    time_bins = np.arange(timetags_folded[0], timetags_folded[-1], time_step)
    bins = np.digitize(timetags_folded, time_bins)
    counts = np.bincount(bins)[1:] / num_periods
    rates = counts / time_step

    return time_bins[:-1], counts[:-1], rates[:-1]  # throw away last, incomplete bin


# > Sine fitting:  
# $f(t; a, b, \phi) = a + b\cdot \sin \left( 2\pi f_{TF}\cdot t + \phi\right)$

class PeriodicTimeTags:
    def __init__(self, timetags, frequency, n_periods=1, drive_amplitude=0.0):
        self.times, self.counts, self.rates = bin_into_n_periods(timetags, frequency, n_periods)
        self.frequency = frequency
        self.drive_amplitude = drive_amplitude

        self._counts_to_rates_conv = np.mean(self.rates / self.counts) # 1/s

        self.fit_sine()

    def fit_sine(self):
        sine_function = lambda x, *p: p[0] + p[1] * np.sin(2 * np.pi * self.frequency * x + p[2])

        guess = [np.mean(self.counts),
                 -(np.max(self.counts) - np.min(self.counts)) / 2,
                 0
                 ]

        fitpar, parcov = curve_fit(sine_function, self.times, self.counts, guess)

        self.fitted_parameters = {
            'p0': fitpar[0],
            'p0_r': fitpar[0] * self._counts_to_rates_conv,
            'amplitude': fitpar[1],
            'amplitude_r': fitpar[1] * self._counts_to_rates_conv,
            'phase': fitpar[2],
            'phase_r': fitpar[2]
        }

        errors = np.sqrt(np.diag(parcov))

        self.fitted_errors = {
            'p0': errors[0],
            'p0_r': errors[0] * self._counts_to_rates_conv,
            'amplitude': errors[1],
            'amplitude_r': errors[1] * self._counts_to_rates_conv,
            'phase': errors[2],
            'phase_r': errors[2]
        }

        self.fitfunction = {
            'counts': lambda x: sine_function(x, *fitpar),
            'rates': lambda x: sine_function(x, *fitpar) * self._counts_to_rates_conv
        }


def find_nearest(x0: np.ndarray, x: float):
    idx = np.argmin(np.abs(x0 - x))
    return int(idx)


def saveFigure(path: str, name: str, timestamp: bool=False, extension: str=None):
    savedir = os.path.join(path, 'plots')
    if extension is None:
        extension = ['svg', 'pdf', 'png', 'jpg']
        for fmt in extension:
            fmtdir = os.path.join(savedir, fmt)
            if not os.path.exists(fmtdir):
                os.makedirs(fmtdir)
            if timestamp:
                t = datetime.now()
                tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
                plotName = os.path.join(fmtdir, tmstp+'_'+name)
            else:
                plotName = os.path.join(fmtdir, name)
            plt.savefig(plotName+'.'+fmt)
    else:
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        if timestamp:
            t = datetime.now()
            tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
            plotName = os.path.join(savedir, tmstp+'_'+name)
        else:
            plotName = os.path.join(savedir, name)
        plt.savefig(plotName+extension)
    pass


def arb_linecut(image: Image, pt1: tuple, pt2: tuple):
    """Obtain linecut alöong arbitrary linear function defined by two points

    Args:
        image (Image): confocal scan to obtain linecut from
        pt1 (tuple): (x, y) 1st point defining linecut
        pt2 (tuple): (x, y) 2nd point defining linecut

    Returns:
        np.ndarray: arbitrary linecut data, has dimension of x axis
        np.poly1d: fit function of arbitrary linecut
    """
    x = np.array([pt1[0], pt2[0]])
    y = np.array([pt1[1], pt2[1]])
    params = np.polyfit(x, y, 1)
    line = np.poly1d(params)

    n = image.data.shape[0]
    on_line = line(image.x())
    idx = np.zeros_like(on_line, dtype=int)
    cut = np.zeros(n)
    for i in range(n):
        idx[i] = find_nearest(image.y(), on_line[i])
        cut[i] = image.data[i, idx[i]]
    return cut, line


def linecut(image: Image, loc: int, axis=0):
    """obtain linecut from confocal scan along x or y axis

    Args:
        image (Image): confocal scan to obtain linecut from
        loc (int): index of linecut
        axis (int, optional): axis to cut through, 0 is x, 1 is y. Defaults to 0.

    Returns:
        np.ndarray: x axis of the linecut
        np.ndarray: linecut data, has dimension (n, 1) or (1, m) for n = image.x().size and m = image.y().size
        float: value of data at cut location
    """
    if axis == 0:
        cut = image.data[:, loc]
        x_axis = image.x()
        loc_value = image.y()[loc]
    else:
        cut = image.data[loc, :]
        x_axis = image.y()
        loc_value = image.x()[loc]

    return x_axis, cut, loc_value


def plotRawTrace(timetags, bin=150e-3):

    time_bins = np.arange(timetags[0], timetags[-1], bin)
    bins = np.digitize(timetags, time_bins)
    counts = np.bincount(bins)[1:]
    rates = counts / bin

    fig = plt.figure(figsize=(2.5, 1.5))
    ax = fig.add_subplot(111)

    ax.plot(time_bins[10:-10], rates[10:-10])

    ax.set_ylabel('counts (cps)')
    ax.set_xlabel('time (s)')
    plt.tight_layout()
    plt.show()


def evaluate_gradient(files, save: bool = False, path: str = None):
    laser_x = 9.31e-6
    laser_y = -22.8e-6
    nv_x = 10.05e-6
    nv_y = -23.25e-6

    img = loadConfocalScan(files)
    
    fig = plt.figure(figsize=(9, 3))

    ax = fig.add_subplot(121)

    img.imshow(ax=ax, cmap='viridis')
    ax.plot(laser_x, laser_y, 'x', color='yellow', zorder=4, markersize=5)
    ax.plot(nv_x, nv_y, '.', color='red', zorder=5)

    gradien_fit_inds = slice(45, 70)
    x, cut, yloc = linecut(img, 72)
    defl, line = arb_linecut(img, (laser_x, laser_y), (nv_x, nv_y))
    ax.axhline(yloc, color='yellow', linewidth=1, alpha=.6)
    ax.axvline(laser_x, color='yellow', linewidth=1, alpha=.6)
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('y position (m)')
    ax.plot(img.x(), line(img.x()), '--', color='tab:red', linewidth=1)

    ax = fig.add_subplot(122)
    ax.plot(x, cut, color='tab:blue', alpha=.5)
    ax.plot(x, defl, color='tab:red', alpha=.5)
    # ax.plot(x[gradien_fit_inds], cut[gradien_fit_inds])
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('count rate (cps)')

    fit_coeff = np.polyfit(x[gradien_fit_inds], cut[gradien_fit_inds], 1)
    fit_coeff_arbline = np.polyfit(x[gradien_fit_inds], defl[gradien_fit_inds], 1)
    print(fit_coeff)
    print(fit_coeff_arbline)
    fit_func = np.poly1d(fit_coeff)
    fit_func_arbline = np.poly1d(fit_coeff_arbline)
    ax.plot(x, fit_func(x), color='steelblue', zorder=2, label=f'fit slope: \n{round(fit_coeff[0]/1e6/1000)} kcps/um')
    ax.plot(x, fit_func_arbline(x), color='firebrick', label=f'fit slope: \n{round(fit_coeff_arbline[0]/1e6/1000)} kcps/um')
    ax.legend(loc='best', frameon=False)

    ax.set_ylim([np.min(defl)*0.9, np.max(defl)*1.1])

    ax.axvline(laser_x, color='k', alpha=.5, linestyle='dashed', zorder=-1)

    plt.tight_layout()
    # saveFigure(os.path.join(DATA_PATH, SAVE_FOLDER), 'confocal_gradient', fileExtension='.pdf', addTimeStamp=False)
    if save and path is None:
        saveFigure(os.path.dirname(files), name='gradientAnalysis', timestamp=True)
    elif save:
        saveFigure(path, name='gradientAnalysis', timestamp=True)
    plt.show()

    return fit_coeff[0], fit_coeff_arbline[0]


# # Main
#
# ## Confocal Scan
#
# Load scan and determine the slope where the laser is located

# +
# DATA_PATH = r'P:\spin\Sebastian\PhD\setup\data\2023-11-13_timeTagger_TFamplitude' # SPIN23
DATA_PATH = r'P:\spin\Sebastian\PhD\setup\data\2023-11-14_timeTagger_TFamplitude' # SPIN23
# DATA_PATH = os.path.join('/', 'media', 'spin', 'Sebastian', 'PhD', 'setup', 'data', '2023-11-13_timeTagger_TFamplitude') # sebastian-home

# CONFOCAL = r'P:\spin\Sebastian\PhD\setup\data\ConfocalScans\2023-11-13-15-11-38_Confocal_Scan.xml' # Laser: x = 9.54e-6, y = -24.4e-6
CONFOCAL = r'P:\spin\Sebastian\PhD\setup\data\ConfocalScans\2023-11-14-13-55-50_Confocal_Scan.xml' # Laser: x = 9.31e-6, y = -22.8e-6
# -

gradient, gradient_arbline = evaluate_gradient(CONFOCAL, save=True, path=DATA_PATH)

# Fold each trace and fit a sine for all driving voltages

# +
files = os.listdir(DATA_PATH)
freq = 32.16560000e3 # Hz

driving_amplitudes = [0, 10, 50, 80, 130, 150, 200, 250, 300, 350, 400, 450]   # mV
vibration_amplitude = []
vib_amplitude = []
error_amplitude = []

# plotting variables
n = int(2) # nr of rows
m = int(len(files)//n) # columns counter
# fig = plt.figure(figsize=(2*m, 2*n))

for i, file in enumerate(files):
    try:
        timetags = loadH5(os.path.join(DATA_PATH, file))
        print('File: ', file, '\nVoltage on TF: ', driving_amplitudes[i], ' mV')
    except:
        print('Error loading: ', file)
        continue
    plotRawTrace(timetags)
    tt = PeriodicTimeTags(timetags, freq, 2)
    vibration_amplitude.append(abs(tt.fitted_parameters['amplitude_r'])/gradient*1e9) #1e3 to convert um -> nm
    vib_amplitude.append(abs(tt.fitted_parameters['amplitude_r'])/gradient_arbline*1e9)
    error_amplitude.append(tt.fitted_errors['amplitude_r']/gradient*1e9)
    fig = plt.figure(figsize=(6,3))
    ax = fig.add_subplot(111)
    ax.plot(tt.times, tt.rates)
    ax.plot(tt.times, tt.fitfunction['rates'](tt.times))
    ax.set_xlabel('time (s)')
    ax.set_ylabel('PL (cps)')
    plt.tight_layout()
# -

# ## Results
#
# Fit the deflection amplitudes obtained from the individual fits using a linear function and plot the results

# +
fig = plt.figure(figsize=(4, 4))
ax = fig.add_subplot(111)
plt.title('TF deflection per driving strength')
# ax.plot(driving_amplitudes, vibration_amplitude, 'o')
ax.errorbar(driving_amplitudes, vibration_amplitude, error_amplitude, fmt='.', capsize=3, label='extracted amplitudes')
ax.errorbar(driving_amplitudes, vib_amplitude, error_amplitude, fmt='.', color='tab:red', ecolor='tab:red', capsize=3, label='scaled along arb. linecut')
ax.set_xlabel('driving amplitude (mV)')
ax.set_ylabel('TF deflection (nm)')

fit_coeff = np.polyfit(driving_amplitudes, vibration_amplitude, 1)
fit_func = np.poly1d(fit_coeff)
fit_coeff_arbline = np.polyfit(driving_amplitudes, vib_amplitude, 1)
fit_func_arbline = np.poly1d(fit_coeff_arbline)
x = np.linspace(0, 25 + max(driving_amplitudes), 200)
ax.plot(x, fit_func(x), color='lightsteelblue')
ax.plot(x, fit_func_arbline(x), color='lightcoral')
ax.text(0.15, 0.55, f'fitted slope: \n{round(fit_coeff[0],3)} nm/mV', transform=ax.transAxes, color='tab:blue')
ax.text(0.45, 0.15, f'fitted slope: \n{round(fit_coeff_arbline[0],3)} nm/mV', transform=ax.transAxes, color='tab:red')
plt.legend(frameon=False)

plt.tight_layout()
saveFigure(DATA_PATH, 'TFdeflection-vs-drive', True)
plt.show()
# -


