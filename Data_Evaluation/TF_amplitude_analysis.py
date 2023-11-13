# from Patrick (HIMBI)

import sys
import os

from scipy.optimize import curve_fit


from dataloading.loadqs3data import loadConfocalScan, loadTimeTagData
from utils.savedata import saveJson, loadJson
from plotting.plotting import defaultPlotStyle, saveFigure, PRL_SINGLE_COL_INCH
from dataclasses import dataclass
from lxml import etree

import matplotlib.pyplot as plt
import numpy as np

# DATA_PATH = r'P:\spin\02-ProjectsSetups\NV projects\HIMBI\2023-06 Measuring TF amplitude\timetagging tf amp' # @ETH
DATA_PATH = os.path.join('/', 'media', 'spin', 'Sebastian', 'PhD', 'setup', 'data', '2023-11-13_timeTagger_TFamplitude') # @sebastian-home
SAVE_FOLDER = '00 img'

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
        self._left = origin[0] - size[0]/2
        self._right = origin[0] + size[0]/2
        self._bottom = origin[1] - size[1]/2
        self._top = origin[1] + size[1]/2
        self.data = np.empty(resolution, np.float64)
        self.unit = ''

    def resolution(self):
        """The resolution of the image"""
        return self.data.shape

    def center(self):
        """The center of the image"""
        return self._origin

    def size(self):
        """The size of the image (in world coordinates)"""
        return self._size

    # def origin(self):
    #     """The world coordinates of the (0, 0) pixel"""

    #     # Since in Qt, the y axis points *down*, the origin is the top left corner.
    #     return Point(self._rect.topLeft())

    # def setOrigin(self, point):
    #     """Move the origin (lower left corner) without changing the size"""

    #     # Since in Qt, the y axis points *down*, the origin is the top left corner of the underlying QRectF.
    #     self._rect.moveTopLeft(Point(point))

    # def dx(self):
    #     """The spacing of pixels along x"""
    #     return self._rect.width() / self.resolution()[0]

    # def dy(self):
    #     """The spacing of pixels along y"""
    #     return self._rect.height() / self.resolution()[1]

    def x(self):
        """x-coordinates of rows"""
        return np.linspace(self._left, self._right, self.resolution()[0], endpoint=False)

    def y(self):
        """y-coordinates of lines"""
        return np.linspace(self._top, self._bottom, self.resolution()[1], endpoint=False)

    # def dkx(self):
    #     return 2*np.pi/(self.dx() * self.resolution()[0])

    # def dky(self):
    #     return 2 * np.pi / (self.dy() * self.resolution()[1])

    # def kx(self):
    #     return np.arange(-self.resolution()[0] / 2, self.resolution()[0] / 2) * self.dkx()

    # def ky(self):
        # return np.arange(-self.resolution()[1] / 2, self.resolution()[1] / 2) * self.dkx()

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


class PeriodicTimeTags:
    def __init__(self, timetags, frequency, n_periods=1, drive_amplitude=0.0):
        self.times, self.counts, self.rates = bin_into_n_periods(timetags, frequency, n_periods)
        self.frequency = frequency
        self.drive_amplitude = drive_amplitude

        self._counts_to_rates_conv = np.mean(self.rates / self.counts)

        self.fit_sine()

    def fit_sine(self):
        sine_function = lambda x, *p: p[0] + p[1] * np.sin(2 * np.pi * self.frequency * x + p[2])

        guess = [np.mean(self.counts),
                 -(np.max(self.counts) - np.min(self.counts)) / 2,
                 0
                 ]

        fitpar, _ = curve_fit(sine_function, self.times, self.counts, guess)

        self.fitted_parameters = {
            'p0': fitpar[0],
            'p0_r': fitpar[0] * self._counts_to_rates_conv,
            'amplitude': fitpar[1],
            'amplitude_r': fitpar[1] * self._counts_to_rates_conv,
            'phase': fitpar[2],
            'phase_r': fitpar[2]
        }

        self.fitfunction = {
            'counts': lambda x: sine_function(x, *fitpar),
            'rates': lambda x: sine_function(x, *fitpar) * self._counts_to_rates_conv
        }


def linecut(image, loc, axis=0):
    if axis == 0:
        cut = image.data[:, loc]
        x_axis = image.x()
        loc_value = image.y()[loc]
    else:
        cut = image.data[loc, :]
        x_axis = image.y()
        loc_value = image.x()[loc]

    return x_axis, cut, loc_value


def plotRawTrace(timetags, bin=100e-3):

    time_bins = np.arange(timetags[0], timetags[-1], bin)
    bins = np.digitize(timetags, time_bins)
    counts = np.bincount(bins)[1:]
    rates = counts / bin

    fig = plt.figure(figsize=(PRL_SINGLE_COL_INCH, 0.8 * PRL_SINGLE_COL_INCH))
    ax = fig.add_subplot(111)

    ax.plot(time_bins[10:-10], rates[10:-10])

    ax.set_ylabel('counts (cps)')
    ax.set_xlabel('time (s)')
    plt.tight_layout()
    plt.show()


def evaluate_gradient(files):
    laser_x = 22.5e-6
    laser_y = 13.7e-6

    ## Find the gradient (needs manual input)
    for file in files:
        try:
            img = loadConfocalScan(os.path.join(DATA_PATH, file))
            break
        except:
            continue

    fig = plt.figure(figsize=(PRL_SINGLE_COL_INCH, 1.6*PRL_SINGLE_COL_INCH))

    ax = fig.add_subplot(211)

    img.imshow(ax=ax, cmap='viridis')
    ax.plot(laser_x, laser_y, 'ko')

    gradien_fit_inds = slice(42, 54)
    x, cut, yloc = linecut(img, 48)
    ax.axhline(yloc, color='k')
    ax.axvline(laser_x, color='k')
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('y position (m)')

    ax = fig.add_subplot(212)
    ax.plot(x, cut)
    # ax.plot(x[gradien_fit_inds], cut[gradien_fit_inds])
    ax.set_xlabel('x position (m)')
    ax.set_ylabel('count rate (Hz)')

    fit_coeff = np.polyfit(x[gradien_fit_inds], cut[gradien_fit_inds], 1)
    print(fit_coeff)
    fit_func = np.poly1d(fit_coeff)
    ax.plot(x, fit_func(x))

    ax.set_ylim([np.min(cut)*0.9, np.max(cut)*1.1])

    ax.text(0.05, 0.85, f'fitted gradient: \n{round(fit_coeff[0])} cps/m', transform=ax.transAxes)

    ax.axvline(laser_x, color='k', zorder=-1)

    plt.tight_layout()

    saveFigure(os.path.join(DATA_PATH, SAVE_FOLDER), 'confocal_gradient', fileExtension='.pdf', addTimeStamp=False)
    plt.show()

    return fit_coeff[0]


if __name__ == '__main__':
    defaultPlotStyle()

    files = os.listdir(DATA_PATH)

    gradient = abs(evaluate_gradient(files))

    freq = 30.44900485e3 # Hz

    driving_amplitudes = [0, 10, 50, 80, 130, 150, 200, 250, 300, 350, 400, 450]   # mV
    vibration_amplitude = []
    for file in files:
        try:
            timetags = loadTimeTagData(os.path.join(DATA_PATH, file))
        except:
            print(file)
            continue

        plotRawTrace(timetags)
    #     tt = PeriodicTimeTags(timetags, freq, 3)
    #     vibration_amplitude.append(abs(tt.fitted_parameters['amplitude_r'])/gradient*1e9)
    #
    #     fig = plt.figure(figsize=(PRL_SINGLE_COL_INCH, 0.75*PRL_SINGLE_COL_INCH))
    #
    #     ax = fig.add_subplot(111)
    #     ax.plot(tt.times, tt.rates)
    #     ax.plot(tt.times, tt.fitfunction['rates'](tt.times))
    #     ax.set_xlabel('time (s)')
    #     ax.set_ylabel('PL (cps)')
    #     plt.tight_layout()
    #     saveFigure(os.path.join(DATA_PATH, SAVE_FOLDER), f'{file}_cts_vs_time', fileExtension='.pdf', addTimeStamp=False)
    #     plt.show()
    #
    # fig = plt.figure(figsize=(PRL_SINGLE_COL_INCH, 0.75 * PRL_SINGLE_COL_INCH))
    #
    # ax = fig.add_subplot(111)
    # ax.plot(driving_amplitudes, vibration_amplitude, 'o')
    # ax.set_xlabel('driving amplitude (mV)')
    # ax.set_ylabel('TF movement (nm)')
    #
    # fit_coeff = np.polyfit(driving_amplitudes, vibration_amplitude, 1)
    # fit_func = np.poly1d(fit_coeff)
    # x = np.linspace(0, max(driving_amplitudes), 100)
    # ax.plot(x, fit_func(x))
    # ax.text(0.05, 0.85, f'fitted gradient: \n{round(fit_coeff[0])} nm/mV', transform=ax.transAxes)
    #
    # plt.tight_layout()
    # saveFigure(os.path.join(DATA_PATH, SAVE_FOLDER), f'drive_vs_TF_motion', fileExtension='.pdf', addTimeStamp=False)
    # plt.show()




    # print(timetags)

    # for file in files:
    #     try:
    #         data = loadMagnetometryData(os.path.join(DATA_PATH, file))
    #     except FileNotFoundError:
    #         print(f'FileError: {file}')
    #         continue
    #
    #     for key in KEYS:
    #         if key not in data.fields():
    #             print(data.fields())
    #
    #         try:
    #          image = data.scalarDataImage(key)
    #         except (KeyError, ValueError):
    #             print(f'KeyError: {key}')
    #             continue
    #
    #         fig = plt.figure(figsize=(3.5, 3.5))
    #         ax = fig.add_subplot(111)
    #         image.imshow(ax, cmap='afmhot')
    #         plt.tight_layout()
    #
    #         key1, key2 = key.split(':')
    #         saveFigure(os.path.join(DATA_PATH, SAVE_FOLDER),  f'{file[:-4]}_{key2}', 'png', addTimeStamp=False)