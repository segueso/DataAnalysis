# from Patrick (HIMBI)

import sys
import os

from scipy.optimize import curve_fit


from dataloading.loadqs3data import loadConfocalScan, loadTimeTagData
from utils.savedata import saveJson, loadJson
from plotting.plotting import defaultPlotStyle, saveFigure, PRL_SINGLE_COL_INCH
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

DATA_PATH = r'P:\spin\02-ProjectsSetups\NV projects\HIMBI\2023-06 Measuring TF amplitude\timetagging tf amp'
SAVE_FOLDER = '00 img'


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

    freq = 30.44900485e3

    driving_amplitudes = [0, 0.5, 1, 5, 10, 50, 100]   #mV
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