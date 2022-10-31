# -*- coding: utf-8 -*-
"""
Created on Mon Sep 28 11:01:08 2020

@author: sternst
"""

import h5py
import json
import numpy as np
import matplotlib.pyplot as plt

# in C:\\scratch\\VarT NV scripts\\Data Evaluation 
from fitting import *
from auxRoutines import *

# def ensure_dir(file_path):
#     """If a file is to be saved to file_path, this function
#     ensures that the folder specified in this path exists or
#     is created if it does not. The valide file_path is returned.
#     """
#     directory = os.path.dirname(file_path)
#     if not os.path.exists(directory):
#         os.makedirs(directory)
#     return file_path

# def weighted_avg_and_std(values, errors):
#     """
#     Return the weighted average and standard error of the
#     weighted mean (with variance weights) based on errors
#     of the values. Assuming Gaussian distributions.
#     values, errors -- Numpy ndarrays with the same shape.
#     NaN values are ignored.
#     See https://en.wikipedia.org/wiki/Weighted_arithmetic_mean
#     """
#     valid = np.logical_not(np.isnan(values) | np.isnan(errors))
#     average = np.average(values[valid], weights=1/errors[valid]**2)
#     stderr = np.sqrt(1/np.sum(1/errors[valid]**2))
#     return (average, stderr)

# def getIndx(value, array):
#     """return index in array which is closest to the given value"""
#     array = np.asarray(array)
#     idx = (np.abs(array - value)).argmin()
#     return idx

# ########################################################
# # Curve fitting routine that supports fixed parameters #
# ########################################################
# def curvefit(func, xdata, ydata, estims, fitflags, sigma=None, bounds=None):
#     """
#     Curve fitting routine that supports fixed parameters.
#     Based on scipy.optimize.curve_fit, for more Details see there.
    
#     Parameters
#     ----------
#     func : model function used for fit. Takes x as first argument, then all N ordered parameters.
#     xdata : xdata to fit to. 1D numpy array.
#     ydata : ydata to fit to. 1D numpy array.
#     estims : estimates/fixed parameter values. 1D numpy array of length N.
#     fitflags : set which parameters are fitted/fix. list of length N with bool-type elements.
#     sigma : errors on ydata. 1D numpy array. Optional.
#     bounds : bounds within which fit routine optimizes. tuple of two 1D numpy arrays of length N. Optional.

#     Returns
#     -------
#     fullParams : full set of parameters that func takes, composed of fitted and fixed. tuple of length N.
#     fullParams_err : sigmas corresponding to fullParams, fixed ones have value 0. tuple of length N.
#     """
#     if not True in fitflags:
#         return estims, np.zeros(len(fitflags))
#     fitParamsEstim = []
#     for i in range(len(fitflags)):
#         if fitflags[i]:
#             fitParamsEstim.append(estims[i])
#     fitParamBounds = [np.array([]), np.array([])]
#     if type(bounds) == type(None):
#         fitParamBounds = [-np.inf, np.inf]
#     else:
#         for i in range(len(fitflags)):
#             if fitflags[i]:
#                 fitParamBounds[0] = np.append(fitParamBounds[0], bounds[0][i])
#                 fitParamBounds[1] = np.append(fitParamBounds[1], bounds[1][i])
#     if type(sigma) == type(None):
#         absolute_sigma = False
#     else:
#         absolute_sigma = True
#     def makeFullParams(fitparams, flags=fitflags, est=estims):
#         params = []
#         fitidx = 0
#         for i in range(len(flags)):
#             if flags[i]:
#                 params.append(fitparams[fitidx])
#                 fitidx += 1
#             else:
#                 params.append(est[i])
#         return tuple(params)
#     func = np.vectorize(func)  # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
#     fitfunc = lambda x, *fitParams: func(x, *makeFullParams(fitParams))
#         # todo: is it wise to use lambda here? Does it alos work with usual defenitions?
#     # todo: maybe use x_scale =... keyword to scale by estimates. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares
#     fitoptimal, covariance = curve_fit(fitfunc,
#                                        xdata,
#                                        ydata,
#                                        sigma=sigma,
#                                        p0=fitParamsEstim,
#                                        absolute_sigma=absolute_sigma, # https://stackoverflow.com/questions/31704940/using-the-absolute-sigma-parameter-in-scipy-optimize-curve-fit
#                                        bounds=fitParamBounds
#                                        )
#     fiterr = np.sqrt(np.diag(covariance))
#     fullParams = makeFullParams(fitoptimal, flags=fitflags, est=estims)
#     fullParams_err = makeFullParams(fiterr, flags=fitflags, est=np.zeros(len(fitflags)))
#     return fullParams, fullParams_err



################################################
# Specify where the data is and where to save #
###############################################
folderpath = r'P:\02-ProjectsSetups\NV projects\VarT NV setup\Measurement Data Backup\2020-09-25_C_and_Cts_vs_T\pulse experiments'
savepath = folderpath+'\\analysis'

#######################
# Where is which data #
#######################

# Still not here: regular rabis, ramsey, longer pi pulse pODMR, other laser power pODMR at 34K, 

loadDictpODMRfm = {
        '36.7K':'2020-09-25_17-09-11_odmr.seq',
        '44.5K':'2020-09-26_11-55-17_odmr.seq',
        '50.7K':'2020-09-26_23-40-51_odmr.seq',
        '55.1K':'2020-09-27_16-46-35_odmr.seq',
        '60.5K':'2020-09-27_20-35-49_odmr.seq',
        '68.8K':'2020-09-28_08-48-01_odmr.seq',
        '75.9K':'2020-09-28_15-43-10_odmr.seq',
        '80.3K':'2020-09-28_20-16-19_odmr.seq',
        '85.7K':'2020-09-29_00-33-02_odmr.seq',
        '98.8K':'2020-09-29_10-05-31_odmr.seq',
        '102.2K':'2020-09-29_13-46-56_odmr.seq',
        '106.9K':'2020-09-29_19-35-54_odmr.seq',
        '109.9K':'2020-09-29_22-05-37_odmr.seq',
        '133.6K':'2020-09-30_12-53-58_odmr.seq',
        '294.3K':'2020-10-01_10-50-23_odmr.seq',
        '101.1K':'2020-10-01_21-54-01_odmr.seq',
        '96.7K':'2020-10-02_08-30-18_odmr.seq',
        '86.7K':'2020-10-02_12-56-28_odmr.seq',
        '71.8K':'2020-10-02_15-50-37_odmr.seq',
        '61.1K':'2020-10-02_23-50-35_odmr.seq',
        '50.6K':'2020-10-03_12-25-51_odmr.seq',
        '46.2K':'2020-10-03_19-49-11_odmr.seq',
        '42.0K':'2020-10-04_01-44-20_odmr.seq',
        '38.6K':'2020-10-04_08-52-01_odmr.seq',
        '35.6K':'2020-10-04_20-50-49_odmr.seq',
        '35.2K':'2020-10-05_09-15-58_odmr.seq',
        '53.4K':'2020-10-08_19-50-10_odmr.seq',
        '57.6K':'2020-10-09_01-12-15_odmr.seq',
        '66.0K':'2020-10-09_11-03-48_odmr.seq',
        '81.3K':'2020-10-10_02-26-27_odmr.seq',
        '89.5K':'2020-10-10_14-48-03_odmr.seq',
        '94.2K':'2020-10-11_02-03-29_odmr.seq',
        '103.2K':'2020-10-11_12-07-00_odmr.seq',
        '111.9K':'2020-10-12_00-03-15_odmr.seq',
        '120.2K':'2020-10-12_10-24-31_odmr.seq',
        '128.6K':'2020-10-13_13-04-29_odmr.seq',
        '138.5K':'2020-10-13_23-41-01_odmr.seq',
        '147.2K':'2020-10-14_12-16-20_odmr.seq',
        '295.1K':'2020-10-17_00-20-10_odmr.seq',
        }
loadDictpODMRfp = {
        '36.7K':'2020-09-25_17-31-54_odmr.seq',
        '44.5K':'2020-09-26_11-16-00_odmr.seq',
        '50.7K':'2020-09-27_00-32-57_odmr.seq',
        '55.1K':'2020-09-27_15-24-19_odmr.seq',
        '60.5K':'2020-09-27_21-32-58_odmr.seq',
        '68.8K':'2020-09-28_08-00-59_odmr.seq',
        '75.9K':'2020-09-28_16-44-58_odmr.seq',
        '80.3K':'2020-09-28_20-00-32_odmr.seq',
        '85.7K':'2020-09-29_01-09-20_odmr.seq',
        '98.8K':'2020-09-29_09-39-38_odmr.seq',
        '102.2K':'2020-09-29_14-52-04_odmr.seq',
        '106.9K':'2020-09-29_18-58-47_odmr.seq',
        '109.9K':'2020-09-29_22-30-57_odmr.seq',
        '133.6K':'2020-09-30_12-26-16_odmr.seq',
        '294.3K':'2020-10-01_11-55-47_odmr.seq',
        '101.1K':'2020-10-01_22-41-05_odmr.seq',  # uW power not sufficient for full pi pulse, thus this data point is wrong.
        '96.7K':'2020-10-02_09-16-02_odmr.seq',
        '86.7K':'2020-10-02_11-41-25_odmr.seq',
        '71.8K':'2020-10-02_16-36-29_odmr.seq',
        '61.1K':'2020-10-03_00-22-31_odmr.seq',
        '50.6K':'2020-10-03_10-51-12_odmr.seq',
        '46.2K':'2020-10-03_22-46-35_odmr.seq',
        '42.0K':'2020-10-04_01-10-04_odmr.seq',
        '38.6K':'2020-10-04_09-04-23_odmr.seq',
        '35.6K':'2020-10-04_20-38-00_odmr.seq',
        '35.2K':'2020-10-05_10-06-18_odmr.seq',
        '53.4K':'2020-10-08_20-29-43_odmr.seq',
        '57.6K':'2020-10-09_00-42-40_odmr.seq',
        '66.0K':'2020-10-09_11-37-51_odmr.seq',
        '81.3K':'2020-10-10_01-56-47_odmr.seq',
        '89.5K':'2020-10-10_15-34-59_odmr.seq',
        '94.2K':'2020-10-11_01-42-51_odmr.seq',
        '103.2K':'2020-10-11_12-37-50_odmr.seq',
        '111.9K':'2020-10-11_23-42-38_odmr.seq',  # uW power not sufficient for full pi pulse, thus this data point is wrong.
        '120.2K':'2020-10-12_11-07-00_odmr.seq',  # uW power not sufficient for full pi pulse, thus this data point is wrong.
        '128.6K':'2020-10-13_12-07-58_odmr.seq',  # uW power not sufficient for full pi pulse, thus this data point is wrong.
        '138.5K':'2020-10-13_23-53-01_odmr.seq',  # uW power not sufficient for full pi pulse, thus this data point is wrong.
        '147.2K':'2020-10-14_11-52-20_odmr.seq',
        '295.1K':'2020-10-17_01-58-00_odmr.seq',
        }
loadDictPowerSweepRabifm = {
        '36.7K':'2020-09-25_16-57-54_rabi_ampSweep.seq',
        '44.5K':'2020-09-26_11-35-52_rabi_ampSweep.seq',
        '50.7K':'2020-09-26_23-01-57_rabi_ampSweep.seq',
        '55.1K':'2020-09-27_15-38-15_rabi_ampSweep.seq',
        '60.5K':'2020-09-27_20-10-31_rabi_ampSweep.seq',
        '68.8K':'2020-09-28_08-33-18_rabi_ampSweep.seq',
        '75.9K':'2020-09-28_15-37-45_rabi_ampSweep.seq',
        '80.3K':'2020-09-28_20-33-56_rabi_ampSweep.seq',
        '85.7K':'2020-09-29_00-05-01_rabi_ampSweep.seq',
        '98.8K':'2020-09-29_09-56-13_rabi_ampSweep.seq',
        '102.2K':'2020-09-29_13-30-32_rabi_ampSweep.seq',
        '106.9K':'2020-09-29_19-21-38_rabi_ampSweep.seq',
        '109.9K':'2020-09-29_21-42-19_rabi_ampSweep.seq',
        '133.6K':'2020-09-30_12-42-08_rabi_ampSweep.seq',
        '294.3K':'2020-10-01_10-40-57_rabi_ampSweep.seq',
        '101.1K':'2020-10-01_21-40-52_rabi_ampSweep.seq',
        '96.7K':'2020-10-02_08-10-25_rabi_ampSweep.seq',
        '86.7K':'2020-10-02_11-58-52_rabi_ampSweep.seq',
        '71.8K':'2020-10-02_15-34-55_rabi_ampSweep.seq',
        '61.1K':'2020-10-02_23-18-22_rabi_ampSweep.seq',
        '50.6K':'2020-10-03_11-44-32_rabi_ampSweep.seq',
        '46.2K':'2020-10-03_15-18-32_rabi_ampSweep.seq',
        '42.0K':'2020-10-04_01-24-31_rabi_ampSweep.seq',
        '38.6K':'2020-10-04_08-30-33_rabi_ampSweep.seq',
        '35.6K':'2020-10-04_21-00-12_rabi_ampSweep.seq',
        '35.2K':'2020-10-05_09-58-28_rabi_ampSweep.seq',
        '53.4K':'2020-10-08_19-23-11_rabi_ampSweep.seq',
        '57.6K':'2020-10-09_00-54-23_rabi_ampSweep.seq',
        '66.0K':'2020-10-09_10-36-29_rabi_ampSweep.seq',
        '81.3K':'2020-10-10_02-11-10_rabi_ampSweep.seq',
        '89.5K':'2020-10-10_14-32-59_rabi_ampSweep.seq',
        '94.2K':'2020-10-11_01-57-43_rabi_ampSweep.seq',
        '103.2K':'2020-10-11_11-55-35_rabi_ampSweep.seq',
        '111.9K':'2020-10-11_23-55-02_rabi_ampSweep.seq',
        '120.2K':'2020-10-12_10-04-00_rabi_ampSweep.seq',
        '128.6K':'2020-10-13_12-30-20_rabi_ampSweep.seq',
        '138.5K':'2020-10-13_23-34-53_rabi_ampSweep.seq',
        '147.2K':'2020-10-14_12-09-00_rabi_ampSweep.seq',
        '295.1K':'2020-10-16_23-53-37_rabi_ampSweep.seq',
        }
loadDictPowerSweepRabifp = {
        '36.7K':'2020-09-25_17-24-33_rabi_ampSweep.seq',
        '44.5K':'2020-09-26_10-32-36_rabi_ampSweep.seq',
        '50.7K':'2020-09-27_00-02-17_rabi_ampSweep.seq',
        '55.1K':'2020-09-27_13-45-49_rabi_ampSweep.seq',
        '60.5K':'2020-09-27_20-55-03_rabi_ampSweep.seq',
        '68.8K':'2020-09-28_07-48-38_rabi_ampSweep.seq',
        '75.9K':'2020-09-28_16-12-29_rabi_ampSweep.seq',
        '80.3K':'2020-09-28_19-28-14_rabi_ampSweep.seq',
        '85.7K':'2020-09-29_00-44-45_rabi_ampSweep.seq',
        '98.8K':'2020-09-29_09-15-20_rabi_ampSweep.seq',
        '102.2K':'2020-09-29_14-39-34_rabi_ampSweep.seq',
        '106.9K':'2020-09-29_18-44-16_rabi_ampSweep.seq',
        '109.9K':'2020-09-29_22-22-43_rabi_ampSweep.seq',
        '133.6K':'2020-09-30_11-35-28_rabi_ampSweep.seq',
        '294.3K':'2020-10-01_11-17-04_rabi_ampSweep.seq',
        '101.1K':'2020-10-01_22-17-23_rabi_ampSweep.seq',
        '96.7K':'2020-10-02_08-55-40_rabi_ampSweep.seq',
        '86.7K':'2020-10-02_11-28-01_rabi_ampSweep.seq',
        '71.8K':'2020-10-02_16-06-33_rabi_ampSweep.seq',
        '61.1K':'2020-10-03_00-10-27_rabi_ampSweep.seq',
        '50.6K':'2020-10-03_10-11-43_rabi_ampSweep.seq',
        '46.2K':'2020-10-03_20-22-04_rabi_ampSweep.seq',
        '42.0K':'2020-10-04_00-34-04_rabi_ampSweep.seq',
        '38.6K':'2020-10-04_09-15-03_rabi_ampSweep.seq',
        '35.6K':'2020-10-04_20-14-48_rabi_ampSweep.seq',
        '35.2K':'2020-10-05_10-15-13_rabi_ampSweep.seq',
        '53.4K':'2020-10-08_20-03-34_rabi_ampSweep.seq',
        '57.6K':'2020-10-09_00-24-15_rabi_ampSweep.seq',
        '66.0K':'2020-10-09_11-21-06_rabi_ampSweep.seq',
        '81.3K':'2020-10-10_01-27-41_rabi_ampSweep.seq',
        '89.5K':'2020-10-10_15-11-03_rabi_ampSweep.seq',
        '94.2K':'2020-10-11_01-36-06_rabi_ampSweep.seq',
        '103.2K':'2020-10-11_12-23-44_rabi_ampSweep.seq',
        '111.9K':'2020-10-11_23-36-47_rabi_ampSweep.seq',
        '120.2K':'2020-10-12_10-38-43_rabi_ampSweep.seq',
        '128.6K':'2020-10-13_12-06-18_rabi_ampSweep.seq',
        '138.5K':'2020-10-14_00-04-20_rabi_ampSweep.seq',
        '147.2K':'2020-10-14_12-02-49_rabi_ampSweep.seq',
        '295.1K':'2020-10-17_01-24-39_rabi_ampSweep.seq',
        }
loadDictpODMRfmAlternative = {
        '71.8K':(
                '2020-10-02_16-36-29_odmr.seq',  # right after f+, 1h after regular f-
                '2020-10-02_17-09-18_odmr.seq',  # 20min since last odmr, 1.5h after regular f-
                 ),
        '50.6K':('2020-10-03_12-39-00_odmr.seq'),  # 15min after regular f-
        '46.2K':(
                '2020-10-03_15-10-09_odmr.seq',  # only 65min after platform reached target temperature
                '2020-10-03_15-52-47_odmr.seq',  # 105min after platform reached target temperature
                '2020-10-03_16-12-11_odmr.seq',  # 125min after platform reached target temperature
                '2020-10-03_16-52-14_odmr.seq',  # 165min after platform reached target temperature
                '2020-10-03_17-29-38_odmr.seq',  # 205min after platform reached target temperature and 20min before regular f-
                ),
        '35.2K':(
                '2020-10-07_12-25-35_odmr.seq',  # 2d after no activity and regular f-
                '2020-10-07_12-34-14_odmr.seq',  # 2d after no activity and regular f-
                ),
        '53.4K':'2020-10-08_19-50-10_odmr.seq',
        '57.6K':'2020-10-09_01-12-15_odmr.seq',
        '66.0K':'2020-10-09_11-03-48_odmr.seq',
        '81.3K':'2020-10-10_02-26-27_odmr.seq',
        '89.5K':'2020-10-10_14-48-03_odmr.seq',
        '94.2K':'2020-10-11_02-03-29_odmr.seq',
        '103.2K':'2020-10-11_12-07-00_odmr.seq',
        '111.9K':'2020-10-12_00-03-15_odmr.seq',
        '120.2K':'2020-10-12_10-24-31_odmr.seq',
        '128.6K':'2020-10-13_13-04-29_odmr.seq',
        '138.5K':'2020-10-13_23-41-01_odmr.seq',
        '147.2K':'2020-10-14_12-16-20_odmr.seq',
        '295.1K':'2020-10-17_15-57-13_odmr.seq',  # 12h after last activity
        }
loadDictuWAmplfm = {
        '36.7K':0.165,
        '44.5K':0.17,
        '50.7K':0.19,
        '55.1K':0.188,
        '60.5K':0.19,
        '68.8K':0.2,
        '75.9K':0.2,
        '80.3K':0.2,
        '85.7K':0.2,
        '98.8K':0.205,
        '102.2K':0.21,
        '106.9K':0.21,
        '109.9K':0.21,
        '133.6K':0.2,
        '294.3K':0.14,
        '101.1K':0.19,
        '96.7K':0.205,
        '86.7K':0.225,
        '71.8K':0.22,
        '61.1K':0.23,
        '50.6K':0.23,
        '46.2K':0.23,
        '42.0K':0.245,
        '38.6K':0.245,
        '35.6K':0.245,
        '35.2K':0.245,
        '53.4K':0.27,
        '57.6K':0.275,
        '66.0K':0.27,
        '81.3K':0.29,
        '89.5K':0.3,
        '94.2K':0.3,
        '103.2K':0.31,
        '111.9K':0.3,
        '120.2K':0.3,
        '128.6K':0.29,
        '138.5K':0.29,
        '147.2K':0.28,
        '295.1K':0.13,
        }
loadDictuWAmplfp = {
        '36.7K':0.2,
        '44.5K':0.21,
        '50.7K':0.215,
        '55.1K':0.218,
        '60.5K':0.23,
        '68.8K':0.235,
        '75.9K':0.235,
        '80.3K':0.24,
        '85.7K':0.255,
        '98.8K':0.255,
        '102.2K':0.26,
        '106.9K':0.27,
        '109.9K':0.27,
        '133.6K':0.275,
        '294.3K':0.2,
        '101.1K':0.26,
        '96.7K':0.29,
        '86.7K':0.28,
        '71.8K':0.31,
        '61.1K':0.3,
        '50.6K':0.3,
        '46.2K':0.31,
        '42.0K':0.315,
        '38.6K':0.315,
        '35.6K':0.305,
        '35.2K':0.305,
        '53.4K':0.36,
        '57.6K':0.34,
        '66.0K':0.38,
        '81.3K':0.37,
        '89.5K':0.4,
        '94.2K':0.4,
        '103.2K':0.4,
        '111.9K':0.4,
        '120.2K':0.4,
        '128.6K':0.4,
        '138.5K':0.4,
        '147.2K':0.4,
        '295.1K':0.19,
        }
loadDictSSL = {
        '35.2K':'2020-10-05_19-12-40_SSL_sweep.seq',  # 20min after last odmrs+rabis+uW in xyz tracking
        '53.4K':'2020-10-08_18-14-06_SSL_sweep.seq',  # right after one odmr
        '57.6K':'2020-10-09_01-23-22_SSL_sweep.seq',  # right after several odmrs+rabis
        '66.0K':'2020-10-09_12-45-04_SSL_sweep.seq',  # 40min after last odmrs, uW on during xyz tracking before start
        '81.3K':'2020-10-10_00-48-53_SSL_sweep.seq',  # hours after last uW
        '89.5K':'2020-10-10_13-11-30_SSL_sweep.seq',  # hours after last uW
        '94.2K':'2020-10-11_00-46-53_SSL_sweep.seq',  # hours after last uW
        '103.2K':'2020-10-11_11-35-22_SSL_sweep.seq',  # hours after last uW
        '111.9K':'2020-10-11_23-14-07_SSL_sweep.seq',  # hours after last uW
        '120.2K':'2020-10-12_09-16-07_SSL_sweep.seq',  # hours after last uW
        '128.6K':'2020-10-13_10-42-27_SSL_sweep.seq',  # hours after last uW
        '138.5K':'2020-10-13_22-58-57_SSL_sweep.seq',  # hours after last uW
        '147.2K':'2020-10-14_11-10-02_SSL_sweep.seq',  # hours after last uW
        '295.1K':'2020-10-16_18-15-48_SSL_sweep.seq',  # days after last uW
        }
loadDictSSLAlternative = {
        '35.2K':(
                '2020-10-07_16-09-57_SSL_sweep.seq',  # 10min after last odmrs+rabis, right after uW in xyz tracking
                '2020-10-07_19-32-59_SSL_sweep.seq',  # right after hours long pulseSweepHistogram
                '2020-10-07_21-49-45_SSL_sweep.seq',  # several hours after last uW
                '2020-10-08_14-02-12_SSL_sweep.seq',  # right after hours long pulseSweepHistogram
                ),
        '103.2K':('2020-10-11_12-48-26_SSL_sweep.seq'),  # right after several odmrs+rabis
        '111.9K':('2020-10-12_00-20-42_SSL_sweep.seq'),  # right after several odmrs+rabis
        '120.2K':('2020-10-12_11-19-59_SSL_sweep.seq'),  # right after several odmrs+rabis
        '128.6K':('2020-10-13_13-15-57_SSL_sweep.seq'),  # right after several odmrs+rabis
        '295.1K':('2020-10-17_02-22-40_SSL_sweep.seq'),  # right after several odmrs+rabis
        }
loadDictSSLAlternativeInfo = {
        '35.2K':('157uW laser','on dirt','on other dirt','50uW laser'),
        '103.2K':('after pused exp.'),
        '111.9K':('after pused exp.'),
        '120.2K':('after pused exp. but avereged for hours'),
        '128.6K':('after pused exp.'),
        '295.1K':('after pused exp.'),
        }
loadDictHisto = {
        '36.7K':('2020-09-25_15-44-35_odmr_pulsed_sweep_histogram.seq'),  # t_pi=786ns
        '133.6K':(
                '2020-09-30_13-10-42_odmr_pulsed_sweep_histogram.seq',  # t_pi=1us
                '2020-09-30_16-32-00_odmr_pulsed_sweep_histogram.seq',  # t_pi=786ns
                ),
        '294.3K':('2020-10-01_12-06-33_odmr_pulsed_sweep_histogram.seq'),  # t_pi=1us
        '35.2K':(
                '2020-10-05_10-28-27_odmr_pulsed_sweep_histogram.seq',  # t_pi=1us
                '2020-10-07_17-05-21_odmr_pulsed_sweep_histogram.seq',  # 157uW laser power, t_pi=1us
                '2020-10-08_12-20-13_odmr_pulsed_sweep_histogram.seq',  # 50uW laser power, t_pi=1us
                ),
        '295.1K':('2020-10-17_17-20-21_odmr_pulsed_sweep_histogram.seq'),  # t_pi=1us
        }
associatedDict = {
        '36.7K':36.7,
        '44.5K':44.5,
        '50.7K':50.7,
        '55.1K':55.1,
        '60.5K':60.5,
        '68.8K':68.8,
        '75.9K':75.9,
        '80.3K':80.3,
        '85.7K':85.7,
        '98.8K':98.8,
        '102.2K':102.2,
        '106.9K':106.9,
        '109.9K':109.9,
        '133.6K':133.6,
        '294.3K':294.3,
        '101.1K':101.1,
        '96.7K':96.7,
        '86.7K':86.7,
        '71.8K':71.8,
        '61.1K':61.1,
        '50.6K':50.6,
        '46.2K':46.2,
        '42.0K':42.0,
        '38.6K':38.6,
        '35.6K':35.6,
        '35.2K':35.2,
        '53.4K':53.4,
        '57.6K':57.6,
        '66.0K':66.0,
        '81.3K':81.3,
        '89.5K':89.5,
        '94.2K':94.2,
        '103.2K':103.2,
        '111.9K':111.9,
        '120.2K':120.2,
        '128.6K':128.6,
        '138.5K':138.5,
        '147.2K':147.2,
        '295.1K':295.1,
        }
odmrIntegrationTime = 400 # 400 seconds for all pulsed odmr runs.
# see 20200925_CandCts_vs_T_SF12-16.pptx in Setup Screenshots folder:
t_int = 250e-9 # histogram integration time is set to 250ns, and starts 430ns after laser trigger.
histogramOffset = 430e-9  # we used 430ns offset in the QS3 settings for all measurements done here.
odmrSequenceLength = 336120e-9 # 0.00033612 seconds for all pulsed odmr runs. Find from last element in histotimes +10ns.
odmrSequenceRepetitions = int(np.ceil(odmrIntegrationTime/odmrSequenceLength)) # number of pulse sequences that fit into the integration time.

loadDictLaserPowerTroom = { # all taken at 294.7K on the f- peak (pODMR), almost ambient pressure.
        '236uW':'2021-01-15_11-45-59_odmr.seq',  # usual: laserOnTime=1.2us, refDelay = 0.6u, 400s integration
        '12.4uW':'2021-01-15_15-00-30_odmr.seq',  # long: laserOnTime=4us, refDelay = 3.4u, 673s integration
        '24.5uW':'2021-01-15_15-56-07_odmr.seq',  # long: laserOnTime=4us, refDelay = 3.4u, 673s integration
        '62.5uW':'2021-01-15_16-38-24_odmr.seq',  # long: laserOnTime=4us, refDelay = 3.4u, 673s integration
        '4.9uW':'2021-01-15_18-06-34_odmr.seq',  # long: laserOnTime=4us, refDelay = 3.4u, 673s integration
        '544uW':'2021-01-15_19-25-20_odmr.seq',  # usual: laserOnTime=1.2us, refDelay = 0.6u, 400s integration
        '869uW':'2021-01-15_19-46-53_odmr.seq',  # usual: laserOnTime=1.2us, refDelay = 0.6u, 400s integration
        '979uW':'2021-01-15_20-17-31_odmr.seq',  # usual: laserOnTime=1.2us, refDelay = 0.6u, 400s integration
        '420uW':'2021-01-15_20-46-02_odmr.seq',  # usual: laserOnTime=1.2us, refDelay = 0.6u, 400s integration
        }
associatedDictLaserPowerTroom = {
        '236uW':236e-6,
        '12.4uW':12.4e-6,
        '24.5uW':24.5e-6,
        '62.5uW':62.5e-6,
        '4.9uW':4.9e-6,
        '544uW':544e-6,
        '869uW':869e-6,
        '979uW':979e-6,
        '420uW':420e-6,
        }
laserPowerTroomRepetitions = 1.213e6 # This gives how often the sequence was repeated. Calculated from Integration Time (400s, 673s) over sequence length (330.120us, 554.120us). Deviation from actual value <0.2%.

###############
# Note: to properly evaluate this data, one has to fit sinc or gaussian profiles to the vectorData.
# In the Lorentzian fits, one could clearly see a mismatch between fit function shape and data curve shape.
# 1. make a fourier transform of a square pulse with 1us duration (be sure you understand the spectral witdh correctly). Does the observed width of the data match the sinc width?
# 2. if it matches, fit sincs (understand what the fit function looks like - real, not complex...?). If it is narrower, then fit gaussians and check whether they match better.
# Also consider to recalculate the contrast. In the data, this is done by taking the max pixel in the ref trace, going 2 sigma=sqrt(max) down, and averaging over all counts in this window:
# from our odmrevaluator in QS3:
#ref = self.spectrum.rawData['ref']
#sig = self.spectrum.rawData['sig']
#sigmax = np.max(sig)
#refavg = np.average(sig[(sigmax - 2*np.sqrt(sigmax)) < sig])
#for i in range(len(self.spectrum.frequencies)):
#    self.spectrum.contrast[i] = sig[i] / refavg
##############


##########################################
# Load scalar data (fit results, if any) #
##########################################
# example:
foldername = '2020-09-25_16-25-19_odmr.seq'
file = h5py.File(folderpath+'\\'+foldername+'\\'+'scalarData.h5', 'r')
scalarData = file['data']
print(scalarData.dtype)
resonanceFrequency0 = scalarData['odmr:resonanceFrequency0'][0,0]
resonanceFrequency_err0 = scalarData['odmr:resonanceFrequency_err0'][0,0]
contrast0 = scalarData['odmr:contrast0'][0,0]
contrast_err0 = scalarData['odmr:contrast_err0'][0,0]


###############################
# Load vector data (raw data) #
###############################
# example:
foldername = '2020-09-25_16-25-19_odmr.seq'
fileVectorData = h5py.File(folderpath+'\\'+foldername+'\\seq0\\eval\\'+'rabiAmplitudeSweep.h5', 'r')
vectorData = fileVectorData['data']
print(vectorData.dtype)
amplitude = vectorData['amplitude'][0,0]
rabicontrast = vectorData['contrast'][0,0]




##################################
# Fit params vs temp #############
##################################
# If applicalbe, all qunatities are evaluated for the HF- line, since the power sweep rabis where optimized for these.
temperatures = []
contrastfm = []
contrastfp = []
contrastfmHFp = []
contrastfpHFp = []
contrasterrfm = []
contrasterrfp = []
contrasterrfmHFp = []
contrasterrfpHFp = []
freqfm = []
freqfp = []
freqerrfm = []
freqerrfp = []
freqfmHFp = []
freqfpHFp = []
freqerrfmHFp = []
freqerrfpHFp = []
fwhmfm = []
fwhmfp = []
luminfm = []
luminfp = []
sigCtsRatefm = []
sigCtsRatefp = []
refCtsRatefm = []
refCtsRatefp = []
uWAmplfm = []
uWAmplfp = []
for key in associatedDict.keys():
    file = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\'+'scalarData.h5', 'r')
    scalarData = file['data']
    contrastfm.append(scalarData['odmr:contrast0'][0,0])
    contrasterrfm.append(scalarData['odmr:contrast_err0'][0,0])
    contrastfmHFp.append(scalarData['odmr:contrast1'][0,0])
    contrasterrfmHFp.append(scalarData['odmr:contrast_err1'][0,0])
    freqfm.append(scalarData['odmr:resonanceFrequency0'][0,0])
    freqerrfm.append(scalarData['odmr:resonanceFrequency_err0'][0,0])
    freqfmHFp.append(scalarData['odmr:resonanceFrequency1'][0,0])
    freqerrfmHFp.append(scalarData['odmr:resonanceFrequency_err1'][0,0])
    fwhmfm.append(scalarData['odmr:FWHM0'][0,0])
    luminfm.append(scalarData['luminescence:intensity'][0,0])

    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    sig = vectorData['sig'][0,0]
    ref = vectorData['ref'][0,0]
    sigmax = np.max(sig)
    sigOffResAvg = np.average(sig[(sigmax - 2*np.sqrt(sigmax)) < sig])
    sigCtsRate = sigOffResAvg/t_int/odmrSequenceRepetitions # signal counts/s off-rensoncance. This gives average luminescence ('PL') in first t_int seconds of laser excitation.
    refCtsRate = np.average(ref)/t_int/odmrSequenceRepetitions # reference counts/s. This gives luminescence ('PL') in laser excitation steady state.
    sigCtsRatefm.append(sigCtsRate)
    refCtsRatefm.append(refCtsRate)
    
    
    file = h5py.File(folderpath+'\\'+loadDictpODMRfp[key]+'\\'+'scalarData.h5', 'r')
    scalarData = file['data']
    contrastfp.append(scalarData['odmr:contrast0'][0,0])
    contrasterrfp.append(scalarData['odmr:contrast_err0'][0,0])
    contrastfpHFp.append(scalarData['odmr:contrast1'][0,0])
    contrasterrfpHFp.append(scalarData['odmr:contrast_err1'][0,0])
    freqfp.append(scalarData['odmr:resonanceFrequency0'][0,0])
    freqerrfp.append(scalarData['odmr:resonanceFrequency_err0'][0,0])
    freqfpHFp.append(scalarData['odmr:resonanceFrequency1'][0,0])
    freqerrfpHFp.append(scalarData['odmr:resonanceFrequency_err1'][0,0])
    fwhmfp.append(scalarData['odmr:FWHM0'][0,0])
    luminfp.append(scalarData['luminescence:intensity'][0,0])
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfp[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    sig = vectorData['sig'][0,0]
    ref = vectorData['ref'][0,0]
    sigmax = np.max(sig)
    sigOffResAvg = np.average(sig[(sigmax - 2*np.sqrt(sigmax)) < sig])
    sigCtsRate = sigOffResAvg/t_int/odmrSequenceRepetitions # signal counts/s off-rensoncance. This gives average luminescence ('PL') in first t_int seconds of laser excitation.
    refCtsRate = np.average(ref)/t_int/odmrSequenceRepetitions # reference counts/s. This gives luminescence ('PL') in laser excitation steady state.
    sigCtsRatefp.append(sigCtsRate)
    refCtsRatefp.append(refCtsRate)
    
    temperatures.append(associatedDict[key])
    uWAmplfm.append(loadDictuWAmplfm[key])
    uWAmplfp.append(loadDictuWAmplfp[key])


temperatures = np.array(temperatures)
contrastfm = np.array(contrastfm)
contrastfp = np.array(contrastfp)
contrasterrfm = np.array(contrasterrfm)
contrasterrfp = np.array(contrasterrfp)
contrastfmHFp = np.array(contrastfmHFp)
contrastfpHFp = np.array(contrastfpHFp)
contrasterrfmHFp = np.array(contrasterrfmHFp)
contrasterrfpHFp = np.array(contrasterrfpHFp)
freqfm = np.array(freqfm)
freqfp = np.array(freqfp)
freqerrfm = np.array(freqerrfm)
freqerrfp = np.array(freqerrfp)
freqfmHFp = np.array(freqfmHFp)
freqfpHFp = np.array(freqfpHFp)
freqerrfmHFp = np.array(freqerrfmHFp)
freqerrfpHFp = np.array(freqerrfpHFp)
fwhmfm = np.array(fwhmfm)
fwhmfp = np.array(fwhmfp)
luminfm = np.array(luminfm)
luminfp = np.array(luminfp)
sigCtsRatefm = np.array(sigCtsRatefm)
sigCtsRatefp = np.array(sigCtsRatefp)
refCtsRatefm = np.array(refCtsRatefm)
refCtsRatefp = np.array(refCtsRatefp)
uWAmplfm = np.array(uWAmplfm)
uWAmplfp = np.array(uWAmplfp)

frequCMS = (freqfm + freqfp)/2 - 2.770e9 - 1.525e6
frequCMSerr = 1/2*np.sqrt(freqerrfm**2 + freqerrfp**2)
contrastfmDiff = contrastfm - contrastfmHFp
contrastfmDifferr = np.sqrt(contrasterrfm**2 + contrasterrfmHFp**2)
contrastfmDiffRel = contrastfmDiff/contrastfm
contrastfmDiffRelerr = np.sqrt( (contrastfmDifferr/contrastfm)**2 + (contrastfmDiff*contrasterrfm/contrastfm**2)**2)

name = 'contrast_vs_temperature'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.errorbar(temperatures, contrastfm, yerr = contrasterrfm, linestyle='None', marker='.', label='f- HF-', color = 'blue', ecolor = 'blue', barsabove = True)
axes.errorbar(temperatures, contrastfmHFp, yerr = contrasterrfmHFp, linestyle='None', marker='.', label='f- HF+', color = 'indigo', ecolor = 'indigo', barsabove = True)
axes.errorbar(temperatures, contrastfp, yerr = contrasterrfp, linestyle='None', marker='.', label='f+ HF-', color = 'red', ecolor = 'red', barsabove = True)
axes.errorbar(temperatures, contrastfpHFp, yerr = contrasterrfpHFp, linestyle='None', marker='.', label='f+ HF+', color = 'orangered', ecolor = 'orangered', barsabove = True)
axes.legend(loc='lower right')
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('contrast')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'contrast_vs_temperature_fm'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.errorbar(temperatures, contrastfm, yerr = contrasterrfm, linestyle='None', marker='.', label='f- HF-', color = 'blue', ecolor = 'blue', barsabove = True)
axes.errorbar(temperatures, contrastfmHFp, yerr = contrasterrfmHFp, linestyle='None', marker='.', label='f- HF+', color = 'green', ecolor = 'green', barsabove = True)
for i in range(temperatures.size):
    axes.text(temperatures[i], contrastfm[i], str(i+1), color="black", fontsize=8)
axes.legend(loc='lower right')
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('contrast')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'contrast_vs_temperature_fmDiff'
fig = plt.figure(figsize=(10,8))
axes = fig.add_subplot(111)
axes.errorbar(temperatures, contrastfmDiff*100, yerr = contrastfmDifferr*100, linestyle='None', marker='.', label='abs: C(f- HF-) - C(f- HF+)', color = 'blue', ecolor = 'blue', barsabove = True)
axes.errorbar(temperatures, contrastfmDiffRel*100, yerr = contrastfmDiffRelerr*100, linestyle='None', marker='.', label='rel: (C(f- HF-) - C(f- HF+))/C(f- HF-)', color = 'green', ecolor = 'green', barsabove = True)
for i in range(temperatures.size):
    axes.text(temperatures[i], contrastfmDiff[i]*100, str(i+1), color="black", fontsize=8)
axes.legend(loc='lower right')
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('contrast difference HFs [%]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'contrast_vs_temperature_fmHFm'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
#axes.plot(temperatures, contrastfm, linestyle='-',marker='None',label='f- HF- order', color = 'lightblue')
axes.errorbar(temperatures, contrastfm, yerr = contrasterrfm, linestyle='None', marker='.', label='f- HF-', color = 'blue', ecolor = 'blue', barsabove = True)
for i in range(contrastfm.size):
    axes.text(temperatures[i], contrastfm[i], str(i+1), color="black", fontsize=8)
axes.legend(loc='lower right')
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('contrast')
axes.grid(True)
axes.xaxis.set_ticks(np.arange(20,300,20))
axes.yaxis.set_ticks(np.arange(0.04,0.2,0.01))
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'countrate_vs_temperature'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(temperatures, sigCtsRatefm/1e3, linestyle='None',marker='o',label='f- sig', color = 'blue')
axes.plot(temperatures, refCtsRatefm/1e3, linestyle='None',marker='o',label='f- ref', color = 'indigo')
axes.plot(temperatures, sigCtsRatefp/1e3, linestyle='None',marker='o',label='f+ sig', color = 'red')
axes.plot(temperatures, refCtsRatefp/1e3, linestyle='None',marker='o',label='f+ ref', color = 'orangered')
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('countrate [kcts/s]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'countrate_vs_temperature_fm'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(temperatures, sigCtsRatefm/1e3, linestyle='-',marker='None',label='f- sig order', color = 'lightblue')
axes.plot(temperatures, sigCtsRatefm/1e3, linestyle='None',marker='.',label='f- sig', color = 'blue')
axes.plot(temperatures, refCtsRatefm/1e3, linestyle='None',marker='.',label='f- ref', color = 'green')
for i in range(temperatures.size):
    axes.text(temperatures[i], sigCtsRatefm[i]/1e3, str(i+1), color="black", fontsize=8)
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('countrate [kcts/s]')
axes.grid(True)
axes.xaxis.set_ticks(np.arange(20,300,20))
axes.yaxis.set_ticks(np.arange(200,750,50))
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'countrate_vs_temperature_fm_sig'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(temperatures, sigCtsRatefm/1e3, linestyle='-',marker='None',label='f- sig order', color = 'lightblue')
axes.plot(temperatures, sigCtsRatefm/1e3, linestyle='None',marker='.',label='f- sig', color = 'blue')
for i in range(temperatures.size):
    axes.text(temperatures[i], sigCtsRatefm[i]/1e3, str(i+1), color="black", fontsize=8)
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('countrate [kcts/s]')
axes.grid(True)
axes.xaxis.set_ticks(np.arange(20,300,20))
axes.yaxis.set_ticks(np.arange(340,700,50))
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'countrate_vs_temperature_fm_ref'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(temperatures, refCtsRatefm/1e3, linestyle='-',marker='None',label='f- ref order', color = 'lightblue')
axes.plot(temperatures, refCtsRatefm/1e3, linestyle='None',marker='.',label='f- ref', color = 'blue')
for i in range(temperatures.size):
    axes.text(temperatures[i], refCtsRatefm[i]/1e3, str(i+1), color="black", fontsize=8)
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('countrate [kcts/s]')
axes.grid(True)
axes.xaxis.set_ticks(np.arange(20,300,20))
axes.yaxis.set_ticks(np.arange(200,600,50))
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'fwhm_vs_temperature'
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(temperatures, fwhmfm/1e6, linestyle='-',marker='.',label='f-')
axes.plot(temperatures, fwhmfp/1e6, linestyle='-',marker='.',label='f+')
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('FWHM HF- [MHz]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'luminescence_vs_temperature'
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(temperatures, luminfm/1e6, linestyle='-',marker='.',label='f-')
axes.plot(temperatures, luminfp/1e6, linestyle='-',marker='.',label='f+')
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('luminescence [M?]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'frequ_shift_vs_temperature'
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(temperatures, (freqfm - freqfm[0])/1e6, linestyle='-',marker='.',label='f-')
axes.plot(temperatures, (freqfp - freqfp[0])/1e6, linestyle='-',marker='.',label='f+')
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('f - f_lowestT [MHz]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'frequ_CMS_vs_temperature'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(temperatures, frequCMS/1e6, linestyle='-', marker='None', label='order', color = 'lightblue')
axes.errorbar(temperatures, frequCMS/1e6, yerr=frequCMSerr/1e6, linestyle='None', marker='.', label='(f-HF- + f+HF-)/2  - 2.77GHz - 1.525MHz', color = 'blue', ecolor = 'blue', barsabove = True)
for i in range(temperatures.size):
    axes.text(temperatures[i], frequCMS[i]/1e6, str(i+1), color="black", fontsize=8)
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('common mode shift [MHz]')
axes.grid(True)
axes.xaxis.set_ticks(np.arange(20,300,20))
axes.yaxis.set_ticks(np.arange(-3,6,1))
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'uWAmpl_vs_temperature'
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(temperatures, uWAmplfm, linestyle='-', marker='.', label='f-', color = 'blue')
axes.plot(temperatures, uWAmplfp, linestyle='-', marker='.', label='f+', color = 'green')
axes.legend()
axes.set_title(name)
axes.set_xlabel('temperature [K]')
axes.set_ylabel('uW amplitude for t_pi=1us')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()










##################################
## Power Sweep Rabis #############
##################################

# plot vector data power sweep rabis:
name = 'power_sweep_rabis_fm'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(associatedDict.keys())
plotidx = -1
for key in associatedDict.keys():
    plotidx += 1
    fileVectorData = h5py.File(folderpath+'\\'+loadDictPowerSweepRabifm[key]+'\\seq0\\eval\\'+'rabiAmplitudeSweep.h5', 'r')
    vectorData = fileVectorData['data']
    amplitude = vectorData['amplitude'][0,0]
    rabicontrast = vectorData['contrast'][0,0]
    curvename = '{}'.format(key)
    axes.plot(amplitude, rabicontrast, label=curvename,
              color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                      (plotincr*plotidx)**3,
                       (1 - plotincr*plotidx)**3],
              )
axes.legend(prop={'size': 7})
axes.set_title(name)
axes.set_xlabel('uW amplitude')
axes.set_ylabel('rabi contrast f- HF-')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'power_sweep_rabis_fp'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(associatedDict.keys())
plotidx = -1
for key in associatedDict.keys():
    plotidx += 1
    fileVectorData = h5py.File(folderpath+'\\'+loadDictPowerSweepRabifp[key]+'\\seq0\\eval\\'+'rabiAmplitudeSweep.h5', 'r')
    vectorData = fileVectorData['data']
    amplitude = vectorData['amplitude'][0,0]
    rabicontrast = vectorData['contrast'][0,0]
    curvename = '{}'.format(key)
    axes.plot(amplitude, rabicontrast, label=curvename,
              color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                      (plotincr*plotidx)**3,
                       (1 - plotincr*plotidx)**3],
              )
axes.legend(prop={'size': 7})
axes.set_title(name)
axes.set_xlabel('uW amplitude')
axes.set_ylabel('rabi contrast f+ HF-')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()




##################################
## Histograms ####################
##################################
# plot histogram data of one pulsed odmr:
key = '294.3K'
name = 'pulse_histogram_odmr_onvsoffRes_'+key
fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\'+'histogram.h5', 'r')
histo = fileVectorData['data'][0,0,:]
histotimes = np.arange(0,histo.size)*10e-9 # the DAQ samples with 100MHz, thus each pixel is 10ns.
fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
vectorData = fileVectorData['data']
freqs = vectorData['frequency'][0,0]
file = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\'+'scalarData.h5', 'r')
scalarData = file['data']
resFreq = scalarData['odmr:resonanceFrequency0'][0,0]
fig = plt.figure(figsize=(5,6.5))
axes = fig.add_subplot(111)
#idxRange = [getIndx(5.5e-6, histotimes), getIndx(7.5e-6, histotimes)] # between 5.5us and 7.5us
pulseNbrList = [1, getIndx(resFreq, freqs)] # range from 0 to (excluding) freqs.size
pulseDuration = histotimes[-1]/freqs.size
for pulseNbr in pulseNbrList:
    startIdx = getIndx(pulseDuration*pulseNbr, histotimes)
    endIdx = getIndx(pulseDuration*(pulseNbr + 1), histotimes)
    idxRange = [startIdx, endIdx]    
    thisPulsetimes = histotimes[idxRange[0]:idxRange[1]]
    thisPulseHisto = histo[idxRange[0]:idxRange[1]]
    t0 = thisPulsetimes[np.argmax(thisPulseHisto > 3*thisPulseHisto[0])]
    axes.plot(
            thisPulsetimes*1e9 - t0*1e9,
            thisPulseHisto/1e3,
            label='f- freq={} GHz'.format(freqs[pulseNbr]/1e9))
axes.legend()
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('counts [kcts]')
axes.set_xlim(-500,1600)
axes.set_ylim(-0.1,9.5)
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

# plot histogram data of several odmrs
#keyList = ['36.7K', '133.6K']
name = 'pulse_histogram_odmr_offRes'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(associatedDict.keys()) # keyList
plotidx = -1
for key in associatedDict.keys(): # keyList
    plotidx += 1
    pulseNbrList = [1] # range from 0 to (excluding) freqs.size
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\'+'histogram.h5', 'r')
    histo = fileVectorData['data'][0,0,:]
    histotimes = np.arange(0,histo.size)*10e-9 # the DAQ samples with 100MHz, thus each pixel is 10ns.
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    freqs = vectorData['frequency'][0,0]
    
    pulseDuration = histotimes[-1]/freqs.size
    for pulseNbr in pulseNbrList:
        startIdx = getIndx(pulseDuration*pulseNbr, histotimes)
        endIdx = getIndx(pulseDuration*(pulseNbr + 1), histotimes)
        idxRange = [startIdx, endIdx]    
        thisPulsetimes = histotimes[idxRange[0]:idxRange[1]]
        thisPulseHisto = histo[idxRange[0]:idxRange[1]]
        t0 = thisPulsetimes[np.argmax(thisPulseHisto > 3*thisPulseHisto[0])]
        axes.plot(
                thisPulsetimes*1e9 - t0*1e9,
                thisPulseHisto/np.max(thisPulseHisto),
                label='f-, freq={:.4f} GHz, {}'.format(freqs[pulseNbr]/1e9, key),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )
axes.legend(prop={'size': 7})
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('norm. counts [a.u.]')
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'pulse_histogram_odmr_onRes'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(associatedDict.keys())
plotidx = -1
for key in associatedDict.keys():
    plotidx += 1
   
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\'+'histogram.h5', 'r')
    histo = fileVectorData['data'][0,0,:]
    histotimes = np.arange(0,histo.size)*10e-9 # the DAQ samples with 100MHz, thus each pixel is 10ns.
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    freqs = vectorData['frequency'][0,0]
    
    file = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\'+'scalarData.h5', 'r')
    scalarData = file['data']
    resFreq = scalarData['odmr:resonanceFrequency0'][0,0]
    
    pulseNbrList = [getIndx(resFreq, freqs)] # range from 0 to (excluding) freqs.size
    
    pulseDuration = histotimes[-1]/freqs.size
    for pulseNbr in pulseNbrList:
        startIdx = getIndx(pulseDuration*pulseNbr, histotimes)
        endIdx = getIndx(pulseDuration*(pulseNbr + 1), histotimes)
        idxRange = [startIdx, endIdx]    
        thisPulsetimes = histotimes[idxRange[0]:idxRange[1]]
        thisPulseHisto = histo[idxRange[0]:idxRange[1]]
        t0 = thisPulsetimes[np.argmax(thisPulseHisto > 3*thisPulseHisto[0])]
        axes.plot(
                thisPulsetimes*1e9 - t0*1e9,
                thisPulseHisto/np.max(thisPulseHisto),
                label='f-, freq={:.4f} GHz, {}'.format(freqs[pulseNbr]/1e9, key),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )
axes.legend(prop={'size': 7})
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('norm. counts [a.u.]')
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'pulse_histogram_odmr_offRes_Abs'
keyList = [
        '36.7K',
        '44.5K',
        '50.7K',
        '55.1K',
        '60.5K',
        '68.8K',
        '75.9K',
        '80.3K',
        '85.7K',
        '98.8K',
        '102.2K',
        '106.9K',
        '109.9K',
        '133.6K',
        '294.3K',
        ]
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(keyList)
plotidx = -1
for key in keyList:
    plotidx += 1
    pulseNbrList = [1] # range from 0 to (excluding) freqs.size
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\'+'histogram.h5', 'r')
    histo = fileVectorData['data'][0,0,:]
    histotimes = np.arange(0,histo.size)*10e-9 # the DAQ samples with 100MHz, thus each pixel is 10ns.
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    freqs = vectorData['frequency'][0,0]
    
    pulseDuration = histotimes[-1]/freqs.size
    for pulseNbr in pulseNbrList:
        startIdx = getIndx(pulseDuration*pulseNbr, histotimes)
        endIdx = getIndx(pulseDuration*(pulseNbr + 1), histotimes)
        idxRange = [startIdx, endIdx]    
        thisPulsetimes = histotimes[idxRange[0]:idxRange[1]]
        thisPulseHisto = histo[idxRange[0]:idxRange[1]]
        t0 = thisPulsetimes[np.argmax(thisPulseHisto > 3*thisPulseHisto[0])]
        axes.plot(
                thisPulsetimes*1e9 - t0*1e9,
                thisPulseHisto/1e3,
                label='f-, freq={:.4f} GHz, {}'.format(freqs[pulseNbr]/1e9, key),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )
axes.legend(prop={'size': 7})
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('counts [k]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()





##################################
## SSL ###########################
##################################
# plot vector data SSL:
name = 'SSL_250nsInt'
fig = plt.figure()
axes = fig.add_subplot(111)
for key in loadDictSSL.keys():
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\eval\\'+'SSL.h5', 'r')
    vectorData = fileVectorData['data']
    pulseDelay = vectorData['pulseDelay'][0,0]
    fluorescence = vectorData['fluorescence'][0,0]
    curvename = '{}'.format(key)
    axes.plot(pulseDelay*1e9, fluorescence, label=curvename)
axes.legend()
axes.set_title(name)
axes.set_xlabel('pulseDelay [ns]')
axes.set_ylabel('fluorescence')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()


# plot staggered histograms of pulse instances for one temperature:
key = '53.4K'
name = 'SSL_histo_'+key
fig = plt.figure()
axes = fig.add_subplot(111)

fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'histogram.h5', 'r')
histo = fileVectorData['data'][0,0,:]
histotimes = np.arange(0,histo.size)*10e-9  # the DAQ samples with 100MHz, thus each pixel is 10ns.

fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\eval\\'+'SSL.h5', 'r')
vectorData = fileVectorData['data']
pulseDelays = vectorData['pulseDelay'][0,0]

fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'integratedCounts.h5', 'r')
vectorData = fileVectorData['data']
timetags = vectorData['timetag'][0,0]
timetags = np.append(timetags, histotimes[-1])  # last element in timetags contains end of last pulse repetition

plotidx = -1
plotincr = 1/pulseDelays.size
max2ndPulses = []
max2ndPulseRelTimes = []
for pulseNbr in range(pulseDelays.size):
    plotidx += 1

    startIdx = getIndx(timetags[pulseNbr*2], histotimes)
    endIdx = getIndx(timetags[(pulseNbr+1)*2], histotimes)
    idxRange = [startIdx, endIdx]
    thisPulseRelTimes = histotimes[idxRange[0]:idxRange[1]] - timetags[pulseNbr*2]
    thisPulseHisto = histo[idxRange[0]:idxRange[1]]
    startIdx2ndPulse = getIndx(timetags[pulseNbr*2 + 1], histotimes)
    argmax2ndPulse = np.argmax(histo[startIdx2ndPulse:idxRange[1]]) + startIdx2ndPulse
    max2ndPulseRelTime = histotimes[argmax2ndPulse] - timetags[pulseNbr*2]
    max2ndPulse = np.average(histo[argmax2ndPulse-1:argmax2ndPulse+2])  # use the 30ns with highest fluorescence
    
    max2ndPulses.append(max2ndPulse)
    max2ndPulseRelTimes.append(max2ndPulseRelTime)
    
    axes.plot(
            thisPulseRelTimes*1e9,
            thisPulseHisto/1e3,
#            label='puseDelay={:.4f} ns, {}'.format(pulseDelays[pulseNbr]*1e9, key),
            color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                    (plotincr*plotidx)**3,
                    (1 - plotincr*plotidx)**3],
            )
        
max2ndPulses = np.array(max2ndPulses)
max2ndPulseRelTimes = np.array(max2ndPulseRelTimes)
axes.plot(
        max2ndPulseRelTimes*1e9,
        max2ndPulses/1e3,
        marker='.'
        )
#axes.legend()
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('counts [k]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()


# plot 2nd laser pulse peak and fit for SSL
name = 'SSL_fits_30nsInt'
keyList = [
        '35.2K',  # 20min after last odmrs+rabis+uW in xyz tracking
        '53.4K',  # right after one odmr
        '57.6K',  # right after several odmrs+rabis
        '66.0K',  # 40min after last odmrs, uW on during xyz tracking before start
        '81.3K',  # hours after last uW
        '89.5K',  # hours after last uW
        '94.2K',  # hours after last uW
        '103.2K',  # hours after last uW
        '111.9K',  # hours after last uW
        '120.2K',  # hours after last uW
        '128.6K',  # hours after last uW
        '138.5K',  # hours after last uW
        '147.2K',  # hours after last uW
        '295.1K',  # days after last uW
        ]
# fit parameter estimates:
A_est     = 0.5
tau_est   = 350e-9
paramsEstim = np.array([A_est, tau_est])
paramsFitFlags = [True, True]
paramsNames = ('A', 'tau')
# set fit parameter bounds:
paramsLowBound = np.array([-np.inf, -np.inf])
paramsUpBound = np.array([+np.inf, +np.inf])
paramsBounds = (paramsLowBound, paramsUpBound)
tauFits = np.array([np.NaN for i in range(len(loadDictSSL.keys()))])
tauFitErrs = np.array([np.NaN for i in range(len(loadDictSSL.keys()))])
tempFits = np.array([np.NaN for i in range(len(loadDictSSL.keys()))])
def normRecoverFunc(t, A, tau):
    return 1 - A*np.exp(-t/tau)
normRecoverFunc = np.vectorize(normRecoverFunc) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
plotincr = 1/len(loadDictSSL.keys())
plotidx = -1
for key in loadDictSSL.keys():  # loop over all SSL measurements, so that the fit results are available, but only plot keyList.
    plotidx += 1
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'histogram.h5', 'r')
    histo = fileVectorData['data'][0,0,:]
    histotimes = np.arange(0,histo.size)*10e-9  # the DAQ samples with 100MHz, thus each pixel is 10ns.
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\eval\\'+'SSL.h5', 'r')
    vectorData = fileVectorData['data']
    pulseDelays = vectorData['pulseDelay'][0,0]
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'integratedCounts.h5', 'r')
    vectorData = fileVectorData['data']
    timetags = vectorData['timetag'][0,0]
    timetags = np.append(timetags, histotimes[-1])  # last element in timetags contains end of last pulse repetition
    
    max1stPulses = []
    max2ndPulses = []
    for pulseNbr in range(pulseDelays.size):
        startIdx = getIndx(timetags[pulseNbr*2], histotimes)
        endIdx = getIndx(timetags[(pulseNbr+1)*2], histotimes) 
        startIdx2ndPulse = getIndx(timetags[pulseNbr*2 + 1], histotimes)
        argmax1stPulse = np.argmax(histo[startIdx:startIdx2ndPulse]) + startIdx
        argmax2ndPulse = np.argmax(histo[startIdx2ndPulse:endIdx]) + startIdx2ndPulse
        max1stPulse = np.average(histo[argmax1stPulse-1:argmax1stPulse+2])  # use the 30ns with highest fluorescence
        max2ndPulse = np.average(histo[argmax2ndPulse-1:argmax2ndPulse+2])  # use the 30ns with highest fluorescence
        max1stPulses.append(max1stPulse)
        max2ndPulses.append(max2ndPulse)
    max1stPulses = np.array(max1stPulses)
    max2ndPulses = np.array(max2ndPulses)
    max2ndPulsesNorm = max2ndPulses/max1stPulses  #np.mean(max2ndPulses[-4:])
    fitparams, fiterrs = curvefit(normRecoverFunc,
                                  pulseDelays,
                                  max2ndPulsesNorm,
                                  paramsEstim,
                                  paramsFitFlags,
                                  bounds=paramsBounds
                                  )
    tauFits[plotidx] = fitparams[paramsNames.index('tau')]
    tauFitErrs[plotidx] = fiterrs[paramsNames.index('tau')]
    tempFits[plotidx] = associatedDict[key]
    
    if key in keyList:
        axes.plot(
                pulseDelays*1e9,
                max2ndPulsesNorm,
                marker='.',
                linestyle="None",
                label='{}'.format(key),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )
        denseXarray = np.arange(pulseDelays[0], pulseDelays[-1], (pulseDelays[-1]-pulseDelays[0])/1000)
        axes.plot(
                denseXarray*1e9,
                normRecoverFunc(denseXarray, *fitparams),
                linestyle='--',
                label='Fit: {} = {:.0f}+/-{:.0f} ns'.format(paramsNames[1], fitparams[1]*1e9, fiterrs[1]*1e9),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )

axes.legend(prop={'size': 8})
axes.set_title(name)
axes.set_xlabel('pulse delay [ns]')
axes.set_ylabel('norm. counts')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

name = 'SSL_30nsInt'
fig = plt.figure()
axes = fig.add_subplot(111)
axes.errorbar(        
        tempFits,
        tauFits*1e9,
        yerr = tauFitErrs*1e9,
        linestyle='-', marker='.', ecolor = 'red', barsabove = True)
axes.set_title(name)
axes.set_ylabel('shelving state lifetime tau [ns]')
axes.set_xlabel('temperature [K]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

# fit with function from Robledo2011:
name = 'SSL_30nsInt_fit'
kB = 8.6173e-5  # Boltzman constant, unit: eV/K
def lifetimeBoseEinsteinFunc(T, tau0, DeltaE):
    return tau0*( 1 - np.exp(-DeltaE/(kB*T) ) )
lifetimeBoseEinsteinFunc = np.vectorize(lifetimeBoseEinsteinFunc) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
# fit parameter estimates:
tau0_est   = 371e-9  # s
DeltaE_est = 16.6e-3  # eV
paramsEstim = np.array([tau0_est, DeltaE_est])
paramsFitFlags = [True, True]
paramsNames = ('tau0', 'DeltaE')
# set fit parameter bounds:
paramsLowBound = np.array([-np.inf, -np.inf])
paramsUpBound = np.array([+np.inf, +np.inf])
paramsBounds = (paramsLowBound, paramsUpBound)
fitparams, fiterrs = curvefit(lifetimeBoseEinsteinFunc,
                              tempFits,
                              tauFits,
                              paramsEstim,
                              paramsFitFlags,
                              bounds=paramsBounds
                              )
fig = plt.figure()
axes = fig.add_subplot(111)
axes.set_xscale("log", nonposx='mask')
axes.errorbar(        
        tempFits,
        tauFits*1e9,
        yerr = tauFitErrs*1e9, label='tau',
        linestyle='', marker='o', ecolor = 'red', barsabove = True)
axes.plot(tempFits, lifetimeBoseEinsteinFunc(tempFits, *paramsEstim)*1e9, linestyle='-', color='gray',
          label='Robledo2011')
axes.plot(tempFits, lifetimeBoseEinsteinFunc(tempFits, *fitparams)*1e9, linestyle='-',
          label='Fit:\n{} = {:.0f}+/-{:.0f} ns\n{} = {:.0f}+/-{:.0f} meV'.format(
                  paramsNames[0], fitparams[0]*1e9, fiterrs[0]*1e9,
                  paramsNames[1], fitparams[1]*1e3, fiterrs[1]*1e3)
          )
axes.set_title(name)
axes.set_ylabel('shelving state lifetime tau [ns]')
axes.set_xlabel('temperature [K]')
xticksLocs = [40,50,60,70,80,100,200,300]
axes.set_xticks(xticksLocs)
axes.set_xticklabels(xticksLocs)
#axes.xaxis.set_ticks(np.array([40,50,80,100,200,300]))
axes.legend()
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()









##################################
## Saturation Curve ##############
##################################
# Evaluate data for 'LaserPowerTroom'.

# Load counts off-resonance, convert to countrate, and plot vs laser power.
laserPowersTroom = []
refCountRateTroom = []
sigCountRateTroom = []
for key in associatedDictLaserPowerTroom.keys():
    fileVectorData = h5py.File(folderpath+'\\'+loadDictLaserPowerTroom[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    sig = vectorData['sig'][0,0]
    ref = vectorData['ref'][0,0]
    sigmax = np.max(sig)
    sigOffResAvg = np.average(sig[(sigmax - 2*np.sqrt(sigmax)) < sig])
    sigCtsRate = sigOffResAvg/(t_int * laserPowerTroomRepetitions) # signal counts/s off-rensoncance. This gives luminescence in first t_int seconds of laser excitation.
    refCtsRate = np.average(ref)/(t_int * laserPowerTroomRepetitions) # reference counts/s. This gives luminescence in laser excitation steady state.
    sigCountRateTroom.append(sigCtsRate)
    refCountRateTroom.append(refCtsRate)
    laserPowersTroom.append(associatedDictLaserPowerTroom[key])
laserPowersTroom = np.sort(laserPowersTroom)
refCountRateTroom = np.sort(refCountRateTroom)
sigCountRateTroom = np.sort(sigCountRateTroom)

# compare with data taken at same temperature before:
keyList = [
        '295.1K',
        '294.3K',
        ]
refCountRateTroom_compare = []
sigCountRateTroom_compare = []
for key in keyList:
    fileVectorData = h5py.File(folderpath+'\\'+loadDictpODMRfm[key]+'\\seq0\\eval\\'+'odmr.h5', 'r')
    vectorData = fileVectorData['data']
    sig = vectorData['sig'][0,0]
    ref = vectorData['ref'][0,0]
    sigmax = np.max(sig)
    sigOffResAvg = np.average(sig[(sigmax - 2*np.sqrt(sigmax)) < sig])
    sigCtsRate = sigOffResAvg/(t_int * laserPowerTroomRepetitions) # signal counts/s off-rensoncance. This gives luminescence in first t_int seconds of laser excitation.
    refCtsRate = np.average(ref)/(t_int * laserPowerTroomRepetitions) # reference counts/s. This gives luminescence in laser excitation steady state.
    sigCountRateTroom_compare.append(sigCtsRate)
    refCountRateTroom_compare.append(refCtsRate)

name = 'countrate_vs_laserpower_Troom'
fig = plt.figure(figsize=(15,8))
axes = fig.add_subplot(111)
axes.plot(laserPowersTroom*1e6, refCountRateTroom/1e3, linestyle='-',marker='o',label='ref', color = 'blue')
axes.plot(laserPowersTroom*1e6, sigCountRateTroom/1e3, linestyle='',marker='.',label='sig', color = 'gray')
for i, key in enumerate(keyList):
    axes.axhline(refCountRateTroom_compare[i]/1e3, label=key, color = 'black')
axes.legend()
axes.set_title(name)
axes.set_xlabel('laser power [uW]')
axes.set_ylabel('countrate [kcts/s]')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()







































# testing SSL, calculate own pulse times...
name = 'SSL'
fig = plt.figure()
axes = fig.add_subplot(111)
plotincr = 1/len(loadDictSSL.keys())
plotidx = -1
for key in loadDictSSL.keys():
    plotidx += 1
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'histogram.h5', 'r')
    histo = fileVectorData['data'][0,0,:]
    histotimes = np.arange(0,histo.size)*10e-9  # the DAQ samples with 100MHz, thus each pixel is 10ns.
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\eval\\'+'SSL.h5', 'r')
    vectorData = fileVectorData['data']
    pulseDelays = vectorData['pulseDelay'][0,0]
    
    fileVectorData = h5py.File(folderpath+'\\'+loadDictSSL[key]+'\\seq0\\'+'integratedCounts.h5', 'r')
    vectorData = fileVectorData['data']
    timetags = vectorData['timetag'][0,0]
    timetags = np.append(timetags, histotimes[-1])  # last element in timetags contains end of last pulse repetition
    
#    histogramOffset
    
#    axes.plot(
#            histotimes*1e9,
#            histo/1e3,
#            label='puseDelay={:.4f} ns, {}'.format(pulseDelays[pulseNbr]*1e9, key),
#            color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
#                    (plotincr*plotidx)**3,
#                    (1 - plotincr*plotidx)**3],
#            )
#    axes.plot(timetags*1e9,np.zeros(timetags.size),label='timetags',linestyle='-',marker='.')
    
    
#    pulseDurationWithoutSweep = 4.2e-6  # units: s
#    pulseStarts = [histotimes[0]]  # add the first time frame
#    pulseStarts.extend([(i+1)*pulseDurationWithoutSweep + pulseDelays[:i].sum() for i in range(pulseDelays.size)])  # also add the last time frame, thus pulseStarts contains all starts of pulse blocks in the histogram and as last element additionaly the total histogram time.
#    pulseStarts = np.array(pulseStarts)
#    
#    print('pulseStarts end = {}us, length histogram = {}us'.format(pulseStarts[-1]*1e6, histotimes[-1]*1e6))
#
    for pulseNbr in range(pulseDelays.size):
        startIdx = getIndx(timetags[pulseNbr*2], histotimes)
        endIdx = getIndx(timetags[(pulseNbr+1)*2], histotimes)
        idxRange = [startIdx, endIdx]    
        thisPulsetimes = histotimes[idxRange[0]:idxRange[1]]
        thisPulseHisto = histo[idxRange[0]:idxRange[1]]
        t0 = thisPulsetimes[np.argmax(thisPulseHisto > 3*thisPulseHisto[0])]
        axes.plot(
                thisPulsetimes*1e9 - t0*1e9,
                thisPulseHisto/1e3,
                label='puseDelay={:.4f} ns, {}'.format(pulseDelays[pulseNbr]*1e9, key),
                color= [1.0 - 4*(plotincr*plotidx - 0.5)**2,
                        (plotincr*plotidx)**3,
                        (1 - plotincr*plotidx)**3],
                )
axes.legend()
axes.set_title(name)
axes.set_xlabel('time - t0 [ns]')
axes.set_ylabel('counts [k]')
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()




