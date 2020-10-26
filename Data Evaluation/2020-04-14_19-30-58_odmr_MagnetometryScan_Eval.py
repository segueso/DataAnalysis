# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 19:09:11 2020

@author: sternst
"""

import h5py
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def ensure_dir(file_path):
    """If a file is to be saved to file_path, this function
    ensures that the folder specified in this path exists or
    is created if it does not. The valide file_path is returned.
    """
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    return file_path

##############################
# Specify where the data is #
#############################
folderpath = r'P:\spin\NV projects\VarT NV setup\Measurement Data Backup'
foldername = '2020-04-14_19-30-58_odmr.seq'
filenameZ = 'scalarData.h5' # z data
filenameXY = 'imageMeta.json' # xy data

################################
# Load z data and set savepath #
################################
file = h5py.File(folderpath+'\\'+foldername+'\\'+filenameZ, 'r')
savepath = folderpath+'\\'+foldername+'_analysis'
scalarData = file['data']
print(scalarData.dtype)

#######################
# Get x,y coordinates #
#######################
with open(folderpath+'\\'+foldername+'\\'+filenameXY, 'r') as read_file:
    paramdict = json.load(read_file)
center = paramdict['rect']['center']
size = paramdict['rect']['size']
pixel = scalarData['odmr:resonanceFrequency0'].shape
grid_y_full, grid_x_full = np.meshgrid(
        np.linspace(center[1]-size[1]/2, center[1]+size[1]/2, num=pixel[1]),
        np.linspace(center[0]-size[0]/2, center[0]+size[0]/2, num=pixel[0])
        )  # this gives the array for the x and y coordinate as they are displayed in QS3 corresponding to arrays in scalarData.

conversion2Volt = 1e6
grid_x_full *= conversion2Volt
grid_y_full *= conversion2Volt


#######################
# Resonance Frequency #
#######################
data = scalarData['odmr:resonanceFrequency0']
err = scalarData['odmr:resonanceFrequency_err0']
print(data.shape)
name = 'ODMR_ResF0'
unitZ           = 'Hz'
scaleFactorZ    = 1e9
prefixZ         = 'G'
plotrangeZ      = [2.6454e9, 2.6466e9]
unitXY          = 'V'
scaleFactorXY   = 1
prefixXY        = ''
#plotrangeXY    = [[0e-6,1e-6],[0e-6,1e-6]]

grid_z = np.copy(data)
grid_x = np.copy(grid_x_full)
grid_y = np.copy(grid_y_full)

# plot image:
fig = plt.figure()
ax  = fig.add_subplot(111)
ax.set_title('{}, {}'.format(name, foldername))
ax.set_xlabel('x [{}{}]'.format(prefixXY, unitXY))
ax.set_ylabel('y [{}{}]'.format(prefixXY, unitXY))
ax.set_aspect('equal')    # "scaling ratio" 1:1 to represent reality
#ax.set_xlim( plotrangeXY[0, 0]/scaleFactorXY, plotrangeXY[0, 1]/scaleFactorXY )
#ax.set_ylim( plotrangeXY[1, 0]/scaleFactorXY, plotrangeXY[1, 1]/scaleFactorXY )
cp = ax.pcolormesh(
        grid_x/scaleFactorXY,
        grid_y/scaleFactorXY,
        grid_z/scaleFactorZ,
        vmin = plotrangeZ[0]/scaleFactorZ,
        vmax = plotrangeZ[1]/scaleFactorZ,
        cmap='magma'
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)

# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)


# also convert to magnetic field, assuming the magnet was aligned (which it was not):
Hz2TconvFac = 28.025e9
grid_z_conv = np.copy(data)
valid = np.logical_not(np.isnan(grid_z_conv)) # find valid data points i.e. no nans
averageZ = np.average(grid_z_conv[valid])
grid_z_conv -= averageZ
grid_z_conv /= Hz2TconvFac # 28.025e9 Hz/T

name = 'ODMR_ResF0_converted'
unitZ           = 'T'
scaleFactorZ    = 1e-6
prefixZ         = 'u'
plotrangeZ      = [-25e-6, 20e-6]

# plot image again:
fig = plt.figure(figsize=(10,6))
ax  = fig.add_subplot(111)
ax.set_title('{}, {}'.format(name, foldername))
ax.set_xlabel('x [{}{}]'.format(prefixXY, unitXY))
ax.set_ylabel('y [{}{}]'.format(prefixXY, unitXY))
ax.set_aspect('equal')    # "scaling ratio" 1:1 to represent reality
#ax.set_xlim( plotrangeXY[0, 0]/scaleFactorXY, plotrangeXY[0, 1]/scaleFactorXY )
#ax.set_ylim( plotrangeXY[1, 0]/scaleFactorXY, plotrangeXY[1, 1]/scaleFactorXY )
cp = ax.pcolormesh(
        grid_x/scaleFactorXY,
        grid_y/scaleFactorXY,
        grid_z_conv/scaleFactorZ,
        vmin = plotrangeZ[0]/scaleFactorZ,
        vmax = plotrangeZ[1]/scaleFactorZ,
        cmap='magma'
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)



########################################################
# Curve fitting routine that supports fixed parameters #
########################################################
def curvefit(func, xdata, ydata, estims, fitflags, sigma=None, bounds=None):
    """
    Curve fitting routine that supports fixed parameters.
    Based on scipy.optimize.curve_fit, for more Details see there.
    
    Parameters
    ----------
    func : model function used for fit. Takes x as first argument, then all N ordered parameters.
    xdata : xdata to fit to. 1D numpy array.
    ydata : ydata to fit to. 1D numpy array.
    estims : estimates/fixed parameter values. 1D numpy array of length N.
    fitflags : set which parameters are fitted/fix. list of length N with bool-type elements.
    sigma : errors on ydata. 1D numpy array. Optional.
    bounds : bounds within which fit routine optimizes. tuple of two 1D numpy arrays of length N. Optional.

    Returns
    -------
    fullParams : full set of parameters that func takes, composed of fitted and fixed. tuple of length N.
    fullParams_err : sigmas corresponding to fullParams, fixed ones have value 0. tuple of length N.
    """
    if not True in fitflags:
        return estims, np.zeros(len(fitflags))
    fitParamsEstim = []
    for i in range(len(fitflags)):
        if fitflags[i]:
            fitParamsEstim.append(estims[i])
    fitParamBounds = [np.array([]), np.array([])]
    if type(bounds) == type(None):
        fitParamBounds = [-np.inf, np.inf]
    else:
        for i in range(len(fitflags)):
            if fitflags[i]:
                fitParamBounds[0] = np.append(fitParamBounds[0], bounds[0][i])
                fitParamBounds[1] = np.append(fitParamBounds[1], bounds[1][i])
    if type(sigma) == type(None):
        absolute_sigma = False
    else:
        absolute_sigma = True
    def makeFullParams(fitparams, flags=fitflags, est=estims):
        params = []
        fitidx = 0
        for i in range(len(flags)):
            if flags[i]:
                params.append(fitparams[fitidx])
                fitidx += 1
            else:
                params.append(est[i])
        return tuple(params)
    func = np.vectorize(func)  # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
    fitfunc = lambda x, *fitParams: func(x, *makeFullParams(fitParams))
        # todo: is it wise to use lambda here? Does it alos work with usual defenitions?
    # todo: maybe use x_scale =... keyword to scale by estimates. See https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares
    fitoptimal, covariance = curve_fit(fitfunc,
                                       xdata,
                                       ydata,
                                       sigma=sigma,
                                       p0=fitParamsEstim,
                                       absolute_sigma=absolute_sigma, # https://stackoverflow.com/questions/31704940/using-the-absolute-sigma-parameter-in-scipy-optimize-curve-fit
                                       bounds=fitParamBounds
                                       )
    fiterr = np.sqrt(np.diag(covariance))
    fullParams = makeFullParams(fitoptimal, flags=fitflags, est=estims)
    fullParams_err = makeFullParams(fiterr, flags=fitflags, est=np.zeros(len(fitflags)))
    return fullParams, fullParams_err

def weighted_avg_and_std(values, errors):
    """
    Return the weighted average and standard error of the
    weighted mean (with variance weights) based on errors
    of the values. Assuming Gaussian distributions.
    values, errors -- Numpy ndarrays with the same shape.
    NaN values are ignored.
    See https://en.wikipedia.org/wiki/Weighted_arithmetic_mean
    """
    valid = np.logical_not(np.isnan(values) | np.isnan(errors))
    average = np.average(values[valid], weights=1/errors[valid]**2)
    stderr = np.sqrt(1/np.sum(1/errors[valid]**2))
    return (average, stderr)





###################################################################################################################
# Magnetic field of a very narrow (w<<z) and thick (d>>z) ferromagnetic stripe with out of plane magnetization Ms #
###################################################################################################################
# units: SI
# see magnetization_reconstruction 20191030 pdf from Christian and my Mathematica file B field of Mz stripe
# the magnetic stripe is along the y-axis, fast axis (trace) of the scan is the (+) x-axis, z-axis is thus out of plane
mu0 = 4*np.pi*1e-7
def BX(x, x0, z, Mzw):
    return mu0*Mzw*(x-x0)/(2*np.pi*((x-x0)**2+z**2))
def BZ(x, x0, z, Mzw):
    return mu0*Mzw*z/(2*np.pi*((x-x0)**2+z**2))
def BY(x, x0, z, Mzw):
    return 0
def B(x, x0, z, Mzw):
    return np.array([
            BX(x, x0, z, Mzw),
            BY(x, x0, z, Mzw),
            BZ(x, x0, z, Mzw)
            ])
def NVdirec(theta, phi):
    return np.array([
            np.sin(theta)*np.cos(phi),
            np.sin(theta)*np.sin(phi),
            np.cos(theta)
            ])
# NOTE: the NV axis here is determined relative to the stripe geometry. Theta and Phi have to be transformed to this coordinate system from the tip coordinate system.
def BNV(x, x0, z, Mzw, B0, theta, phi):
    return np.dot(
            NVdirec(theta, phi),
            B(x, x0, z, Mzw)
            ) + B0
BNV = np.vectorize(BNV) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
degree = np.pi/180
NVcharTheta = 54.7356*degree



###########################
# Make linecut(s) and fit #
###########################
name = 'ODMR_Bfield_Stripe1'

# list of line indices (paralel to x-axis) to evaluate in range(0, grid_z.shape[0]). grid_z, see below:
lineList = list(range(9,50))  # use these since here stripe is approx parallel to y-axis
#lineList = [0]  # just evaluate first line

# specify a range of x indices, in which the data shall be used for the fitting. Printed in um units below:
xrange4fit=[24, 54]
#xrange4fit=[0,grid_z.shape[1]]  # default

# fit parameter estimates: x0, z, Mzw, B0, theta, phi
x0_est      = 9.6e-6            # 11e-6 or 9.5e-6 guess from linecutBfield plot
d_est       = 60e-9              # estimated standoff distance
Mzw_est     = -5e-6            # 15e-6 or -10e-6 found empirically
B0_est      = -7.995e-3               # -8e-3 guess from linecutBfield plot
theta_est   = NVcharTheta        # is always this
phi_est     = 270*degree         # tip SL13-17 has this orientation

data = scalarData['odmr:resonanceFrequency0']
err = scalarData['odmr:resonanceFrequency_err0']
unitZ           = 'T'
scaleFactorZ    = 1e-3
prefixZ         = 'm'
#plotrangeZ      = [-10e-3, 10e3]
unitXY          = 'm'
scaleFactorXY   = 1e-6
prefixXY        = 'u'
#plotrangeXY    = [[0e-6,1e-6],[0e-6,1e-6]]
# units: SI, rad
conv = 28e9  # Hz/T, DOI: 10.1038/ncomms7733 and DOI: 10.1103/PhysRevB.85.205203
zerosplitting = 2.87e9 # Hz
# todo: we need this above NV specific? Obtain from magnetic field alignment.

grid_z = np.copy(data)
grid_z_err = np.copy(err)
grid_x = np.copy(grid_x_full)
grid_y = np.copy(grid_y_full)
conversion2Meter = 4.5e-6  # initial data is in V (and falsely multiplied by 1e-6 which is already corrected above with conversion2Volt). Assume conversion 1V=4.5um.
grid_x *= conversion2Meter
grid_y *= conversion2Meter

print('Data used: [{:.2f}{}{} : {:.2f}{}{}]'.format(
        grid_x[xrange4fit[0],0]/scaleFactorXY, prefixXY, unitXY,
        grid_x[xrange4fit[1],0]/scaleFactorXY, prefixXY, unitXY)
    )

paramsEstim = np.array([x0_est, d_est, Mzw_est, B0_est, theta_est, phi_est])
paramsFitFlags = [
        True, # x0
        True, # d
        True, # Mzw
        True, # B0
        False, # theta
        False, # phi
        ]
paramsNames = ('x0', 'd', 'Mz*w', 'B0', 'theta', 'phi')
# set fit parameter bounds:
paramsLowBound = np.array([
        -np.inf, # x0
        10e-9, # d , has issues when set to 0.
        -30e-6, # Mzw
        -np.inf, # B0
        0, # theta
        0*degree, # phi
        ])
paramsUpBound = np.array([
        np.inf, # x0
        1e-6, # d
        30e-6, # Mzw
        np.inf, # B0
        np.pi, # theta
        360*degree, # phi
        ])
paramsBounds = (paramsLowBound, paramsUpBound)

# save the fit results of following linecuts:
d_fitPerLine = np.array([np.NaN for i in range(data.shape[0])])
d_fiterrPerLine = np.array([np.NaN for i in range(data.shape[0])])
Mzw_fitPerLine = np.array([np.NaN for i in range(data.shape[0])])
Mzw_fiterrPerLine = np.array([np.NaN for i in range(data.shape[0])])

#lineList = [0]  # just evaluate first line
doFit = True  # Set to False if the paramsEstim should be plotted. Good to find initial estimates of fit params.
for lineNbr in lineList:
    nameline = name+'_linecut_'+str(lineNbr)
    linecut = grid_z[:,lineNbr]
    linecut_err = grid_z_err[:,lineNbr]
    linecutX = grid_x[:,lineNbr]
    linecutBfield = (linecut-zerosplitting)/conv
    linecutBfield_err = (linecut_err)/conv

    valid = np.logical_not(np.isnan(linecutX) | np.isnan(linecutBfield) | np.isnan(linecutBfield_err)) # find valid data points i.e. no nans
    valid[:xrange4fit[0]] = False
    valid[xrange4fit[1]:] = False
    # maybe: before fitting, convert to units that are on the order of 1, so nm or um and mT ect. -> use normalize by the estimate, afterwards multiply again. Then p0=default=1. See # todo in curvefit.
    # -> maybe this also fixes the problem that bounds on d (very small!) are handled well and sigma which does not work!
    if doFit:
        fitparams, fiterrs = curvefit(BNV,
                                      linecutX[valid],
                                      linecutBfield[valid],
                                      paramsEstim,
                                      paramsFitFlags,
        #                              sigma=linecutBfield_err[valid],
                                      bounds=paramsBounds
                                      )
        d_fitPerLine[lineNbr] = fitparams[paramsNames.index('d')]
        d_fiterrPerLine[lineNbr] = fiterrs[paramsNames.index('d')]
        Mzw_fitPerLine[lineNbr] = fitparams[paramsNames.index('Mz*w')]
        Mzw_fiterrPerLine[lineNbr] = fiterrs[paramsNames.index('Mz*w')]
        # to investigate the angles in degrees:
        for param in ['theta', 'phi']:
            print('{}={:.1f}+/-{:.1f}{}'.format(param, fitparams[paramsNames.index(param)]/degree, fiterrs[paramsNames.index(param)]/degree, u'\u00b0'))
    else:
        fitparams, fiterrs = paramsEstim, np.zeros_like(paramsEstim)
    
    # plot linecut:
    fig = plt.figure(figsize=(8,4.5))
    axes = fig.add_subplot(111)
    axes.errorbar(
            linecutX/scaleFactorXY,
            linecutBfield/scaleFactorZ,
            label='line Nbr {}, y = {:.2f}{}{}'.format(lineNbr, grid_y[0, lineNbr]/scaleFactorXY, prefixXY, unitXY),
            yerr = linecutBfield_err/scaleFactorZ,
            fmt = 'o',
            ecolor = 'red',
            barsabove = True
            )
    denseXarray = np.arange(linecutX[0], linecutX[-1], (linecutX[-1]-linecutX[0])/1000)
    axes.plot(
            denseXarray/scaleFactorXY,
            BNV(denseXarray, *fitparams)/scaleFactorZ,
            linestyle='-',
            color='gray',
            label='Fit:\n{}Data used: [{:.2f}{}{} : {:.2f}{}{}]'.format(
                    ''.join(['{}: {:.1e}+/-{:.1e} {}\n'.format(
                                paramsNames[i], fitparams[i], fiterrs[i],
                                'fix' if not paramsFitFlags[i] else ''
                            ) for i in range(len(fitparams))]),
                    grid_x[xrange4fit[0],0]/scaleFactorXY, prefixXY, unitXY,
                    grid_x[xrange4fit[1],0]/scaleFactorXY, prefixXY, unitXY
                    )
            )
    axes.legend()
    axes.set_title('{}, {}'.format(nameline, foldername))
    axes.set_xlabel('{}{}'.format(prefixXY, unitXY))
    axes.set_ylabel('{}{}'.format(prefixZ, unitZ))
    #axes.set_xlim(plotrangeXY[0, 0]/scaleFactorXY, plotrangeXY[0, 1]/scaleFactorXY)
    #axes.set_ylim(plotrangeZ[0]/scaleFactorZ, plotrangeZ[1]/scaleFactorZ)
    axes.grid(True)
    # save the image:
    fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+nameline)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
    #del fig
    #plt.clf()

# make statistics:
d_mean, d_error = weighted_avg_and_std(d_fitPerLine, d_fiterrPerLine)

# plot histogram:
unitd           = 'm'
scaleFactord    = 1e-9
prefixd         = 'n'
namehist = name+'_d_hist'
valid = np.logical_not(np.isnan(d_fitPerLine)) 
fig = plt.figure()
axes = fig.add_subplot(111)
axes.hist(d_fitPerLine[valid]/scaleFactord, bins=20, label='histogram fitted d values')
axes.axvline(x=d_mean/scaleFactord, linewidth=1, color='r', label='mean d = {:.1f}+/-{:.1f} {}{}'.format(d_mean/scaleFactord, d_error/scaleFactord, prefixd, unitd))
axes.legend()
axes.set_title('{}, {}'.format(namehist, foldername))
axes.set_xlabel('{}{}'.format(prefixd, unitd))
axes.set_ylabel('#')
axes.grid(True)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+namehist)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()

#---
# alternativly the other stripe:
name = 'ODMR_Bfield_Stripe2'
lineList = list(range(9,43))  # list of any ints from range(0, grid_z.shape[0])
xrange4fit=[40, 75]
x0_est      = 11e-6            # 11e-6 or 9.5e-6 guess from linecutBfield plot
d_est       = 60e-9              # estimated standoff distance
Mzw_est     = 8e-6            # 15e-6 or -10e-6 found empirically
B0_est      = -7.995e-3               # -8e-3 guess from linecutBfield plot
theta_est   = NVcharTheta        # is always this
phi_est     = 270*degree         # tip SL13-17 has this orientation

#------------