import h5py
import json
import numpy as np
import matplotlib.pyplot as plt

# in C:\\scratch\\VarT NV scripts\\Data Evaluation 
from fitting import *
from auxRoutines import *

# set plot appearance parameters:
#plt.rc('font', family='arial', size=12)	# change global(!) font for plotting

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


############################################################################
# Magnetic field of a ferromagnetic stripe with out of plane magnetization #
############################################################################
# units: SI
# see DOI: 10.1038/ncomms7733
# the magnetic stripe is along the y-axis, fast axis (trace) of the scan is the (+) x-axis, z-axis is thus out of plane.
# the thickness (in z direction) of the stripe is much smaller than the standoff distance d.
mu0 = 4*np.pi*1e-7
def BX(x, x01, x02, d, I):
    return mu0*I/(2*np.pi)*(d/(d**2+(x-x01)**2)-d/(d**2+(x-x02)**2))
def BZ(x, x01, x02, d, I):
    return -mu0*I/(2*np.pi)*((x-x01)/(d**2+(x-x01)**2)-(x-x02)/(d**2+(x-x02)**2))
def BY(x, x01, x02, d, I):
    return 0
def B(x, x01, x02, d, I):
    return np.array([
            BX(x, x01, x02, d, I),
            BY(x, x01, x02, d, I),
            BZ(x, x01, x02, d, I)
            ])
def NVdirec(theta, phi):
    return np.array([
            np.sin(theta)*np.cos(phi),
            np.sin(theta)*np.sin(phi),
            np.cos(theta)
            ])
# NOTE: the NV axis here is determined relative to the stripe geometry. Theta and Phi have to be transformed to this coordinate system from the tip coordinate system.
def BNV(x, x01, x02, d, I, B0, theta, phi):
    return np.dot(
            NVdirec(theta, phi),
            B(x, x01, x02, d, I)
            ) + B0
BNV = np.vectorize(BNV) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
degree = np.pi/180
NVcharTheta = 54.7356*degree


###################################################################################################################
# Magnetic field of a very narrow (w<<z) and thick (d>>z) ferromagnetic stripe with out of plane magnetization Ms #
###################################################################################################################
# units: SI
# see magnetization_reconstruction 20191030 pdf from Christian and my Mathematica file B field of Mz stripe
# the magnetic stripe is along the y-axis, fast axis (trace) of the scan is the (+) x-axis, z-axis is thus out of plane
#mu0 = 4*np.pi*1e-7
#def BX(x, x0, z, Mzw):
#    return mu0*Mzw*(x-x0)/(2*np.pi*((x-x0)**2+z**2))
#def BZ(x, x0, z, Mzw):
#    return mu0*Mzw*z/(2*np.pi*((x-x0)**2+z**2))
#def BY(x, x0, z, Mzw):
#    return 0
#def B(x, x0, z, Mzw):
#    return np.array([
#            BX(x, x0, z, Mzw),
#            BY(x, x0, z, Mzw),
#            BZ(x, x0, z, Mzw)
#            ])
#def NVdirec(theta, phi):
#    return np.array([
#            np.sin(theta)*np.cos(phi),
#            np.sin(theta)*np.sin(phi),
#            np.cos(theta)
#            ])
## NOTE: the NV axis here is determined relative to the stripe geometry. Theta and Phi have to be transformed to this coordinate system from the tip coordinate system.
#def BNV(x, x0, z, Mzw, B0, theta, phi):
#    return np.dot(
#            NVdirec(theta, phi),
#            B(x, x0, z, Mzw)
#            ) + B0
#BNV = np.vectorize(BNV) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
#degree = np.pi/180
#NVcharTheta = 54.7356*degree


##############################
# Specify where the data is #
#############################
folderpath = r'P:\spin\NV projects\VarT NV setup\Measurement Data Backup'
foldername = '2019-08-09_14-36-58_odmr.seq'
filenameZ = 'scalarData.h5' # z data
filenameXY = 'imageMeta.json' # xy data
filenameVectorData = 'odmr.h5' # z data


################################
# Load z data and set savepath #
################################
file = h5py.File(folderpath+'\\'+foldername+'\\'+filenameZ, 'r')
savepath = folderpath+'\\'+foldername+'_analysis'
scalarData = file['data']
print(scalarData.dtype)


##########################################
# Load curves of each pixel = vectordata #
##########################################
fileVectorData = h5py.File(folderpath+'\\'+foldername+'\\seq0\\eval\\'+filenameVectorData, 'r')
vectorData = fileVectorData['data']
print(vectorData.dtype)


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

def conversionFactorVolt2Meter(temperature):
    """Returns conversion factor for [0,4]V software voltage
    to the real micron distance. T is of Platform.
    """
    return 0.012*temperature+4.9

#conversionVolt2Meter = conversionFactorVolt2Meter(40)
conversionVolt2Meter = 30/4  # NOTE: the conversion factor is crutial as it gives the dimensions for the whole problem, including the stand-off distance.
grid_x_full *= conversionVolt2Meter
grid_y_full *= conversionVolt2Meter

def getxyIndx(pos):
    """return (idxX, idxY) index that is closest to the given position (x, y) in SI units"""
    idxX = (np.abs(grid_x_full[:,0] - pos[0])).argmin()
    idxY = (np.abs(grid_y_full[0,:] - pos[1])).argmin()
    return (idxX, idxY)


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
plotrangeZ      = [2.87e9, 2.96e9]
unitXY          = 'm'
scaleFactorXY   = 1e-6
prefixXY        = 'u'
#plotrangeXY    = np.array([[0e-6,1e-6],[0e-6,1e-6]])

# maybe: clean data from nan: https://stackoverflow.com/questions/37754948/how-to-get-the-indices-list-of-all-nan-value-in-numpy-array
# -> or do we even need to do that? I think with the line/column structure this is not possible. The fit routine below for lines/columns takes the nans out anyway.

grid_z = np.copy(data)  # make a real copy
grid_x = np.copy(grid_x_full)
grid_y = np.copy(grid_y_full)
# or shift lines to compensate open loop errors {code worked with grid_x_full, grid_y_full = np.meshgrid(np.linspace(center[1]-... above}:
#next two lines are for testing:
    #data = np.array([[(i*j if i-20<j*2 else i*j*2) for i in range(120)] for j in range(20)])
    #shifts = np.array([-3*i-5 for i in range(data.shape[0])])
# shifts = np.array([0*i for i in range(data.shape[0])]) # positive shift values shift the line up, negative shift it down.
## for 2019-06-20_17-43-15_odmr.seq:
#manualshifts = [0, 7, -1, 6, -2, 6, -5]
#shifts = np.array(manualshifts+[0 for i in range(data.shape[0]-len(manualshifts))])  # fill up all non-specified lines
#
#minshift = shifts.min()
#maxshift = shifts.max()
#grid_z = np.zeros((data.shape[0], data.shape[1]-(abs(-minshift+maxshift))-1))  # trim the arrays to the valide size
#grid_x = np.zeros((data.shape[0], data.shape[1]-(abs(-minshift+maxshift))-1))
#grid_y = np.zeros((data.shape[0], data.shape[1]-(abs(-minshift+maxshift))-1))
#for lineNbr in range(grid_z.shape[0]):
#    grid_z[lineNbr] = data[lineNbr, -shifts[lineNbr]+maxshift:-(shifts[lineNbr]-minshift)-1]
#    grid_x[lineNbr] = grid_x_full[0, -shifts[0]+maxshift:-(shifts[0]-minshift)-1]  # create fake xy coordinates from first line and column
#    grid_y[lineNbr] = grid_y_full[lineNbr, -shifts[lineNbr]+maxshift:-(shifts[lineNbr]-minshift)-1]
#    # todo: also manipulate all the other data sets (at least the fit errors)?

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
        #vmin = plotrangeZ[0]/scaleFactorZ,
        #vmax = plotrangeZ[1]/scaleFactorZ,
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)

# convert to magnetic field (centered around 0), assuming the magnet was aligned:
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
plotrangeZ      = [-50e-6, 50e-6]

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
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)



###########################
# Make linecut(s) and fit #
###########################
name = 'ODMR_Bfield'

# list of line indices (paralel to x-axis) to evaluate in range(0, grid_z.shape[0]). grid_z, see below:
lineList = list(range(9,50))  # use these since here stripe is approx parallel to y-axis
#lineList = [0]  # just evaluate first line

# specify a range of x indices, in which the data shall be used for the fitting. Printed in um units below:
xrange4fit=[24, 54]
#xrange4fit=[0,grid_z.shape[1]]  # default

# fit parameter estimates:
x01_est     = 12.3e-6
x02_est     = 14e-6
d_est       = 55e-9
I_est       = 1300e-6             # 1300e-6
B0_est      = 1.45e-3             # 1.45e-3
theta_est   = NVcharTheta        # is always this
phi_est     = 0*degree           # is either 0*degreee or 90*degreee or 180*degreee or 270*degreee (since Jan mounts them so, see OneNote notes)

data = scalarData['odmr:resonanceFrequency0']
err = scalarData['odmr:resonanceFrequency_err0']
unitZ           = 'T'
scaleFactorZ    = 1e-3
prefixZ         = 'm'
#plotrangeZ      = [-10e-3, 10e3]
unitXY          = 'm'
scaleFactorXY   = 1e-6
prefixXY        = 'u'
#plotrangeXY    = np.array([[0e-6,1e-6],[0e-6,1e-6]])
# units: SI, rad
conv = 28e9  # Hz/T, DOI: 10.1038/ncomms7733 and DOI: 10.1103/PhysRevB.85.205203
zerosplitting = 2.87e9 # Hz, ATTENTION: due to 100MHz IQ mixing, this is actually 2.77e9 sometimes!
# todo: we need this above NV specific? Obtain from magnetic field alignment.

grid_z = np.copy(data)
grid_z_err = np.copy(err)
grid_x = np.copy(grid_x_full)
grid_y = np.copy(grid_y_full)

print('Data used: [{:.2f}{}{} : {:.2f}{}{}]'.format(
        grid_x[xrange4fit[0],0]/scaleFactorXY, prefixXY, unitXY,
        grid_x[xrange4fit[1],0]/scaleFactorXY, prefixXY, unitXY)
    )

paramsEstim = np.array([x01_est, x02_est, d_est, I_est, B0_est, theta_est, phi_est])
paramsFitFlags = [
        True, # x01
        True, # x02
        True, # d
        True, # I
        True, # B0
        False, # theta
        False, # phi
        ]
paramsNames = ('x01', 'x02', 'd', 'I', 'B0', 'theta', 'phi')
# set fit parameter bounds:
paramsLowBound = np.array([
        -np.inf, # x01
        -np.inf, # x02
        -np.inf, # d
        -np.inf, # I
        -np.inf, # B0
        0, # theta
        -10*degree, # phi
        ])
paramsUpBound = np.array([
        np.inf, # x01
        np.inf, # x02
        np.inf, # d
        np.inf, # I
        np.inf, # B0
        np.pi, # theta
        100*degree, # phi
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
    #fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+nameline)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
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
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+namehist)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()



#############################################
# Plot section and make histogram of z data #
#############################################
name = 'ODMR_ResF0_sec_histo'
unitZ           = 'Hz'
scaleFactorZ    = 1e6
prefixZ         = 'M'
unitXY          = 'm'
scaleFactorXY   = 1e-6
prefixXY        = 'u'

# cut to section in x,y,z:
secZRange = np.array([2.0e9, 3.5e9])  # set beyond real range to take all z data.
secPosRange = np.array((  # (xstart, ystart) ; (xend, yend)
        (0e-6, 0e-6),
        (1e-6, 1e-6)
        ))
idxRange = np.array((
        getxyIndx(secPosRange[0]),
        getxyIndx(secPosRange[1])
        ))
# alternatively, specify the row and colum index directly. x is row, y is column in ploted image:
#idxRange = np.array(((5, 5), (15, 15)))  # (xstart, ystart) ; (xend, yend)
temp = data[idxRange[0, 0]:idxRange[1, 0], idxRange[0, 1]:idxRange[1, 1]].copy()
temp = np.nan_to_num(temp)
tempnans = np.full_like(temp, np.nan)
grid_z_sec = np.where(secZRange[0] < temp, temp, tempnans)
grid_z_sec = np.where(temp < secZRange[1], grid_z_sec, tempnans)
grid_zErr_sec = err[idxRange[0, 0]:idxRange[1, 0], idxRange[0, 1]:idxRange[1, 1]].copy()
grid_x_sec = grid_x_full[idxRange[0, 0]:idxRange[1, 0], idxRange[0, 1]:idxRange[1, 1]].copy()
grid_y_sec = grid_y_full[idxRange[0, 0]:idxRange[1, 0], idxRange[0, 1]:idxRange[1, 1]].copy()

# plot image:
fig = plt.figure()
ax  = fig.add_subplot(111)
ax.set_title('{}, {}'.format(name, foldername))
ax.set_xlabel('x [{}{}]'.format(prefixXY, unitXY))
ax.set_ylabel('y [{}{}]'.format(prefixXY, unitXY))
ax.set_aspect('equal')    # "scaling ratio" 1:1 to represent reality
cp = ax.pcolormesh(
        grid_x_sec/scaleFactorXY,
        grid_y_sec/scaleFactorXY,
        grid_z_sec/scaleFactorZ,
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name+'_area')), format='png', dpi=300, bbox_inches='tight', pad_inches=0)

# make statistics (only with f0 and f0err not nan data):
f0array = grid_z_sec.flatten()  # this starts at xmin,ymin and first goes to xmin,ymax and then from bottom to top row after row.
f0Errarray = grid_zErr_sec.flatten()
valid = np.logical_and(np.logical_not(np.isnan(f0array)), np.logical_not(np.isnan(f0Errarray)))
f0array = f0array[valid]
f0Errarray = f0Errarray[valid]
f0_mean, f0_mean_err = weighted_avg_and_std(f0array, f0Errarray)
f0err_mean = f0Errarray.mean()

binNbr = min(60, int(f0array.size/10))

hist, bin_edges = np.histogram(f0array, bins=binNbr) # see also 'auto' option for bin determining.
bins = (bin_edges[1:] + bin_edges[:-1]) / 2 # use the center of each bin as x value for the hist as y value.

def Gauss(x, x0, sigma, A):
    return A*np.exp( -(x-x0)**2/(2*sigma**2) )
Gauss = np.vectorize(Gauss) # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)

# fit parameter estimates:
x0_est = f0_mean
sigma_est = f0err_mean
A_est = hist.max()
paramsEstim = np.array([x0_est, sigma_est, A_est])
paramsFitFlags = [
        True, # x0
        True, # sigma
        True, # A
        ]
paramsNames = ('x0', 'sigma', 'A')
# set fit parameter bounds:
paramsLowBound = np.array([
        0, # x0
        0, # sigma
        0, # A
        ])
paramsUpBound = np.array([
        np.inf, # x0
        np.inf, # sigma
        np.inf, # A
        ])
paramsBounds = (paramsLowBound, paramsUpBound)
fitparams, fiterrs = curvefit(Gauss,
                              bins,
                              hist,
                              paramsEstim,
                              paramsFitFlags,
                              bounds=paramsBounds
                              )

# plot histogram:
fig = plt.figure()
axes = fig.add_subplot(111)
axes.hist(f0array/scaleFactorZ, bins=binNbr, label='histogram f0: x,y =\n {}{}{}\n z = {} {}{}'.format(secPosRange/scaleFactorXY, prefixXY, unitXY, secZRange/scaleFactorZ, prefixZ, unitZ))
axes.axvline(x=f0_mean/scaleFactorZ, linewidth=1, color='r', label='mean f0 = {:.2f} {}{}, mean f0err = {:.3f} {}{}'.format(f0_mean/scaleFactorZ, prefixZ, unitZ, f0err_mean/scaleFactorZ, prefixZ, unitZ))

# axes.plot(bins/scaleFactorZ, hist)
axes.plot(bins/scaleFactorZ,
          Gauss(bins, *fitparams),
          label='Gauss-Fit: sigma = {:.3f} +/- {:.3f} {}{}'.format(fitparams[paramsNames.index('sigma')]/scaleFactorZ, fiterrs[paramsNames.index('sigma')]/scaleFactorZ, prefixZ, unitZ)
          )

axes.legend()
axes.set_title('{}, {}'.format(name, foldername))
axes.set_xlabel('{}{}'.format(prefixZ, unitZ))
axes.set_ylabel('#')
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()



##########################################
# Plot curves of each pixel = vectordata #
##########################################
odmrdataFrequ = vectorData['frequency']
odmrdataContr = vectorData['contrast']
odmrdataSig = vectorData['sig']
print(odmrdataFrequ.shape)
name = 'vectorData_ODMR_sig'

# plot odmr sig for pixel:
unitX           = 'Hz'
scaleFactorX    = 1e9
prefixX         = 'G'
#plotrangeX      = [2.64e9, 2.65e9]
unitY          = 'cts'
scaleFactorY   = 1e3
prefixY        = 'k'
#plotrangeY    = [0, 100e3]

# eigther hand over a list of positions of which the odmr curves are plotted:
#posList = np.array([
#        (2.544e-6, 0.7222e-6),
#        (2.481e-6, 0.8647e-6),
#        ])
#idxList = [getxyIndx(pos) for pos in posList] # list of pixels to plot. First index is to select x index. E.g. [(20, 13)]

# or hand over one index around which odmr curves are plotted:
idxCenter = (51, 47)
idxRange = 4
idxList = [(idxCenter[0], idxCenter[1]+i) for i in range(-idxRange, idxRange)]
#idxList = [(idxCenter[0]+i, idxCenter[1]) for i in range(-idxRange, idxRange)]

fig = plt.figure(figsize=(8,4.5))
axes = fig.add_subplot(111)
idxNbr = len(idxList)
plotincr = 1/idxNbr
for i, xyidx in enumerate(idxList):
    pixelFrequ = odmrdataFrequ[xyidx]
    pixelSig = odmrdataSig[xyidx]
    pixelContr = odmrdataContr[xyidx]
    namecurve = 'odmr @ x,y=({:.2f}, {:.2f}){}{} {}'.format(
                        grid_x_full[xyidx]/scaleFactorXY, grid_y_full[xyidx]/scaleFactorXY,
                        prefixXY, unitXY, xyidx
                        )
    axes.plot(
            pixelFrequ/scaleFactorX,
            pixelSig/scaleFactorY,
            label=namecurve,
            linewidth= 5 - abs(0.5 - plotincr*i)*8,
            color= [1.0 - 4*(plotincr*i - 0.5)**2,
                    (plotincr*i)**3,
                    (1 - plotincr*i)**3],
            #linestyle=(0, (3+plotincr*i/3., 1)),  # For example, (0, (3, 10, 1, 15)) means (3pt line, 10pt space, 1pt line, 15pt space) with no offset.
            zorder = 2 + idxNbr*(1 - 2*abs(plotincr*i - 0.5)),
            )
axes.legend()
axes.set_title('{}, {}'.format(name, foldername))
axes.set_xlabel('{}{}'.format(prefixX, unitX))
axes.set_ylabel('{}{}'.format(prefixY, unitY))
#axes.set_xlim(plotrangeX[0]/scaleFactorX, plotrangeX[1]/scaleFactorX)
#axes.set_ylim(plotrangeY[0]/scaleFactorY, plotrangeY[1]/scaleFactorY)
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()


























#########################
# Testing fit-function #
#########################
xtest = np.arange(13, 19, 0.004)
ytest = BNV(xtest, 15.5, 16.8, 0.05, 1, 0, NVcharTheta, 90*degree)
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        xtest,
        ytest,
        linestyle='-',
        color='green')
axes.set_title('test')
axes.grid(True)
# reproduce literature: does not work exactly with my functions since they have no zero field splitting and confuse the two peaks and they add a constant E in a sqrt(B**2+E**2) way
xtest = np.arange(-1, 3, 0.001)
ytest = np.abs(BNV(xtest, 0, 1.5, 0.123, 5, 0, 62*degree, -25*degree))
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        xtest,
        ytest,
        linestyle='-',
        color='green')
axes.set_title('ND75c Fig. S4')
axes.grid(True)
xtest = np.arange(-1, 1.5, 0.001)
ytest = np.abs(BNV(xtest, 0, 1, 0.118, 4, 0, 87*degree, 23*degree))
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        xtest,
        ytest,
        linestyle='-',
        color='green')
axes.set_title('ND79c Fig. S4')
axes.grid(True)
xtest = np.arange(-3, 3, 0.001)
ytest = BNV(xtest, -0.7, 0.7, 0.086, 4, 0, NVcharTheta, 98*degree)
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        xtest,
        ytest,
        linestyle='-',
        color='green')
axes.set_title('Martin 2018-11-27_13-00-05_odmr.seq')
axes.grid(True)
xtest = np.arange(-1, 3, 0.001)
ytest = np.abs(BNV(xtest, 0, 1, 0.055, 4, 0, 84*degree, 8*degree))
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        xtest,
        ytest,
        linestyle='-',
        color='green')
axes.set_title('PHYS. REV. APPLIED 4, 014003 (2015) FIG 2')
axes.grid(True)
























############
# Contrast #
############
data = scalarData['odmr:contrast0']
print(data.shape)
name = 'ODMR_contr'
unitZ           = 'contrast'
scaleFactorZ    = 1e0
prefixZ         = ''
plotrangeZ      = [0, 0.3]

# plot image:
grid_z = np.copy(data)
fig = plt.figure()
ax  = fig.add_subplot(111)
ax.set_title('{}, {}'.format(name, foldername))
ax.set_xlabel('{}{}'.format(prefixXY, unitXY))
ax.set_ylabel('{}{}'.format(prefixXY, unitXY))
ax.set_aspect('equal')    # "scaling ratio" 1:1 to represent reality
#ax.set_xlim( plotrangeXY[0, 0], plotrangeXY[0, 1] )
#ax.set_ylim( plotrangeXY[1, 0], plotrangeXY[1, 1] )
#ax.invert_xaxis() # to represent reality
cp = ax.pcolormesh(
        grid_x/scaleFactorXY,
        grid_y/scaleFactorXY,
        grid_z/scaleFactorZ,
        vmin = plotrangeZ[0],
        vmax = plotrangeZ[1],
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)

# plot linecut:
name = name+'_linecut'
grid_z = np.copy(data)
lineNbr = 0
linecut = grid_z[lineNbr]
lineX = grid_x[lineNbr]
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        lineX/scaleFactorXY,
        linecut/scaleFactorZ,
        label='line Nbr {}, y = {}'.format(lineNbr, 0),
   )
axes.legend()
axes.set_title('{}, {}'.format(name, foldername))
axes.set_xlabel('{}{}'.format(prefixXY, unitXY))
axes.set_ylabel('{}{}'.format(prefixZ, unitZ))
#axes.set_xlim(plotrangeXY[0, 0], plotrangeXY[0, 1])
axes.set_ylim(plotrangeZ[0], plotrangeZ[1])
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()



################
# PL intensity #
################
data = scalarData['luminescence:intensity']
print(data.shape)
name = 'ODMR_intens'
unitZ           = 'cts/s'
scaleFactorZ    = 1e3
prefixZ         = 'k'
#plotrangeZ      = 

# plot image:
grid_z = np.copy(data)
fig = plt.figure()
ax  = fig.add_subplot(111)
ax.set_title('{}, {}'.format(name, foldername))
ax.set_xlabel('{}{}'.format(prefixXY, unitXY))
ax.set_ylabel('{}{}'.format(prefixXY, unitXY))
ax.set_aspect('equal')    # "scaling ratio" 1:1 to represent reality
#ax.set_xlim( plotrangeXY[0, 0], plotrangeXY[0, 1] )
#ax.set_ylim( plotrangeXY[1, 0], plotrangeXY[1, 1] )
#ax.invert_xaxis() # to represent reality
cp = ax.pcolormesh(
        grid_x/scaleFactorXY,
        grid_y/scaleFactorXY,
        grid_z/scaleFactorZ,
        #vmin = plotrangeZ[0],
        #vmax = plotrangeZ[1],
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)

# plot linecut:
name = name+'_linecut'
grid_z = np.copy(data)
lineNbr = 0
linecut = grid_z[lineNbr]
lineX = grid_x[lineNbr]
fig = plt.figure()
axes = fig.add_subplot(111)
axes.plot(
        lineX/scaleFactorXY,
        linecut/scaleFactorZ,
        label='line Nbr {}, y = {}'.format(lineNbr, 0),
   )
axes.legend()
axes.set_title('{}, {}'.format(name, foldername))
axes.set_xlabel('{}{}'.format(prefixXY, unitXY))
axes.set_ylabel('{}{}'.format(prefixZ, unitZ))
#axes.set_xlim(plotrangeXY[0, 0], plotrangeXY[0, 1])
#axes.set_ylim(plotrangeZ[0], plotrangeZ[1])
axes.grid(True)
# save the image:
#fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)
#del fig
#plt.clf()















# the ODMR spectra can be found here:
#vectorData = h5py.File(r'P:\spin\Pol\2018-03-24_13-11-35_odmr.seq\seq0\eval\odmr.h5', 'r')['data']
#vectorData['contrast']
