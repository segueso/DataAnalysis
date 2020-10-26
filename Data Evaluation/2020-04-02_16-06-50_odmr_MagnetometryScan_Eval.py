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
foldername = '2020-04-02_16-06-50_odmr.seq'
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
        #vmin = plotrangeZ[0]/scaleFactorZ,
        #vmax = plotrangeZ[1]/scaleFactorZ,
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)

# manually undo hyperfine shift due to tracking error:
pixellist = [[32, i] for i in range(61)] + \
            [[37, i] for i in range(11)] + \
            [[52, i] for i in range(105)] + \
            [[62, i] for i in range(111)] + \
            [[66, i] for i in range(32)] + \
            [[102, i] for i in range(145)]
shiftlist = [-1.5025e6*2 for i in range(61)] + \
            [+1.5025e6*2 for i in range(11)] + \
            [-1.5025e6*2 for i in range(105)] + \
            [-1.5025e6*2 for i in range(111)] + \
            [+1.5025e6*2 for i in range(32)] + \
            [-1.5025e6*2 for i in range(145)]
grid_z_mod = np.copy(data)
for i in range(len(pixellist)):
    grid_z_mod[pixellist[i][0],pixellist[i][1]] += shiftlist[i]

# plot image again:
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
        grid_z_mod/scaleFactorZ,
        vmin = plotrangeZ[0]/scaleFactorZ,
        vmax = plotrangeZ[1]/scaleFactorZ,
        cmap=None
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)

# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)

# from Inkscape matching of this scan to the next ones (see ErMnO3_35K_0p1Tfieldcooled.png in savepath) I find the following stretching:
# first crop to valid region:
grid_x_stretched = np.copy(grid_x_full)
grid_y_stretched = np.copy(grid_y_full)
cropXLim = getxyIndx((3.5, 0.6))[0]
grid_x_stretched = grid_x_stretched[:cropXLim]
grid_y_stretched = grid_y_stretched[:cropXLim]

stretchingfactorX = 2.1
grid_x_stretched *= stretchingfactorX

# also convert to magnetic field, assuming the magnet was aligned (which it was not):
Hz2TconvFac = 28.025e9
grid_z_mod_conv = np.copy(data)
grid_z_mod_conv = grid_z_mod_conv[:cropXLim]
for i in range(len(pixellist)):
    grid_z_mod_conv[pixellist[i][0],pixellist[i][1]] += shiftlist[i]
valid = np.logical_not(np.isnan(grid_z_mod_conv)) # find valid data points i.e. no nans
averageZ = np.average(grid_z_mod_conv[valid])
grid_z_mod_conv -= averageZ
grid_z_mod_conv /= Hz2TconvFac # 28.025e9 Hz/T

name = 'ODMR_ResF0_stretched_converted'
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
        grid_x_stretched/scaleFactorXY,
        grid_y_stretched/scaleFactorXY,
        grid_z_mod_conv/scaleFactorZ,
        vmin = plotrangeZ[0]/scaleFactorZ,
        vmax = plotrangeZ[1]/scaleFactorZ,
        cmap='magma'
        )
cbar = fig.colorbar(cp)
cbar.set_label('{}{}'.format(prefixZ, unitZ), rotation=90)
# save the image:
fig.savefig(ensure_dir('{}.png'.format(savepath+'\\'+name)), format='png', dpi=300, bbox_inches='tight', pad_inches=0)