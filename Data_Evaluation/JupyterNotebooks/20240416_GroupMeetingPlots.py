# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.15.2
#   kernelspec:
#     display_name: dataEval
#     language: python
#     name: python3
# ---

# %%
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append('..') # look for modules in parent directory

import plotting as plot
from load_exp import Experiment, Image
from reconstruction import bnv, b_xyz
from analysis import *

# %matplotlib widget

# %% [markdown]
# ## Definition of new colormap "vartma"

# %%
# Define the start and end colors
from matplotlib.colors import LinearSegmentedColormap
start_color = (179/255, 0/255, 134/255)
lower = (207/255, 54/255, 140/255)  # RGB values normalized to [0, 1]
middle = (0, 0, 0)
upper = (13/255, 144/255, 224/255)
end_color = (0/255, 136/255, 204/255)

# Create a custom colormap
vartma = LinearSegmentedColormap.from_list('custom_colormap', [(0, start_color),(0.15, lower), (0.5, middle), (0.85, upper), (1, end_color)], N=255)

# Create a colorbar to visualize the colormap
gradient = np.linspace(0, 1, 256).reshape(1, -1)
gradient = np.vstack((gradient, gradient))

fig, ax = plt.subplots(figsize=(6, 1))
ax.set_xticks([])
ax.set_yticks([])
ax.imshow(gradient, aspect='auto', cmap=vartma)

plt.show()

# %% [markdown]
# ## Experiment Details
# 1. Fill in details about sample, temperature and measurement. 
# These will be used for sorting and organizing the output and naming the plots

# %%
SPIN = os.path.join('P:', 'spin', 'Sebastian', 'PhD')
DATA_PATH = os.path.join('setup', 'data', 'MagnetometryScans')
# DATA_PATH = os.path.join('setup', 'data', 'CCMX_data') #CCMX data
# DATA_PATH = os.path.join('setup', 'data', 'PulseExperiments')
# DATA_PATH = os.path.join('setup', 'data', 'QSM_data') #QSM data
SAVE_DIR = os.path.join('documents', 'plotted_data')

# FILL IN:
sample_name = "BFO(001)"
contact = "IpekEfe"
Temp = "300K"
resonance = "f-"
measurement = '2023-11-11_17-02-06_odmr.seq'
# measurement = os.path.join('2023-11-20', 'odmr_hardware', '2023-11-20-11-31-31-odmr_hardware') #QSM data
path = os.path.join(SPIN, DATA_PATH, measurement)

save_name = [measurement+'_'+sample_name+'-'+Temp+'', os.path.join(sample_name+'_'+contact, measurement)]

# %% [markdown]
# 2. Import the experiment using the respective classes for data loading and analysis

# %%
exp = Experiment(path)
print('\nImage size (V): ', [z*1e6 for z in exp.image_size], '\nImage center (V): ', [y*1e6 for y in exp.image_center])
a = Analysis(exp)

# %% [markdown]
# Quick plotting for visualization

# %%
plot.plot_fraw(measurement, a.data['odmr:resonanceFrequency0'], lines=a.get_lines())

# %% [markdown]
# - OPTIONAL: select a region to crop the scan, if needed.

# %%
# a.crop_scan(0, 1, 115)

# %% [markdown]
# - Full refit of data, in case it is needed

# %%
# a.full_refit()

# %% [markdown]
# - fine-tuning new fit in case of missing pixels

# %%
# fails = a.get_fails(a.data['odmr:resonanceFrequency0'])
# fails = a.get_fails(a.newFit['odmr:resonanceFrequency0'])
# guesses = a.guess(0, 0)
# miss = a.mean_neighbors(fails[0], a.data['odmr:resonanceFrequency0'])
# a.data['odmr:resonanceFrequency0'][fails[0]] = miss
# for i in range(len(fails)):
#     print(fails[i], guesses[fails[i]])
#     a.newFit['odmr:resonanceFrequency0'][fails[i]] = guesses[fails[i]][1]

# %%
# plot.quick_plot(measurement, a.newFit['odmr:resonanceFrequency0'], extent=a.extent, cmap='inferno')

# %% [markdown]
# 3. Set the temperature to scale xy position correctly (m)

# %%
a.set_temp(300)
a.extent_interpolation()
print(a.extent)

# %% [markdown]
# 4. Save / load refitted data

# %%
# a.set_save(True)
# a.save_refit(1)

# %%
print('Opening refitted data')
refit = Experiment(path, True)
print('\nImage size (um): ', [z*1e6 for z in refit.image_size], '\nImage center (um): ', [y*1e6 for y in refit.image_center])
print('\nData shape: ', refit.exp_data.shape, '/ (x dim, y dim, ODMR spectrum)')
b = Analysis(refit)

# %%
# b.crop_scan(1, 1, 132)

# %%
# plot.quick_plot(measurement, b.newFit['odmr:resonanceFrequency0'], extent=b.extent, cmap='inferno')

# %% [markdown]
# #### $B_{NV}$ plot

# %%
bnv(b, ret=False)

# %%
fig = plt.figure(facecolor=None)
ax = fig.add_axes([0.1, 0.2, 0.7, 0.7])
im = ax.imshow((b.bnv).T*1e6, cmap='inferno', origin='upper', extent=b.extent, interpolation=None)#, vmin=-20, vmax=20)
le, bo, wi, he = im.axes.get_position().bounds
width = 0.07 * wi
# cax = fig.add_axes([le + wi + 0.01, bo, width, he])
cax = fig.add_axes([le, bo-0.06, wi, width])
# add_colorbar(im, label='$B_{NV}$ ($\mu$T)')

cbar = plt.colorbar(im, cax, orientation='horizontal')
cbar.set_label('$B_{NV}$ ($\mu$T)')
cbar.outline.set_linewidth(0)
cbar.ax.tick_params(axis='x', direction='in', color='white')

ax.hlines(13.2e-6, 3.2e-6, 3.3e-6, color='white', linestyles='solid', linewidth=3)
# ax.vlines(-16.8e-6, 0, -2e-6, color='white', linestyles='solid', linewidth=3)
ax.text(3.2e-6, 13.22e-6, '$100\,$nm', color='white', fontdict={'size': 13})
# ax.text(11.7, 12.3, 'ErMnO$_3$', color='white', fontdict={'style': 'italic'})
ax.set_axis_off()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'bnv_'+save_name[0], dir_name=save_name[1])


# %% [markdown]
# #### PL plot
# Includes luminescence intensity normalization to [0, 1]

# %%
def f_map(data):
    """Map the data to the range [0, 1]"""
    scaled = np.zeros(data.shape)
    min = np.min(data)
    max = np.max(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            scaled[i, j] = (data[i, j] - min) / (max - min)
    return scaled


# %%
pl = f_map(a.data['luminescence:intensity'])

# %%
fig = plt.figure(facecolor=None)
ax = fig.add_axes([0.1, 0.2, 0.7, 0.7])
im = ax.imshow(pl.T, cmap='viridis', origin='lower', extent=a.extent, interpolation=None)
im.norm.autoscale([0, 1])
le, bo, wi, he = im.axes.get_position().bounds
width = 0.07 * wi
# cax = fig.add_axes([le + wi + 0.01, bo, width, he])
cax = fig.add_axes([le, bo-0.06, wi, width])
# add_colorbar(im, label='$B_{NV}$ ($\mu$T)')

cbar = plt.colorbar(im, cax, orientation='horizontal')
cbar.set_label('$PL$ (a.u.)')
cbar.outline.set_linewidth(0)
cbar.ax.tick_params(axis='x', direction='in', color='white')

ax.hlines(18e-6, 10e-6, 12e-6, color='white', linestyles='solid', linewidth=3)
# ax.vlines(-16.8e-6, 0, -2e-6, color='white', linestyles='solid', linewidth=3)
# ax.text(-1797.85e-6, -402.55e-6, '$200\,$nm', color='white', fontdict={'size': 13})
# ax.text(11.7, 12.3, 'ErMnO$_3$', color='white', fontdict={'style': 'italic'})
ax.set_axis_off()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'pl_'+save_name[0], dir_name=save_name[1])

# %% [markdown]
# #### AFM plot
# includes mean-plane substraction

# %%

afm = a.data['heightcontrolafm:height']
# Fit a plane to the AFM data
x = np.arange(afm.shape[1])
y = np.arange(afm.shape[0])
X, Y = np.meshgrid(x, y)
A = np.column_stack((X.flatten(), Y.flatten(), np.ones_like(X.flatten())))
B = afm.flatten()
coefficients, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
plane = np.dot(A, coefficients).reshape(afm.shape)

# Subtract the fitted plane from the AFM data
afm_subtracted = afm - plane

fig = plt.figure(facecolor=None)
ax = fig.add_axes([0.1, 0.2, 0.7, 0.7])
im = ax.imshow(afm_subtracted.T, cmap='afmhot', origin='lower', extent=a.extent, interpolation=None, vmin=-1.7e-7, vmax=1.7e-7)
le, bo, wi, he = im.axes.get_position().bounds
width = 0.07 * wi
# cax = fig.add_axes([le + wi + 0.01, bo, width, he])
cax = fig.add_axes([le, bo-0.06, wi, width])
# add_colorbar(im, label='$B_{NV}$ ($\mu$T)')

cbar = plt.colorbar(im, cax, orientation='horizontal')
cbar.set_label('$PL$ (a.u.)')
cbar.outline.set_linewidth(0)
cbar.ax.tick_params(axis='x', direction='in', color='white')

ax.hlines(18e-6, 10e-6, 12e-6, color='white', linestyles='solid', linewidth=3)
# ax.vlines(-16.8e-6, 0, -2e-6, color='white', linestyles='solid', linewidth=3)
# ax.text(-1797.85e-6, -402.55e-6, '$200\,$nm', color='white', fontdict={'size': 13})
# ax.text(11.7, 12.3, 'ErMnO$_3$', color='white', fontdict={'style': 'italic'})
ax.set_axis_off()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'afm_'+save_name[0], dir_name=save_name[1])

# %%
# plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'bnv_2023-11-20-11-31-31-odmr_hardware_BFO-300K', dir_name=os.path.join(sample_name+'_'+contact, '2023-11-20-11-31-31-odmr_hardware'))


# %% [markdown]
# #### $B_{z}$ plot

# %%
phi_nv = 90
theta_nv = 54.75
bxyz = b_xyz(b, theta_nv, phi_nv)
plot.quick_plot(measurement, bxyz[:, :, 2]*1e6, extent=b.extent, cmap=vartma, vmin=-170, vmax=170)

# %%
plt.close()

# %%
fig = plt.figure(facecolor=None)
ax = fig.add_axes([0.1, 0.2, 0.7, 0.7])
im = ax.imshow((bxyz[:, :, 2]).T*1e6, cmap=vartma, origin='upper', extent=b.extent, interpolation=None, vmin=-180, vmax=180)
le, bo, wi, he = im.axes.get_position().bounds
width = 0.07 * wi
# cax = fig.add_axes([le + wi + 0.01, bo, width, he])
cax = fig.add_axes([le, bo-0.06, wi, width])
# add_colorbar(im, label='$B_{NV}$ ($\mu$T)')

cbar = plt.colorbar(im, cax, orientation='horizontal')
cbar.set_label('$B_{z}$ ($\mu$T)')
cbar.outline.set_linewidth(0)
cbar.ax.tick_params(axis='x', direction='in', color='white')

ax.hlines(5.6e-6, 2.5e-6, 3.5e-6, color='white', linestyles='solid', linewidth=3)
# ax.vlines(-16.8e-6, 0, -2e-6, color='white', linestyles='solid', linewidth=3)
# ax.text(-1797.85e-6, -402.55e-6, '$200\,$nm', color='white', fontdict={'size': 13})
# ax.text(11.7, 12.3, 'ErMnO$_3$', color='white', fontdict={'style': 'italic'})
ax.set_axis_off()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'bz_'+save_name[0], dir_name=save_name[1])

# %%
