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

# %% [markdown]
# # Data Analysis of $\text{ErMnO}_3$ scans
#
# $B$ vs $T$ curve
#
# Sebastián Guerrero Soriano,
# March 2025  
#
# Version: v = 2 $\rightarrow$ averaged linecuts

# %% [markdown]
# ---
# ### **Import Packages & Preparation**

# %%
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

pwd = os.path.split(os.path.split(os.getcwd())[0])[0]
sys.path.append(pwd) # look for modules in parent directory

import plotting as plot
from load_exp import Experiment, Image
from linecuts import Rect, LinecutTool
from reconstruction import bnv, b_xyz
from analysis import *

# %matplotlib widget

# %% [markdown]
# Relevant experiments:

# %%
# v2: suitable ROI
exp_dict_v2 = {
    # '8.29': '2024-07-08_15-35-19_odmr.seq',
    '8.96': '2024-02-26_10-50-21_odmr.seq',
    '9.02': '2024-02-24_15-00-11_odmr.seq',
    '21.42': '2024-03-08_17-53-35_odmr.seq',
    '31.89': '2024-03-02_17-26-02_odmr.seq',
    '31.94': '2024-03-05_09-34-11_odmr.seq', 
    '40.60': '2024-03-14_11-48-32_odmr.seq',
    '40.69': '2024-03-16_14-06-46_odmr.seq',
    '50.24': '2024-02-17_12-04-03_odmr.seq',
    '59.75': '2024-02-08_18-33-48_odmr.seq',
}

T_data_v2 = exp_dict_v2.keys()
T_data_v2 = [float(T) for T in T_data_v2]

# %% [markdown]
# Directories for data upload & saving:  
# ``P:\spin\Sebastian\PhD\documents\plotted_data\ErMnO3_MarcelaGiraldo\BmaxVsT``

# %%
SPIN = os.path.join('P:', 'spin', 'Sebastian', 'PhD')
DATA_PATH = os.path.join('setup', 'data', 'MagnetometryScans')
SAVE_DIR = os.path.join('documents', 'plotted_data', 'ErMnO3_MarcelaGiraldo', 'BmaxVsT')

# %%
exps_v2 = []
refits_v2 = []

for e in exp_dict_v2:
    meas = exp_dict_v2[e]
    path = os.path.join(SPIN, DATA_PATH, meas)
    try:
        exps_v2.append(Experiment(path))
        refits_v2.append(Experiment(path, refit=True))
    except:
        print(f'Could not load refit from {meas}. Skipping...')

# %% [markdown]
# ---
# ### **Refitting Data**  

# %% [markdown]
#
# There was a problem loading the refitted data for one of the data points.  
# This happened since there was nothing available saved. In the next few lines I will refit the data for ``n=0`` -> ``'2024-07-08_15-35-19_odmr.seq'`` at 8.29 K.  
# If this script is exaluated in the future, the next few steps can be omitted.

# %%
# refitting the data
# execute only if refits_v2 are not already loaded
n = 0
a = []

for i in range(len(exps_v2)):
    a.append(Analysis(exps_v2[i]))

# %% [markdown]
# **Preparation:** reshape the data by removing the lines with pure noise

# %%
plot.plot_fraw(str(T_data_v2[n])+' K', a[n].data['odmr:resonanceFrequency0'], None)

# %%
a[n].crop_scan(axis=1, end=True, line=13)
plot.plot_fraw(str(T_data_v2[n])+' K', a[n].data['odmr:resonanceFrequency0'], None)

# %% [markdown]
# **Attempt 1:** standard refitting routine for all pixels

# %%
a[n].full_refit()

# %% [markdown]
# **Attempt 2:** obtain fails and try to refit them individually

# %%
pxs = a[n].get_fails(a[n].newFit['odmr:resonanceFrequency0'])
a[n].missing_pixels(pxs)

# %% [markdown]
# Save the replaced data as ``Analysis.newFit``

# %%
a[n].set_save(True)
a[n].save_refit(1)

# %%
exps_v2 = []
refits_v2 = []

for e in exp_dict_v2:
    meas = exp_dict_v2[e]
    path = os.path.join(SPIN, DATA_PATH, meas)
    try:
        exps_v2.append(Experiment(path))
        refits_v2.append(Experiment(path, refit=True))
    except:
        print(f'Could not load refit from {meas}. Skipping...')

# %% [markdown]
# All scans at different temperatures are now completely refitted.  
# Will proceed now to obtain the traces and plot them all together

# %% [markdown]
# ---
# ### **Analysis**

# %% [markdown]
# #### _Theory Model_

# %% [markdown]
# &nbsp;&nbsp;&nbsp;&nbsp; Model for DMI-mediated magnetization density of $\mathrm{Er}^{3+}$ for the $\mathrm{B}_2$ phase of $\mathrm{ErMnO}_3$
#
# $$ m_{\mathrm{Er}}(T) = m_{\mathrm{Er}}(0) \cdot \tanh\left(\frac{\Delta_0}{2 T k_B m_{\mathrm{Mn}}(0)} \cdot m_{\mathrm{Mn}}(T) \right), $$
#
# &nbsp;&nbsp;&nbsp;&nbsp; and the Curie-like AFM ordering of the manganese moments,
#
# $$m_{\mathrm{Mn}}(T) = m_{\mathrm{Mn}}(0)\cdot \left( 1- \left(\frac{T}{T_N}\right)^d \right)^e.$$
#
# Summarizing, the phase-line function we use
# $$ m_{\mathrm{Er}}(T) = m_{\mathrm{Er}}(0) \cdot \tanh\left(\frac{\Delta}{2T} \cdot \left( 1- \left(\frac{T}{T_N}\right)^{d} \right)^{e} \right), $$
#
# with $\Delta := \Delta_0/k_B$, and assuming $e = 0.31, d=2.36$, obtained from neutron scattering.
#
# The fitting parameters are thus $T_N$ the Néel Temperature, $m_{\mathrm{Er}}(0)$ the momentum density of $\mathrm{Er}^{3+}$ at $T = 0\,\mathrm{K}$, and an energy term $\Delta$ in units of temperature.

# %%
kB = 1.38e-23 #Boltzmann constant

# def m_er(x, mer0, m0, del0, tN):
#     d = 2.36
#     e = 0.31
#     # mn = m_mn(x, m0, tN)
#     return mer0 * np.tanh(del0/(2*kB*x) * m0 * np.sign(1 - (x/tN)**d) * np.abs(1 - (x/tN)**d)**e)

def m_er(x, mer0, delta, tN):
    d = 2.36
    e = 0.31
    # mn = m_mn(x, m0, tN)
    return mer0 * np.tanh(delta/(2*x) * np.sign(1 - (x/tN)**d) * np.abs(1 - (x/tN)**d)**e)

# reduced model, with T_N fixed at 80 K
def m_er_red(x, mer0, delta):
    tN = 80
    d = 2.36
    e = 0.31
    return mer0 * np.tanh(delta/(2*x) * np.sign(1 - (x/tN)**d) * np.abs(1 - (x/tN)**d)**e)


# %%
T_sim = np.linspace(0, 90, 200)
fcn = r"$m_{\mathrm{Er}}(T) = m_{\mathrm{Er}}(0) \cdot \tanh\left(\frac{\Delta}{2T} \cdot \left( 1- \left(\frac{T}{T_N}\right)^{d} \right)^{e} \right)$"
plt.figure()
plt.title(fcn)
plt.plot(T_sim[1:], m_er(T_sim[1:], 1, 7, 80), color='tab:blue', linewidth=3, label=r'$m_\mathrm{Er}(0)$=1, $\Delta$=7, $T_N$=80')
plt.xlim(0, 84)
plt.ylim(0, 1.05)
plt.fill([8.9, 60, 60, 8.9], [0, 0, 1.1, 1.1], color='tab:gray', alpha=0.15, zorder=0)
plt.xlabel('Temperature (K)')
plt.ylabel(r'Magn. density $m(T)$ (a.u.)')
plt.text(20, 0.5, 'Region of Collected Data', color='tab:gray')

plt.legend(loc='best', frameon=True)
plt.show()

# %% [markdown]
# The `numpy.sign` operation in the code implementation is used to avoid taking the fractal power of a negative number, as required by python.

# %% [markdown]
# #### Data visualization

# %%
proj = {0: 'bz',
        1: 'bnv'}

v = 2 # index of the choice of ROI to be analyzed
p = 0 # projection 0: bz, 1: bnv

# %%
a = []
b = []

if v == 2:
    T_data = T_data_v2
    for i in range(len(exps_v2)):
        a.append(Analysis(exps_v2[i]))
        b.append(Analysis(refits_v2[i]))

# elif v == 1:
#     T_data = T_data_v1
#     for i in range(len(exps_v1)):
#         a.append(Analysis(exps_v1[i]))
#         b.append(Analysis(refits_v1[i]))

# %% [markdown]
# Compute lab-frame projection

# %%
for i in range(len(b)):
    bnv(b[i])

bxyz = []
phi_nv = 90
theta_nv = 54.75

for i in range(len(b)):
    bxyz.append(b_xyz(b[i], theta_nv, phi_nv))

# %%
plt.close('All')
fig, axs = plt.subplots(2, 5, figsize=(10, 5))
fig2, axs2 = plt.subplots(2, 5, figsize=(10, 5))

fig.suptitle(r'$B_{z}$')
fig2.suptitle(r'$B_{NV}$')
for i in range(len(b)):
    axs2[i//5, i%5].imshow(b[i].bnv.T*1e6, cmap='inferno', origin='upper', vmin=-100, vmax=100)
    axs2[i//5, i%5].set_title(f'{T_data[i]} K')
    axs[i//5, i%5].imshow(bxyz[i][:, :, 2].T*1e6, cmap='vartmaBlab', origin='upper', vmin=-250, vmax=250)
    axs[i//5, i%5].set_title(f'{T_data[i]} K')

fig2.tight_layout()
fig.tight_layout()

plt.show()

# %% [markdown]
# #### Import saved ROIs & extracted linecuts  
# In case of working with an existing dataset & previously extracted linescuts, we can load the binary files.  
# The easiest is to identify the dataset by its time stamp. 
#
# Alternatively one can call the `LinecutTool` to start extracting new linecuts

# %%
# dataset selection, in case of loading previously extracted data
timestamp = '2025-03-03_12-56-52'
save_path_ev = os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp)

# %%
files = os.listdir(os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp))
binaries = [f for f in files if f.endswith('.npy')]
bin_rois_edges = [f for f in binaries if 'rois-edges' in f]
bin_rois_rects = [f for f in binaries if 'rois-rects' in f]
bin_lines = [f for f in binaries if 'lines' in f]
print(bin_rois_edges, bin_rois_rects)
print(bin_lines)

loaded_rois_edges = np.load(os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp, bin_rois_edges[0]), allow_pickle=True)
loaded_rois_rects = np.load(os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp, bin_rois_rects[0]), allow_pickle=True)
loaded_lines = np.load(os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp, bin_lines[0]), allow_pickle=True)

# %% [markdown]
# obtain averaged trace from all the linecuts

# %%
print('edges: ', loaded_rois_edges.shape, '\nroi rects: ', loaded_rois_rects.shape, '\nlines: ', loaded_lines.shape)
print('9 temperatures steps, 13 lines per step, the edges define the start and end points of the lines, 2 points per edge, i.e. xy coordinates')

# %%
# True only when ready to save plot
saveAll = False

# %% [markdown]
# Visualize the dataset and the ROIs patched on it (reference)

# %%
plt.close('All')
fig, axs = plt.subplots(3, 3, figsize=(10, 10))
for i in range(len(b)):
    if i == 0:
        roi = Rect(loaded_rois_rects[1]).draw()
    elif i == 1:
        roi = Rect(loaded_rois_rects[0]).draw()
    else:
        roi = Rect(loaded_rois_rects[i]).draw()
    axs[i//3, i%3].imshow(bxyz[i][:, :, 2].T*1e6, cmap='vartmaBlab', origin='upper', vmin=-250, vmax=250)
    axs[i//3, i%3].set_title(f'{T_data[i]} K')
    axs[i//3, i%3].add_patch(roi)

plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_bz_v2_roi-overview', dir_name='plots', extension='png')
    saveAll = False

# %%
plt.figure(figsize=(3, 5))
plt.title(r'$B_{z}$ Linecuts')
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
for i in range(loaded_lines.shape[0]):
    for j in range(loaded_lines.shape[1]):
        plt.plot((np.array(loaded_lines[i, j])-np.mean(np.array(loaded_lines[i, j])))*1e6-150*i, alpha=0.5, color=colors[i], linewidth=1)
plt.yticks([])
plt.ylabel('B (a.u.)')
plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_bz_v2_linecuts', dir_name='plots', extension='png')
    saveAll = False

# %% [markdown]
# #### Analize Linecuts

# %%
max_lines = np.zeros(loaded_lines.shape[0])
max_norm_lines = np.zeros(loaded_lines.shape[0])
max_err_lines = np.zeros(loaded_lines.shape[0])
max_norm_err_lines = np.zeros(loaded_lines.shape[0])
int_lines = np.zeros(loaded_lines.shape[0])
int_err_lines = np.zeros(loaded_lines.shape[0])
for i in range(loaded_lines.shape[0]):
    nr_lines = loaded_lines[i].shape[0]
    pt_max = []
    pt_max_norm = []
    for j in range(nr_lines):
        pt_max.append(max(loaded_lines[i, j]))
        pt_max_norm.append(max(loaded_lines[i, j]) - np.mean(loaded_lines[i, j]))
        int_lines[i] = np.trapz((loaded_lines[i, j])) / len(loaded_lines[i, j])
        int_err_lines[i] = np.sqrt((1/2 + (len(loaded_lines[i, j]) - 2))) * np.std(loaded_lines[i, j][:3])
    max_lines[i] = np.mean(pt_max)
    max_err_lines[i] = np.std(pt_max)
    max_norm_lines[i] = np.mean(pt_max_norm)
    max_norm_err_lines[i] = np.std(pt_max_norm)

# %%
T_fit = np.linspace(0, 90, 200) # array to plot the fit

# %% [markdown]
# First fitting attempt: **linecuts**
# - excluding the two lowest temperatures (disturbe the trend?)
# - full dataset
# - full dataset and reduced model (2 params) instead

# %%
popt, pcov = curve_fit(m_er, T_data[2:], max_lines[2:], p0=[4e-4, 10, 80], bounds=((3.8e-4, 1, 70), (10, 100, 82)), method='trf')
popt_full, pcov_full = curve_fit(m_er, T_data, max_lines, p0=[4e-4, 10, 80], bounds=((3.8e-4, 1, 70), (10, 100, 82)), method='trf')
popt_red, pcov_red = curve_fit(m_er_red, T_data[2:], max_lines[2:], p0=[4e-4, 10], bounds=((2e-4, 1), (1, 100)), method='trf', sigma=max_err_lines[2:], absolute_sigma=True)
# print(popt, np.sqrt(np.diag(pcov)))
# print(popt_full, np.sqrt(np.diag(pcov_full)))
# print(popt_red, np.sqrt(np.diag(pcov_red)))

# %% [markdown]
# Second fitting attempt: **$B_\mathrm{max} - \overline{B}$**
# - Full dataset 
# - Full dataset and reduced model

# %%
popt_norm, pcov_norm = curve_fit(m_er, T_data[2:], max_norm_lines[2:], p0=[4e-4, 20, 83], bounds=((3.8e-4, 1, 75), (10, 100, 85)), method='trf')
popt_norm_red, pcov_norm_red = curve_fit(m_er_red, T_data[2:], max_norm_lines[2:], p0=[4e-4, 20], bounds=((2e-4, 1), (1, 100)), method='trf')
# print(popt_norm, np.sqrt(np.diag(pcov_norm)))
# print(popt_norm_red, np.sqrt(np.diag(pcov_norm_red)))

# %% [markdown]
# Third attempt: **$\frac{1}{L}|\int B \mathrm{d}x|$**
# - excluding the two lowest temperatures (disturbe the trend?)
# - full dataset
# - full dataset and reduced model (2 params)

# %%
popt_int, pcov_int = curve_fit(m_er, T_data[2:], int_lines[2:], p0=[4e-4, 10, 80], bounds=((1e-4, -1, 77), (10, 100, 82)), method='trf')
popt_int_full, pcov_int_full = curve_fit(m_er, T_data, int_lines, p0=[4e-4, 10, 80], bounds=((1e-4, -1, 77), (10, 100, 82)), method='trf')
popt_int_red, pcov_int_red = curve_fit(m_er_red, T_data[2:], int_lines[2:], p0=[4e-4, 20], bounds=((2e-4, 1), (1, 100)), method='trf')
# print(popt_int, np.sqrt(np.diag(pcov_int)))
# print(popt_int_full, np.sqrt(np.diag(pcov_int_full)))
# print(popt_int_red, np.sqrt(np.diag(pcov_int_red)))

# %%
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
fig.suptitle(f'{timestamp}\n'+r'$B_{\mathrm{max}}$ vs T')
ax[0].set_title(r'$B_{\mathrm{max}}$')
ax[0].errorbar(T_data, max_lines*1e6, yerr=max_err_lines*1e6, fmt='o', alpha=0.4, color='tab:gray')
ax[0].errorbar(T_data[2:], max_lines[2:]*1e6, yerr=max_err_lines[2:]*1e6, fmt='o', color='tab:blue', zorder=10)
ax[0].plot(T_fit[1:], m_er(T_fit[1:], *popt)*1e6, label=r'fit: $m_\mathrm{Er}(0), \Delta, T_N$', color='tab:blue', linewidth=3, zorder=0, alpha=0.7, linestyle='-')
ax[0].plot(T_fit[1:], m_er_red(T_fit[1:], *popt_red)*1e6, label=r'fit: $m_\mathrm{Er}(0), \Delta$', color='tab:blue', linewidth=3, zorder=-1, alpha=0.3, linestyle='--')
ax[0].plot(T_fit[1:], m_er(T_fit[1:], *popt_full)*1e6, linewidth=3, color='tab:gray', alpha=0.3, linestyle='-', zorder=-2, label='full data')
ax[0].legend(frameon=False)
ax[0].text(40, 320, r'$T_N = $'+f'{popt[2]:.2f} +/- {np.sqrt(np.diag(pcov))[2]:.2f} K', color='tab:blue')
ax[0].text(40, 270, r'$T_N = $'+f'{popt_full[2]:.2f} +/- {np.sqrt(np.diag(pcov_full))[2]:.2f} K', color='tab:gray')

ax[1].set_title(r'$\frac{1}{L}|\int B \mathrm{d}x|$')
ax[1].errorbar(T_data[:2], int_lines[:2]*1e6, yerr=int_err_lines[:2]*1e6, fmt='s', color='tab:gray', alpha=0.4)
ax[1].errorbar(T_data[2:], int_lines[2:]*1e6, yerr=int_err_lines[2:]*1e6, fmt='s', color='tab:green', zorder=10)
ax[1].plot(T_fit[1:], m_er(T_fit[1:], *popt_int)*1e6, label=r'fit: $m_\mathrm{Er}(0), \Delta, T_N$', color='tab:green', linewidth=3, zorder=0, alpha=0.7, linestyle='-')
ax[1].plot(T_fit[1:], m_er_red(T_fit[1:], *popt_int_red)*1e6, label=r'fit: $m_\mathrm{Er}(0), \Delta$', color='tab:green', linewidth=3, zorder=-1, alpha=0.3, linestyle='--')
ax[1].plot(T_fit[1:], m_er(T_fit[1:], *popt_int_full)*1e6, linewidth=3, color='tab:gray', alpha=0.3, linestyle='-', zorder=-2, label='full data')
ax[1].legend(frameon=False)
ax[1].text(40, 180, r'$T_N = $'+f'{popt_int[2]:.2f} +/- {np.sqrt(np.diag(pcov_int))[2]:.2f} K', color='tab:green')
ax[1].text(40, 150, r'$T_N = $'+f'{popt_int_full[2]:.2f} +/- {np.sqrt(np.diag(pcov_int_full))[2]:.2f} K', color='tab:gray')

ax[0].set_xlim(0, 90)
ax[1].set_xlim(0, 90)
ax[0].set_ylim( -13, 550)
ax[1].set_ylim( -7, 300)

ax[0].set_xlabel('Temperature (K)')
ax[1].set_xlabel('Temperature (K)')
ax[0].set_ylabel('B (uT)')
ax[1].set_ylabel('B (uT)')

ax[0].hlines(0, 0, 100, color='black', linestyle='-', linewidth=1)
ax[1].hlines(0, 0, 100, color='black', linestyle='-', linewidth=1)

plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_bz_v2_Phaseline-BmaxVsT_2', dir_name='plots', extension='png')
    saveAll = False

# %%
