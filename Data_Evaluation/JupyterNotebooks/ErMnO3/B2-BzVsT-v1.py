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
# February 2025  
#
# Version: v = 1 $\rightarrow$ single linecuts, comparable region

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
# ( only the case v==1 has been tested)

# %%
# v2: suitable ROI
exp_dict_v2 = {
    '9.02': '2024-02-24_15-00-11_odmr.seq',
    '8.96': '2024-02-26_10-50-21_odmr.seq',
    '21.42': '2024-03-08_17-53-35_odmr.seq',
    '31.89': '2024-03-02_17-26-02_odmr.seq',
    '31.94': '2024-03-05_09-34-11_odmr.seq', 
    '40.60': '2024-03-14_11-48-32_odmr.seq',
    '40.69': '2024-03-16_14-06-46_odmr.seq',
    '50.24': '2024-02-17_12-04-03_odmr.seq',
    '59.75': '2024-02-08_18-33-48_odmr.seq',
}

# v1: comparable ROI
exp_dict_v1 = {
    '9.02': '2024-02-24_15-00-11_odmr.seq',
    '8.96': '2024-02-26_10-50-21_odmr.seq',
    '21.42': '2024-03-08_17-53-35_odmr.seq',
    '31.89': '2024-03-02_17-26-02_odmr.seq',
    '40.60': '2024-03-14_11-48-32_odmr.seq',
    '40.69': '2024-03-16_14-06-46_odmr.seq',
    '50.24': '2024-02-17_12-04-03_odmr.seq',
    '59.75': '2024-02-08_18-33-48_odmr.seq',
}

# generate temperature points, T_data 
T_data_v1 = exp_dict_v1.keys()
T_data_v1 = [float(T) for T in T_data_v1]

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

exps_v1 = list(np.copy(exps_v2))
refits_v1 = list(np.copy(refits_v2))
exps_v1.pop(4)
refits_v1.pop(4)

# %% [markdown]
# ---
# ### Refitting Data

# %% [markdown]
# There was a problem loading the refitted data for one of the data points.  
# This happened since there was nothing available saved. In the next few lines I will refit the data for ``n=2`` -> ``'2024-03-08_17-53-35_odmr.seq'`` at 21.42 K.  
# If this script is exaluated in the future, the next few steps can be omitted.

# %%
# refitting the data
# execute only if refits_v2 are not already loaded

a = []

for i in range(len(exps_v2)):
    a.append(Analysis(exps_v2[i]))

# %% [markdown]
# **Attempt 1:** standard refitting routine for all pixels

# %%
n = 2 # index of the experiment to be analyzed

a[n].full_refit()
plot.plot_fraw(str(T_data[n])+' K', a[n].newFit['odmr:resonanceFrequency0'], a[n].get_lines())

# %% [markdown]
# **Attempt 2:** obtain fails and try to refit them individually

# %%
pxs = a[n].get_fails(a[n].newFit['odmr:resonanceFrequency0'])
a[n].missing_pixels(pxs)

# %% [markdown]
# **Attempt 3:** manually replace the fails

# %%
for i in range(len(pxs)):
    a[n].newFit['odmr:resonanceFrequency0'][pxs[i]] = a[n].mean_neighbors(pxs[0], a[n].newFit['odmr:resonanceFrequency0'])

# %% [markdown]
# Save the replaced data as ``Analysis.newFit``

# %%
a[n].set_save(True)
a[n].save_refit(1)

# %%
exps_v2 = []
refits_v2 = []

for e in exp_dict_v1:
    meas = exp_dict_v1[e]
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

# %%
proj = {0: 'bz',
        1: 'bnv'}

# %%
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

elif v == 1:
    T_data = T_data_v1
    for i in range(len(exps_v1)):
        a.append(Analysis(exps_v1[i]))
        b.append(Analysis(refits_v1[i]))

# %% [markdown]
# Compute the lab-coordinates projection of the field

# %%
for i in range(len(b)):
    bnv(b[i])

bxyz = []
phi_nv = 90
theta_nv = 54.75

for i in range(len(b)):
    bxyz.append(b_xyz(b[i], theta_nv, phi_nv))

# %% [markdown]
# Visualize current data set

# %%
fig, axs = plt.subplots(3, 3, figsize=(9, 9))

for i in range(len(b)):
    axs[i//3, i%3].imshow(b[i].newFit['odmr:resonanceFrequency0'].T, cmap='inferno', origin='upper', interpolation=None, extent=b[i].get_lines())
    axs[i//3, i%3].set_title(str(T_data[i])+' K')
plt.tight_layout()

plt.show()

# %%
### B2 phase
# traces for bnv projection
b2_bnv_v1 = []
b2_bnv_v2 = []
b2_rois_nv_v1 = dict({'edges': [],
                      'rects': []})
b2_rois_nv_v2 = dict({'edges': [],
                      'rects': []})

# traces for OOP (z) projection
b2_bz_v1 = []
b2_bz_v2 = []
b2_rois_z_v1 = dict({'edges': [],
                     'rects': []})
b2_rois_z_v2 = dict({'edges': [],
                     'rects': []})

### A2 phase
# traces for bnv projection
a2_bnv_v1 = []
a2_bnv_v2 = []
a2_rois_nv_v1 = dict({'edges': [],
                      'rects': []})
a2_rois_nv_v2 = dict({'edges': [],
                      'rects': []})

# traces for OOP (z) projection
a2_bz_v1 = []
a2_bz_v2 = []
a2_rois_z_v1 = dict({'edges': [],
                     'rects': []})
a2_rois_z_v2 = dict({'edges': [],
                     'rects': []})

# %% [markdown]
# #### Linecut tool
# Extract an arbitrary number of traces

# %%
from datetime import datetime

timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
print(timestamp)

# %%
n = 8 # index of the experiment to be analyzed

if p == 0:
    name = r'$B_{z}$ at '+f'{T_data[n]} K'
    data = bxyz[n][:, :, 2].T
elif p == 1:
    name = r'$B_{NV}$ at '+f'{T_data[n]} K'
    data = b[n].bnv.T

roi = Rect()
# roi = Rect(loaded_rois[n])
tool = LinecutTool(data, roi, name)

# %% [markdown]
# Once happy with the region of interes, a.k.a. roi, execute the next cell to add the linecut(s) and the roi coordinates to the respective list that ought to be saved as documentation data

# %%
# tool.numcuts = 1
line, edges = tool.extract_linecut()
rois = tool.roi.get_rotated_corners()
plt.close()

if v == 1:
    if p == 0:
        b2_bz_v1.append(line)
        b2_rois_z_v1['edges'].append(edges)
        b2_rois_z_v1['rects'].append(rois)
    elif p == 1:
        b2_bnv_v1.append(line)
        b2_rois_nv_v1['edges'].append(edges)
        b2_rois_nv_v1['rects'].append(rois)
elif v == 2:
    if p == 0:
        b2_bz_v2.append(line)
        b2_rois_z_v2['edges'].append(edges)
        b2_rois_z_v2['rects'].append(rois)
    elif p == 1:
        b2_bnv_v2.append(line)
        b2_rois_nv_v2['edges'].append(edges)
        b2_rois_nv_v2['rects'].append(rois)

# b2_bz_v1.append(line)
# b2_rois_z_v1['edges'].append(edges)
# b2_rois_z_v1['rects'].append(rois)

# %% [markdown]
# Once all required data is added to the lists, turn the into ``numpy.ndarray`` obojects to write them into binaries for documentation

# %%
if v == 1:
    if p == 0:
        lines_array = np.array(b2_bz_v1, dtype=object)
        edges_array = np.array(b2_rois_z_v1['edges'], dtype=object)
        rects_array = np.array(b2_rois_z_v1['rects'], dtype=object)
    elif p == 1:
        lines_array = np.array(b2_bnv_v1, dtype=object)
        edges_array = np.array(b2_rois_nv_v1['edges'], dtype=object)
        rects_array = np.array(b2_rois_nv_v1['rects'], dtype=object)
elif v == 2:
    if p == 0:
        lines_array = np.array(b2_bz_v2, dtype=object)
        edges_array = np.array(b2_rois_z_v2['edges'], dtype=object)
        rects_array = np.array(b2_rois_z_v2['rects'], dtype=object)
    elif p == 1:
        lines_array = np.array(b2_bnv_v2, dtype=object)
        edges_array = np.array(b2_rois_nv_v2['edges'], dtype=object)
        rects_array = np.array(b2_rois_nv_v2['rects'], dtype=object)

# %% [markdown]
# Save the data & current axis with a timestamp in the evaluation folder by changing the value of the boolean expression ``saveAll`` to ``True``

# %%
save_path_ev = os.path.join(SPIN, SAVE_DIR, 'evaluation', timestamp)

if not os.path.exists(save_path_ev):
    os.makedirs(save_path_ev)

# %%
# True only when ready to save plots
saveAll = False

# %%
plt.figure(figsize=(3.5, 6))
for i in range(lines_array.shape[0]):
    plt.title(f'{timestamp} \n {proj[p]}-v{v} linecuts')
    plt.plot(lines_array[i][:]*1e6 - i*130, label=str(T_data[i])+' K')
plt.legend()
plt.xlabel('Pixels')
plt.ylabel(r'$\Delta B$ (a.u.)')
plt.yticks([])
plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_{proj[p]}_v{v}_linecuts', dir_name='plots', extension='png')
    np.save(os.path.join(save_path_ev, f'{timestamp}_b2_rois-edges_{proj[p]}_v{v}.npy'), edges_array)
    np.save(os.path.join(save_path_ev, f'{timestamp}_rois-rects_{proj[p]}_v{v}.npy'), rects_array)
    np.save(os.path.join(save_path_ev, f'{timestamp}_b2_{proj[p]}_v{v}_lines.npy'), lines_array)
    saveAll = False

# %%
x = [edges[0][0][0], edges[1][0][0]]
y = [edges[0][0][1], edges[1][0][1]]

# %%
fig, axs = plt.subplots(3, 3, figsize=(9, 9))
fig.suptitle(f'{timestamp} \n {proj[p]}-v{v} overview')
for i in range(len(b)):
    axs[i//3, i%3].imshow(bxyz[i][:, :, 2].T*1e6, cmap=vartma, origin='upper', interpolation=None, vmin=-100, vmax=100)
    axs[i//3, i%3].set_title(str(T_data[i])+' K')
    x = [edges_array[i][0][0][0], edges_array[i][1][0][0]]
    y = [edges_array[i][0][0][1], edges_array[i][1][0][1]]
    cut = plt.Line2D(x, y, color='w', linestyle='--')
    axs[i//3, i%3].add_line(cut)
plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_{proj[p]}_v{v}_overview', dir_name='plots', extension='png')
    saveAll = False

# %%
kB = 1.38e-23 #Boltzmann constant

def m_er(x, mer0, m0, del0, tN):
    d = 2.36
    e = 0.31
    # mn = m_mn(x, m0, tN)
    return mer0 * np.tanh(del0/(2*kB*x) * m0 * np.sign(1 - (x/tN)**d) * np.abs(1 - (x/tN)**d)**e)


# %%
from uncertainties import ufloat

# %%
mean_val = np.zeros(lines_array.shape[0])
mean_std = np.zeros(lines_array.shape[0])
max_val = np.zeros(lines_array.shape[0])
max_std = np.zeros(lines_array.shape[0])
min_val = np.zeros(lines_array.shape[0])
min_std = np.zeros(lines_array.shape[0])
delta_val = np.zeros(lines_array.shape[0])
delta_std = np.zeros(lines_array.shape[0])
integrated_val = np.zeros(lines_array.shape[0])
integrated_std = np.zeros(lines_array.shape[0])

for i in range(lines_array.shape[0]):
    err = np.std(bxyz[i][:, :, 2])
    m = ufloat(np.mean(lines_array[i]), err/np.sqrt(len(lines_array[i])))
    mean_val[i] = m.nominal_value
    mean_std[i] = m.std_dev
    mx = ufloat(np.max(lines_array[i]), 0.3*np.max(lines_array[i]))
    mn = ufloat(np.min(lines_array[i]), 0.3*abs(np.min(lines_array[i])))
    max_comp = mx - m
    min_comp = mn - m
    # print('Error: ', max_comp)
    max_val[i] = max_comp.nominal_value
    max_std[i] = max_comp.std_dev
    min_val[i] = min_comp.nominal_value
    min_std[i] = min_comp.std_dev
    d = mx - mn
    # d = max_comp - min_comp
    delta_val[i] = d.nominal_value  
    delta_std[i] = d.std_dev
    integrated_val[i] = abs(np.trapz(lines_array[i], np.arange(lines_array[i].shape[0]))) / lines_array[i].shape[0]
    integrated_std[i] = np.sqrt((1/2 + (len(lines_array[i])-2))) * m.std_dev
    print(integrated_std[i])    

# %%
T_fit = np.linspace(0, 100, 1000)
plt.figure()
plt.plot(T_fit[1:], m_er(T_fit[1:], 6e-4, 1e2, 1.9e-25, 80)*1e6, label='delta')
# plt.plot(T_fit[1:], m_er(T_fit[1:], *popt_int), label='integrated')
plt.show()

# %%
popt_delta, pcov_delta = curve_fit(m_er, T_data, delta_val, p0=[1e-3, 1, 1.5e-24, 80])
popt_int, pcov_int = curve_fit(m_er, T_data, integrated_val, p0=[1e-2, 1e-2, 1.5e-21, 80])
popt_max, pcov_max = curve_fit(m_er, T_data, max_val, p0=[1e-3, 1e1, 1e-24, 80])
popt_min, pcov_min = curve_fit(m_er, T_data, abs(min_val), p0=[1e-3, 1e1, 1e-24, 80])

# print(popt_delta)
# print(popt_int)
# print(popt_max)
# print(popt_min)

# %%
fig, ax = plt.subplots(2, 2, figsize=(9,6), sharex=False)
fig.suptitle(f'{timestamp}\nPhase-line extraction for {proj[p]}-v{v}')
ax[0, 0].set_title(r'Spread of the mean, $\overline{\Delta B}$')
ax[0, 0].hist(mean*1e6, bins=5, color='darkgrey', edgecolor='k', alpha=0.7)
ax[0, 0].set_xlabel(r'$\Delta B$ ($\mathrm{\mu}$T)')
ax[0, 0].vlines(0, 0, 6, color='k', linewidth=0.5)
ax[0, 0].set_ylim([0, 5])

ax[0, 1].set_title(r'Extrema')
# ax[0, 1].plot(T_data, max_val*1e6, 'o', label='max')
ax[0, 1].errorbar(T_data, max_val*1e6, yerr=max_std*1e6, fmt='o', label='max', alpha=0.7)
ax[0, 1].plot(T_fit, m_er(T_fit, *popt_max)*1e6, 'lightsteelblue', label='fit to max')
# ax[0, 1].plot(T_data, -min_val*1e6, 'o', label='min')
ax[0, 1].errorbar(T_data, abs(min_val)*1e6, yerr=min_std*1e6, fmt='o', label='min', alpha=0.7)
ax[0, 1].plot(T_fit, m_er(T_fit, *popt_min)*1e6, 'wheat', label='fit to min')
ax[0, 1].set_ylabel(r'$\Delta B$ ($\mathrm{\mu}$T)')
ax[0, 1].set_xlabel('Temperature (K)')
ax[0, 1].set_ylim([-5, 130])
ax[0, 1].set_xlim([0, 100])
ax[0, 1].hlines(0, 0, 100, color='k', linewidth=0.5)
ax[0, 1].legend()

ax[1, 0].set_title(r'$\delta = \max(\Delta B) - \min(\Delta B)$')
# ax[1, 0].plot(T_data, delta*1e6, 'o', label='delta')
ax[1, 0].errorbar(T_data, delta_val*1e6, yerr=delta_std*1e6, fmt='o', label='delta', alpha=0.7)
T_fit = np.linspace(3, 100, 500)
ax[1, 0].plot(T_fit, m_er(T_fit, *popt_delta)*1e6, 'lightsteelblue', label='fit')
ax[1, 0].set_ylabel(r'$\Delta B$ ($\mathrm{\mu}$T)')
ax[1, 0].hlines(0, 0, 100, color='k', linewidth=0.5)
ax[1, 0].set_ylim([-7, 190])
ax[1, 0].set_xlim([5, 73])
ax[1, 0].set_xlabel('Temperature (K)')

ax[1, 1].set_title(r'$\frac{1}{L}|\int \Delta B \mathrm{d}x|$')
# ax[1, 1].plot(T_data, (integrated_val)*1e6, 'o', label='integrated')
ax[1, 1].errorbar(T_data, integrated_val*1e6, yerr=integrated_std*1e6, fmt='o', label='integrated', alpha=0.7)
T_fit = np.linspace(3, 100, 500)
ax[1, 1].plot(T_fit, m_er(T_fit, *popt_int)*1e6, 'lightsteelblue', label='fit')
ax[1, 1].set_xlabel('Temperature (K)')
ax[1, 1].set_ylabel(r'$\Delta B$ ($\mathrm{\mu}$T)')
ax[1, 1].set_xlim([5, 70])
ax[1, 1].hlines(0, 0, 100, color='k', linewidth=0.5)
plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_{proj[p]}_v{v}_PhaselineExtraction', dir_name='plots', extension='png')
    saveAll = False

# %%
mean = np.mean(lines_array[0])
std = np.std(lines_array[0])

line_hat = lines_array[0] - mean
print(max(line_hat))
print(min(line_hat))
print(line_hat)

def integrate(x, y):
    return np.trapz(y, x)

print((max(line_hat) - min(line_hat))*1e6)
print(integrate(np.arange(len(line_hat)), line_hat)*1e6)

# %%
fig, ax = plt.subplots(int(lines_array.shape[0]), 1, sharex=False, figsize=(3.5, 1.3*lines_array.shape[0]))
for i in range(lines_array.shape[0]):
    mean = np.mean(lines_array[i])
    line_hat = lines_array[i] - mean
    ax[i].plot(lines_array[i]*1e6)
    ax[i].plot(line_hat*1e6)
    ax[i].hlines(mean*1e6, 0, len(lines_array[i]), color='tab:blue', linestyle='--', alpha=0.5)
    ax[i].hlines(0, -1, len(lines_array[i])+1, color='k', linewidth=0.5, zorder=0)
    ax[i].set_xlim(-1, len(lines_array[i])+1)
    ax[i].set_xticks([])
    ax[i].set_yticks([])
    ax[i].text(0.5, min(line_hat)*1e6*0.7, f'$T_S = ${T_data[i]} K')
    ax[i].plot(np.arange(len(line_hat))[np.argmax(line_hat)], max(line_hat)*1e6, color='k', marker='x')
    ax[i].plot(np.arange(len(line_hat))[np.argmin(line_hat)], min(line_hat)*1e6, color='k', marker='x')
plt.tight_layout()
plt.show()
if saveAll:
    plot.saveFigure(save_path_ev, f'{timestamp}_b2_{proj[p]}_v{v}_trace-corrections', dir_name='plots', extension='png')
    saveAll = False

# %% [markdown]
# ### Load saved data

# %%
# timestamp = '2021-06-14_10-58-33' # option to enter a timestamp manually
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

# %%
bnv_single_lines = np.array(bnv_single_lines)

# %%
np.save(os.path.join(SPIN, SAVE_DIR, 'evaluation', f'{timestamp}_bnv_single_lines.npy'), bnv_single_lines)

# %%
files = os.listdir(os.path.join(SPIN, SAVE_DIR, 'evaluation'))
files = [f for f in files if f.endswith('.npy')]
# test_read = np.load(os.path.join(SPIN, SAVE_DIR, 'evaluation', files[0]), allow_pickle=True)

# %%
delta = np.zeros(bxyz_single_lines.shape[0])
for i in range(bxyz_single_lines.shape[0]):
    delta[i] = np.max(bxyz_single_lines[i]) - np.min(bxyz_single_lines[i])

# %%
plt.figure()
plt.plot(T_data2, delta*1e6, 'o')
plt.xlabel('Temperature (K)')
plt.ylabel(r'$\Delta B_{z}$')
plt.show()

# %%
np.save(os.path.join(SPIN, SAVE_DIR, 'evaluation', f'{timestamp}_rois.npy'), rois)

# %%
loaded_rois = np.load(os.path.join(SPIN, SAVE_DIR, 'evaluation', f'{timestamp}_rois.npy'))

# %%
import regex as re
path = os.path.join(SPIN, SAVE_DIR, 'evaluation')
files = os.listdir(path)

files = [f for f in files if f.endswith('.txt')]
with open(os.path.join(path, files[0]), 'r') as f:
    temp = re.sub(r"\[ *(-?\d+) +(-?\d+)\]", r'[\1, \2]', ','.join(f.readlines()), flags=re.MULTILINE)
    rois = eval('[' + temp +']' )

# with open(os.path.join(path, files[1]), 'r') as f:
    # bnv_single_lines = f.read().strip('[\n]').split('\n')
    # temp = f.read().strip('[\n]').strip('[]]')
    # bnv_single_lines = eval(temp)
    # bnv_single_lines = [x.strip('([array').split(',') for x in bnv_single_lines]

rois = np.array(rois, dtype=int)

# %%
timestamp = '2025-02-14_12-34-34'

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), f'{timestamp}_Histograms', 'evaluation', extension='png')

# %%
delta = np.zeros(bnv_single_lines.shape[0])
avg = np.zeros(bnv_single_lines.shape[0])
bnv_max = np.zeros(bnv_single_lines.shape[0])
std = np.zeros(bnv_single_lines.shape[0])
for i in range(bnv_single_lines.shape[0]):
    delta[i] = np.max(bnv_single_lines[i][:])-np.min(bnv_single_lines[i][:])
    std[i] = np.std(bnv_single_lines[i][:])
    avg[i] = np.mean(bnv_single_lines[i][:])
    bnv_max[i] = np.max(bnv_single_lines[i][:])

# %%
plt.figure(figsize=(5, 3))
plt.errorbar(T_data2, delta*1e6, yerr=std*1e6, fmt='o', alpha=0.7, label=r'$\Delta B_{NV}$')
plt.xlabel('Temperpature (K)')
plt.ylabel(r'$B$ ($\mu$T)')
plt.tight_layout()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), f'{timestamp}_DeltaBNV', 'evaluation', extension='png')

# %%
fig, ax = plt.subplots(1, 2, figsize=(7, 3))
ax[0].plot(T_data2, delta*1e6, 'o')

ax[0].set_xlabel('Temperature (K)')
ax[0].set_ylabel(r'$B$ (µT)')
ax[0].legend()

plt.tight_layout()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'FreqVsT', 'evaluation', extension='png')

# %%
bxyz_single_lines = []
bxyz = []

# %%
phi_nv = 90
theta_nv = 54.75
for i in range(len(b)):
    bxyz.append(b_xyz(b[i], theta_nv, phi_nv))

# %%
fig, axs = plt.subplots(3, 3, figsize=(10, 10))

for i in range(len(b)):
    axs[i//3, i%3].imshow(bxyz[i][:, :, 2].T, cmap=vartma, origin='upper', interpolation=None, extent=b[i].get_lines(), vmax=150e-6, vmin=-150e-6)
    axs[i//3, i%3].set_title(str(T_data[i])+' K')
# Adjust the layout
plt.tight_layout()

plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'ByOverview', 'overview')

# %%
rois = []

# %%
from skimage.draw import polygon

noise = []
stdnoise = []

def extract_noise():
    """Extract noise inside the rectangle."""
    corners = get_rotated_rectangle()
    p1, p2, p3, p4 = corners
    rr, cc = polygon([p1[0], p2[0], p3[0], p4[0]], [p1[1], p2[1], p3[1], p4[1]])
    valid_mask = (rr >= 0) & (rr < data.shape[0]) & (cc >= 0) & (cc < data.shape[1])
    rr, cc = rr[valid_mask], cc[valid_mask]
    noise = np.mean(data[rr, cc])
    sigma = np.std(data[rr, cc])
    return noise, sigma


# %%
n = 0

# %%
data = bxyz[n][:, :, 2].T
name = 'Bz at {} K'.format(T_data[n])

# Create figure for image
fig, ax = plt.subplots()
fig.set_size_inches(10, 4)
fig.suptitle(name)
plt.subplots_adjust(left=0.55, bottom=0.1)
ax.imshow(data, cmap=vartma, origin="upper")#, vmin=-150e-6, vmax=150e-6)


# Add sliders for rotation, width, height, and position
ax_slider_cuts = plt.axes([0.15, 0.6, 0.33, 0.05])
slider = Slider(ax_slider_cuts, 'Num Cuts', 1, 50, valinit=num_cuts, valstep=1)
slider.on_changed(update_cuts)

ax_slider_angle = plt.axes([0.15, 0.5, 0.33, 0.05])
slider_angle = Slider(ax_slider_angle, 'Rotation (°)', -90, 90, valinit=angle, valstep=1)
slider_angle.on_changed(update_rectangle)

ax_slider_width = plt.axes([0.15, 0.4, 0.33, 0.05])
slider_width = Slider(ax_slider_width, 'Width', 5, data.shape[1]//2, valinit=width, valstep=1)
slider_width.on_changed(update_rectangle)

ax_slider_height = plt.axes([0.15, 0.3, 0.33, 0.05])
slider_height = Slider(ax_slider_height, 'Height', 5, data.shape[0]//2, valinit=height, valstep=1)
slider_height.on_changed(update_rectangle)

ax_slider_x = plt.axes([0.15, 0.2, 0.33, 0.05])
slider_x = Slider(ax_slider_x, 'X Position', 0, data.shape[1], valinit=center[0], valstep=1)
slider_x.on_changed(update_rectangle)

ax_slider_y = plt.axes([0.15, 0.1, 0.33, 0.05])
slider_y = Slider(ax_slider_y, 'Y Position', 0, data.shape[0], valinit=center[1], valstep=1)
slider_y.on_changed(update_rectangle)

# Create initial rectangle (as a polygon for rotation & resizing)
corners = get_rotated_rectangle()
rect = patches.Polygon(corners, closed=True, edgecolor='w', linewidth=2, linestyle='--', fill=False)
ax.add_patch(rect)

plt.show()
# # Create figure for line profile
fig_profile, ax_profile = plt.subplots()
fig_profile.set_size_inches(10, 4)
plt.subplots_adjust(left=0.1, bottom=0.2, right=0.87)

extract_line_cuts(num_cuts)

plt.show()

# %%
noise.append(extract_noise()[0])
stdnoise.append(extract_noise()[1])

# %%
bxyz_single_lines.append(extract_line_cuts(num_cuts))
rois.append(get_rotated_rectangle())

# %%
bz_bar = np.zeros_like(T_data)
bz_sigma = np.zeros_like(T_data)
bz_delta = np.zeros_like(T_data)

for i in range(len(b)):
    bz_bar[i] = np.abs(np.mean(bxyz_single_lines[i][:]))
    bz_sigma[i] = np.std(bxyz_single_lines[i][:])
    bz_delta[i] = np.max(bxyz_single_lines[i][:])-np.min(bxyz_single_lines[i][:])

# %%
bz_norm = bz_delta - noise[::-1]
err = bz_sigma + stdnoise[::-1]

# %%
plt.figure()
# plt.plot(T_data, bz_delta*1e6, 'o')
plt.errorbar(T_data, bz_delta*1e6, yerr=bz_sigma*1e6, fmt='o', alpha=0.5, label=r'$\Delta B_z$')
plt.errorbar(T_data, bz_norm*1e6, yerr=err*1e6, fmt='o', alpha=0.5, label=r'$\Delta B_z - \sigma_{B_z}$')
plt.xlabel('Temperature (K)')
plt.ylabel(r'Magnetic field strength ($\mu$T)')
plt.legend()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'BzVsT', 'evaluation', extension='png')

# %%
traces = []
traces_std = []
for i in range(len(T_data)):
    av = np.mean(bxyz_single_lines[i], axis=0)
    traces.append(av)
    stdav = np.std(bxyz_single_lines[i], axis=0)
    traces_std.append(stdav)
traces = np.array(traces)
traces_std = np.array(traces_std)

# %%
plt.figure()
for i in range(len(traces)):
    plt.plot(traces[i], label=str(T_data[i])+' K')
plt.show()

# %%
bz_delta2 = np.zeros_like(T_data)
bz_sigma2 = np.zeros_like(T_data)

for i in range(len(b)):
    no_lines = len(bxyz_single_lines[i])
    temp = np.zeros(no_lines)
    for j in range(no_lines):
        temp[j] = np.max(bxyz_single_lines[i][j])-np.min(bxyz_single_lines[i][j])
    bz_delta2[i] = np.mean(temp)
    bz_sigma2[i] = np.std(temp)

# %%
bz_norm2 = bz_delta2 - abs(np.array(noise[::-1]))

# %%
plt.figure()
# plt.plot(T_data, bz_delta2*1e6, 'o')
plt.errorbar(T_data, bz_delta2*1e6, yerr=bz_sigma2*1e6, fmt='o', alpha=0.6, label=r'$\Delta B_z$')
# plt.errorbar(T_data, bz_norm2*1e6, yerr=err*1e6, fmt='o', alpha=0.5, label=r'$\Delta B_z - \sigma_{B_z}$')
plt.plot(T_data, abs(np.array(noise[::-1]))*1e6, '-x', label='Noise')
# plt.plot(T_data, (abs(np.array(noise[::-1]))+np.array(stdnoise[::-1]))*1e6, '-x' , alpha=0.3, color='tab:orange')
# plt.plot(T_data, (abs(np.array(noise[::-1]))-np.array(stdnoise[::-1]))*1e6, '-x', alpha=0.3, color='tab:orange')
plt.xlabel('Temperature (K)')
plt.ylabel(r'Magnetic field strength ($\mu$T)')
plt.legend()
plt.show()

# %%
plot.saveFigure(os.path.join(SPIN, SAVE_DIR), 'BzVsT_v2', 'evaluation', extension='png')

# %%
