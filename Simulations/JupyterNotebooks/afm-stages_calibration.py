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
import numpy as np
import matplotlib.pyplot as plt

# %matplotlib widget

# +
def voltage(T, RT, LT, voltage_lims: dict):
    vRT = voltage_lims['RT']
    vLT = voltage_lims['LT']
    return vLT + (T - LT) / (RT - LT) * (vRT - vLT)

def max_scanning_range(T, RT, LT, voltage_lims: dict, scalings: dict, axis: str):
    cRT = scalings[axis]['RT']
    cLT = scalings[axis]['LT']
    return voltage(T, RT, LT, voltage_lims) * (cLT + (T - LT) / (RT - LT) * (cRT - cLT))


# +
# Scaling constants
RT_XY_SCALING = 3 / 0.2773 # C_xy(T_R) in um/V 
LT_XY_SCALING = 3 / 1.042 # C_xy(T_L) in um/V
RT_Z_SCALING = 0.02 / 0.043 # C_z(T_R) in um/V
LT_Z_SCALING = 0.02 / 0.1125 # C_z(T_L) in um/V

# Temperature constants
RT = 295 # Kelvin
LT = 11.922 # Kelvin


voltage_lims_xy = {
    'RT': 4,  # Voltage at RT
    'LT': 10   # Voltage at LT
}

voltage_lims_xy_qs3 = {
    'RT': 3,  # Voltage at RT
    'LT': 7.5   # Voltage at LT
}

voltage_lims_z = {
    'RT': 6.6,  # Voltage at RT
    'LT': 10   # Voltage at LT
}

voltage_lims_z_qs3 = {
    'RT': 6,  # Voltage at RT
    'LT': 9   # Voltage at LT
}

scalings = {
    'xy': {
        'RT': RT_XY_SCALING,
        'LT': LT_XY_SCALING
    },
    'z': {
        'RT': RT_Z_SCALING,
        'LT': LT_Z_SCALING
    }
}

# +
temperatures = np.linspace(1, 310, 100)

interpolatedVoltage_xy = voltage(temperatures, RT, LT, voltage_lims_xy)
interpolatedVoltage_xy_qs3 = voltage(temperatures, RT, LT, voltage_lims_xy_qs3)
interpolatedVoltage_z = voltage(temperatures, RT, LT, voltage_lims_z)
interpolatedVoltage_z_qs3 = voltage(temperatures, RT, LT, voltage_lims_z_qs3)
max_scanning_range_xy = max_scanning_range(temperatures, RT, LT, voltage_lims_xy, scalings, 'xy')
max_scanning_range_xy_qs3 = max_scanning_range(temperatures, RT, LT, voltage_lims_xy_qs3, scalings, 'xy')
max_scanning_range_z = max_scanning_range(temperatures, RT, LT, voltage_lims_z, scalings, 'z')
max_scanning_range_z_qs3 = max_scanning_range(temperatures, RT, LT, voltage_lims_z_qs3, scalings, 'z')

# +
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
fig.suptitle(r'attocube $xy$-Scanner ANSxy50')
axs[0].plot(temperatures, interpolatedVoltage_xy, color='tab:blue', label='full interpolation')
axs[0].plot(temperatures, interpolatedVoltage_xy_qs3, color='tab:orange', label='with QS3 safety limits', linestyle='--')
axs[1].plot(temperatures, max_scanning_range_xy, label='full interpolation', color='tab:blue')
axs[1].plot(temperatures, max_scanning_range_xy_qs3, label='with QS3 safety limits', color='tab:orange', linestyle='--')

axs[0].set_ylabel('max. Voltage (V)')
axs[0].set_xlim(temperatures[0], temperatures[-1])
axs[0].set_ylim(min(interpolatedVoltage_xy_qs3)*0.9, max(interpolatedVoltage_xy)*1.1)
axs[0].vlines(RT, 0, 15, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)
axs[0].vlines(LT, 0, 15, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)

axs[1].set_xlabel('Temperature (K)')
axs[1].set_ylabel(r'max. Range ($\mu$m)')
axs[1].set_xlim(temperatures[0], temperatures[-1])
axs[1].set_ylim(min(max_scanning_range_xy_qs3)*0.9, max(max_scanning_range_xy)*1.1)
axs[1].vlines(RT, 0, 100, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)
axs[1].vlines(LT, 0, 100, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)

axs[1].legend(frameon=False, loc='lower center')

plt.tight_layout()
plt.show()

# +
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
fig.suptitle(r'attocube $z$-Stepper (fine-positioning mode) ANPz51')
axs[0].plot(temperatures, interpolatedVoltage_z, color='tab:blue', label='full interpolation')
axs[0].plot(temperatures, interpolatedVoltage_z_qs3, color='tab:orange', linestyle='--', label='with QS3 safety limits')
axs[0].set_xlim(temperatures[0], temperatures[-1])
axs[1].plot(temperatures, max_scanning_range_z, color='tab:blue', label='full interpolation')
axs[1].plot(temperatures, max_scanning_range_z_qs3, color='tab:orange', linestyle='--', label='with QS3 safety limits' )

axs[0].set_ylabel('max. Voltage (V)')
axs[0].set_xlim(temperatures[0], temperatures[-1])
axs[0].set_ylim(min(interpolatedVoltage_z_qs3)*0.9, max(interpolatedVoltage_z)*1.1)
axs[0].vlines(RT, 0, 15, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)
axs[0].vlines(LT, 0, 15, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)

axs[1].set_xlabel('Temperature (K)')
axs[1].set_ylabel(r'max. Range ($\mu$m)')

axs[1].set_ylim(min(max_scanning_range_z_qs3)*0.9, max(max_scanning_range_z)*1.1)
axs[1].vlines(RT, 0, 100, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)
axs[1].vlines(LT, 0, 100, linestyles='dashed', color='k', zorder=-1, alpha=.3, linewidth=1)

axs[1].legend(frameon=False, loc='lower center')

plt.tight_layout()
plt.show()
# -

converstion_factor_xy = interpolatedVoltage_xy / max_scanning_range_xy
converstion_factor_xy_qs3 = interpolatedVoltage_xy_qs3 / max_scanning_range_xy_qs3
converstion_factor_z = interpolatedVoltage_z / max_scanning_range_z
converstion_factor_z_qs3 = interpolatedVoltage_z_qs3 / max_scanning_range_z_qs3

# +
fig, axs = plt.subplots(2, 1, figsize=(5, 6), sharex=True)
fig.suptitle('Inverse Scaling Factors in QS3')
axs[0].set_title(r'$xy$-Scanner ANSxy50')
axs[0].plot(temperatures, converstion_factor_xy, label='XY', color='tab:purple')
axs[0].set_ylabel(r'$C_{xy}(T)^{-1}$ (V/$\mu$m)')
axs[0].set_xlim(temperatures[0], temperatures[-1])
axs[0].set_ylim(min(converstion_factor_xy_qs3)*0.9, max(converstion_factor_xy)*1.1)
axs[0].plot((RT, LT), (1/RT_XY_SCALING, 1/LT_XY_SCALING), 'o', color='k', markersize=5, label='Scaling Factors')

axs[1].set_title(r'$z$-Stepper ANPz51')
axs[1].plot(temperatures, converstion_factor_z, label='Z', color='tab:purple')
axs[1].set_xlabel('Temperature (K)')
axs[1].set_ylabel(r'$C_{z}(T)^{-1}$ (V/$\mu$m)')
axs[1].set_ylim(min(converstion_factor_z_qs3)*0.9, max(converstion_factor_z)*1.1)
axs[1].plot((RT, LT), (1/RT_Z_SCALING, 1/LT_Z_SCALING), 'o', color='k', markersize=5)

plt.tight_layout()
plt.show()
# -


