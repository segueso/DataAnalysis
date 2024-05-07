import os
import sys
import uncertainties

import numpy as np
from scipy.optimize import curve_fit
from copy import deepcopy

sys.path.append('..')
from analysis import Analysis, AnalysisError

GAMMA_E = 28.024951e9 # Hz/T


def bnv(a: Analysis, gamma: float=GAMMA_E, peak: int=0, ret: bool=False):
    """Computes the magnetic field strenght on the NV axis. Computation can be done even if the gyromagnetic ratio scales due to misalignment of the bias field.

    Args:
        a (Analysis): measurement data, accessed via the Analysis class.
        gamma (float, optional): effective gyromagnetic ratio, in case of a misaligned bias field. Defaults to GAMMA_E, for perfect ZF splitting
        peak (int, optional): peak to be used to compute the field on the NV axis. Defaults to 0.
        ret (bool, optional): if set to true returns the computed numpy.ndarray. Defaults to False.

    Returns:
        numpy.ndarray: computed magnetic field strength on the NV axis. Has the size of the loaded experiment data
    """
    a.bnv = (a.data[f'odmr:resonanceFrequency{peak}'] - np.mean(a.data[f'odmr:resonanceFrequency{peak}']))/gamma
    if ret: 
        return a.bnv
    
def unit_nv(theta_nv: float, phi_nv: float):
    """Generates a unit vector in the direction of the NV axis, given the polar and azimuthal angles in degrees.

    Args:
        theta_nv (float): angle between the NV axis and the z-axis, degrees
        phi_nv (float): angle between the projection of the NV axis on the xy-plane and the x-axis, degrees

    Returns:
        float, float, float: x, y, z components of the unit vector in the direction of the NV axis
    """
    t_rad = np.radians(theta_nv)
    p_rad = np.radians(phi_nv)
    return np.sin(t_rad) * np.cos(p_rad), np.sin(t_rad) * np.sin(p_rad), np.cos(t_rad)

def b_xyz(a: Analysis, theta_nv: float=0, phi_nv: float=0):
    """Computes the magnetic field in the lab frame, given the magnetic field on the NV axis and the orientation of the NV axis.

    Args:
        a (Analysis): measurement data, accessed via the Analysis class.
        theta_nv (float, optional): nv axis polar angle, in degrees. Defaults to 0.
        phi_nv (float, optional): nv axis azimuthal angle, in degrees. Defaults to 0.

    Raises:
        AnalysisError: if the magnetic field on the NV axis is not computed yet.

    Returns:
        numpy.ndarray: magnetic field in the lab frame, has the size of the loaded experiment data
    """
    if a.bnv is not None:
        rows, cols = np.shape(a.bnv)
        b_lab = np.zeros((rows, cols, 3)) 
        nv_x, nv_y, nv_z = unit_nv(theta_nv, phi_nv)
        machine_eps = 1e-10

        bnv_ft = np.fft.fftshift(np.fft.fft2(a.bnv)) # fft nv projection
        b_ft = [] # fft lab projection
        [b_ft.append(np.zeros(np.shape(bnv_ft), dtype="complex_")) for i in range(3)]

        kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(rows, d=a._steps[0])) + machine_eps
        ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(cols, d=a._steps[1])) + machine_eps
        
        for r in range(rows):
            for c in range(cols):
                k = np.sqrt(kx[r]**2 + ky[c]**2)
                b_ft[0][r][c] = -1j * kx[r] * bnv_ft[r][c]/(-1j*nv_x*kx[r] - 1j*nv_y*ky[c] + nv_z*k)
                b_ft[1][r][c] = -1j * ky[c] * bnv_ft[r][c]/(-1j*nv_x*kx[r] - 1j*nv_y*ky[c] + nv_z*k)
                b_ft[2][r][c] = k * bnv_ft[r][c]/(-1j*nv_x*kx[r] - 1j*nv_y*ky[c] + nv_z*k)

        for i in range(3):
            b_lab[:, :, i] = np.real(np.fft.ifft2(np.fft.ifftshift(b_ft[i])))
        
        return b_lab
    
    else:
        raise AnalysisError('Unknown magnetic field on NV axis. Compute it using the method b_nv() from reconstruction.py')
