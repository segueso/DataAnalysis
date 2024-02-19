import os
import sys
import uncertainties

import numpy as np
from scipy.optimize import curve_fit
from copy import deepcopy

sys.path.append('..')
from analysis import Analysis, AnalError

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
    a.bnv = (a.data[f'odmr:resonanceFrequency{peak}']) - np.mean(a.data[f'odmr:resonanceFrequency{peak}'])/gamma
    if ret: 
        return a.bnv
    
def unit_nv(theta_nv: float, phi_nv: float):
    t_rad = np.radians(theta_nv)
    p_rad = np.radians(phi_nv)
    e_nv = tuple(np.sin(t_rad) * np.cos(p_rad),
                 np.sin(t_rad) * np.sin(p_rad),
                 np.cos(t_rad))
    return e_nv

def b_xyz(a: Analysis, theta_nv: float, phi_nv: float):
    if a.bnv is not None:
        rows, cols = np.shape(a.bnv)
        b_lab = np.zeros((rows, cols, 3)) 
        nv_x, nv_y, nv_z = unit_nv(theta_nv, phi_nv)

        bnv_ft = np.fft.fftshift(np.fft.fft2(a.bnv))
        b_tilde = []
        [b_tilde.append(np.zeros(np.shape(bnv_ft), dtype="complex_")) for i in range(3)]
        
        b = None
        machine_eps = 1e-10
    else:
        raise AnalError('Unknown magnetic field on NV axis. Compute it using the method b_nv() from reconstruction.py')
    return b_lab

def calc_Bxyz(b_nv=None, dx=None, dy=None, nv_x=0, nv_y=0, nv_z=0):
    x_num, y_num = np.shape(b_nv)

    bft = np.fft.fftshift(np.fft.fft2(b_nv))

    bxft = np.zeros(np.shape(bft), dtype="complex_")
    byft = np.zeros(np.shape(bft), dtype="complex_")
    bzft = np.zeros(np.shape(bft), dtype="complex_")
    B = np.zeros((x_num, y_num, 3))     # the not cropped version
    machine_eps = 0.0000000001
    KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(x_num, d=dx)) + machine_eps  # machine epsilon
    KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(y_num, d=dy)) + machine_eps  # machine epsilon
    for x in range(x_num):
        kx = KX[x]
        for y in range(y_num):
            ky = KY[y]
            k = np.sqrt(kx**2 + ky**2)
            bxft[x][y] = -1j*kx*bft[x][y]/(-1j*nv_x*kx -1j*nv_y*ky + nv_z*k)
            byft[x][y] = -1j*ky*bft[x][y]/(-1j*nv_x*kx -1j*nv_y*ky + nv_z*k)
            bzft[x][y] = k*bft[x][y]/(-1j*nv_x*kx -1j*nv_y*ky + nv_z*k)
    # convert FT of b back to real space
    bx = np.real(np.fft.ifft2(np.fft.ifftshift(bxft)))
    by = np.real(np.fft.ifft2(np.fft.ifftshift(byft)))
    bz = np.real(np.fft.ifft2(np.fft.ifftshift(bzft)))

    B[:, :, 0] = np.real(bx)
    B[:, :, 1] = np.real(by)
    B[:, :, 2] = np.real(bz)
    return B