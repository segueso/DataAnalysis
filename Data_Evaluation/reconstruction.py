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
        raise AnalysisError('Unknown magnetic field on NV axis. Compute it using the method bnv() from reconstruction.py')

### not adapted yet
class Image:
    # some basic image modifications used for prepping data for FTs in the B <-> J conversions
    def __init__(self, img):
        self.img = np.array(img)  # a 2d array
        self.img_backup = np.copy(self.img)  # for when self.img gets manipulated
        self.x, self.y = np.shape(self.img)
        self.x_backup, self.y_backup = np.shape(self.img)

    def reset(self):
        self.img = np.copy(self.img_backup)
        self.x, self.y = self.x_backup, self.y_backup

    def periodic(self, n=3):
        n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        new_img = np.empty((n*self.x, n*self.y))
        for i in range(n):
            for j in range(n):
                new_img[i*self.x:(i+1)*self.x, j*self.y:(j+1)*self.y] = np.copy(self.img)
        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def reflect(self):
        new_img = np.empty((3*self.x, 3*self.y))
        new_img[1*self.x:2*self.x, 1*self.y:2*self.y] = np.copy(self.img)
        new_img[0*self.x:1*self.x, 1*self.y:2*self.y] = np.copy(np.flipud(self.img))  # left side middle
        new_img[2*self.x:3*self.x, 1*self.y:2*self.y] = np.copy(np.flipud(self.img))  # right side middle
        new_img[1*self.x:2*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(self.img))  # bottom middle
        new_img[1*self.x:2*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(self.img))  # top middle
        new_img[0*self.x:1*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # bottom left
        new_img[2*self.x:3*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # top right
        new_img[2*self.x:3*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # bottom right
        new_img[0*self.x:1*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # top left
        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def expand(self):
        # takes the edge point and extends it in all directions
        new_img = np.zeros((3*self.x, 3*self.y))
        new_img[1*self.x:2*self.x, 1*self.y:2*self.y] = np.copy(self.img)

        tempImg = np.copy(self.img)

        new_img[1*self.x:2*self.x, 0*self.y:1*self.y] = np.tile(tempImg[:, 0], (self.y, 1)).transpose()     # top
        new_img[1*self.x:2*self.x, 2*self.y:3*self.y] = np.tile(tempImg[:, -1], (self.y, 1)).transpose()    # bottom
        new_img[0*self.x:1*self.x, 1*self.y:2*self.y] = np.tile(tempImg[0, :], (self.x, 1))                 # left
        new_img[2*self.x:3*self.x, 1*self.y:2*self.y] = np.tile(tempImg[-1, :], (self.x, 1))                # right

        new_img[0*self.x:1*self.x, 0*self.y:1*self.y] = np.full((self.x, self.y), tempImg[0][0])            # bottom left
        new_img[2*self.x:3*self.x, 2*self.y:3*self.y] = np.full((self.x, self.y), tempImg[-1][-1])          # top right
        new_img[2*self.x:3*self.x, 0*self.y:1*self.y] = np.full((self.x, self.y), tempImg[-1][0])           # bottom right
        new_img[0*self.x:1*self.x, 2*self.y:3*self.y] = np.full((self.x, self.y), tempImg[0][-1])           # top left

        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def crop_back(self, n=3):
        # assumes a nxn version as the img, and you want the 1x1 version from the middle back
        n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        if self.x % n != 0 or self.y % n != 0:
            print('WARNING: Data might be lost during crop.')
        self.x = int(self.x/n)
        self.y = int(self.y/n)
        lower = int((n-1)/2)
        higher = int((n+1)/2)
        self.img = self.img[lower*self.x:higher*self.x, lower*self.y:higher*self.y]

def Mxyz(Mx,My,Mz,t,z,steps,theta,phi):
    # constant
    mu0 = 4*np.pi*1e-7 #V·s/(A·m)
    muB = 9.274009994*1e-24 #[J/T]
    machine_eps = 0.00001   

    if t == 0:
        Mx = Mx * muB * 1e18
        My = My * muB * 1e18
        Mz = Mz * muB * 1e18
    else:
        Mx = Mx * muB * 1e27
        My = My * muB * 1e27
        Mz = Mz * muB * 1e27

    imgMx = Image(Mx)
    imgMx.reflect()
    imgMx = imgMx.img

    imgMy = Image(My)
    imgMy.reflect()
    imgMy = imgMy.img

    imgMz = Image(Mz)
    imgMz.reflect()
    imgMz = imgMz.img

    xsteps, ysteps = np.shape(imgMx)

    # compute FT Mxft Myft Mzft
    Mxft = np.fft.fftshift(np.fft.fft2(imgMx))
    Myft = np.fft.fftshift(np.fft.fft2(imgMy))
    Mzft = np.fft.fftshift(np.fft.fft2(imgMz))

    # compute FT grids
    KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(xsteps, d=steps)) + machine_eps  
    KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ysteps, d=steps)) + machine_eps
    kx, ky = np.meshgrid(KX, KY) 
    k = np.sqrt(kx**2 + ky**2)
    ke = np.sqrt(kx**2 + ky**2 + machine_eps**2)

    #g function
    if t == 0:
        g = mu0 / 2 * np.exp(-ke * z)
    else:
        g = mu0 * t/2 * ((1-np.exp(-ke*t))/(ke*t)) * np.exp(-ke * z) # High-speed domain wall racetracks in a magnetic insulator
    
    Mkft = kx * Mxft + ky * Myft
    Bxft = g * (-kx * Mkft / ke - 1j * kx * Mzft)
    Byft = g * (-ky * Mkft / ke - 1j * ky * Mzft)
    Bzft = g * (-1j * Mkft + ke * Mzft)


    Bnvft = np.sin(theta)*np.cos(phi)*Bxft + np.sin(theta)*np.sin(phi)*Byft + np.cos(theta)*Bzft

    Bx = Image(np.fft.ifft2(np.fft.ifftshift(Bxft)))
    Bx.crop_back()
    Bx = Bx.img
    Bx = np.real(Bx)

    By = Image(np.fft.ifft2(np.fft.ifftshift(Byft)))
    By.crop_back()
    By = By.img
    By = np.real(By)

    Bz = Image(np.fft.ifft2(np.fft.ifftshift(Bzft)))
    Bz.crop_back()
    Bz = Bz.img
    Bz = np.real(Bz)

    Bnv = Image(np.fft.ifft2(np.fft.ifftshift(Bnvft)))
    Bnv.crop_back()
    Bnv = Bnv.img
    Bnv = np.real(Bnv)

    return Bx,By,Bz,Bnv

def Whanning(lambda_val,KX,KY):
    lambdax = lambda_val
    lambday = lambda_val

    kmaxx = 2 * np.pi / lambdax  # (1/m) reconstruction window parameter
    kmaxy = 2 * np.pi / lambday  # (1/m) reconstruction window parameter

    kmod = np.sqrt((KX / kmaxx) ** 2 + (KY / kmaxy) ** 2)
    kmod = np.minimum(kmod, 1)  # window is zero when k>kmax
    W = np.cos(np.pi / 2 * kmod) ** 2

    return W

def Mz(theta, phi, z, t, bnv, dx, dy):
    # Constant
    mu0 = 4*np.pi*1e-7 #V·s/(A·m)
    muB = 9.274009994*1e-24 #[J/T]
    machine_eps = 0.00001   # to deal with dividing by zero errors
    bnv_img = Image(bnv)
    bnv_img.reflect()
    bnv = bnv_img.img

    # compute FT Bnv
    bnvft = np.fft.fftshift(np.fft.fft2(bnv))

    # compute FT grids
    xsteps, ysteps = np.shape(bnv)
    # np.fft.fftfreq and np.fft.fftshift match the exact matlab code (double checked)
    # fftfreq = [0, 1, ...,   n/2-1,     -n/2, ..., -1] / (d*n)   if n is even
    # fftfreq = [0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1] / (d*n)   if n is odd
    KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(xsteps, d=dx)) + machine_eps  # machine epsilon
    KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ysteps, d=dy)) + machine_eps  # machine epsilon
    # kx, ky = np.meshgrid(KX, KY, indexing='xy')
    kx, ky = np.meshgrid(KY, KX, indexing='xy')

    k = np.sqrt(kx**2 + ky**2)
    ke = np.sqrt(kx**2 + ky**2 + machine_eps**2)

    #g function
    if t == 0:
        g = mu0 / 2 * np.exp(-ke * z)
    else:
        g = mu0/2 * (1-np.exp(-ke*t)) / (t*ke) * np.exp(-ke*z)  
    
    # eta function
    # eta = mu0 * np.sinh(k * t/2) * np.exp(-k * z)
    # Mzft_1 = - k * bnvft / (eta * (1j * kx * np.sin(theta) * np.cos(phi) + 1j * ky * np.sin(theta) * np.sin(phi) - k * np.co

    Bzft = - ke * bnvft / (1j * kx * np.sin(theta) * np.cos(phi) + 1j * ky * np.sin(theta) * np.sin(phi) - ke * np.cos(theta))
    Mzft = Whanning(z,kx,ky) * Bzft / (g * ke)

    Mz = Image(np.fft.ifft2(np.fft.ifftshift(Mzft)))
    Mz.crop_back()
    Mz = Mz.img

    Mz = Mz - np.median(Mz[:, :])
    Mz = np.real(Mz) / muB / 1e18
    return Mz

def Mxy(theta, phi, z, t, bnv, dx, dy):
    # Constant
    mu0 = 4*np.pi*1e-7 #V·s/(A·m)
    muB = 9.274009994*1e-24 #[J/T]
    machine_eps = 0.00001   # to deal with dividing by zero errors

    bnv_img = Image(bnv)
    bnv_img.reflect()
    bnv = bnv_img.img
    
    # compute FT Mx and My
    bnvft = np.fft.fftshift(np.fft.fft2(bnv))

    # compute FT grids
    xsteps, ysteps = np.shape(bnv)
    # np.fft.fftfreq and np.fft.fftshift match the exact matlab code (double checked)
    # fftfreq = [0, 1, ...,   n/2-1,     -n/2, ..., -1] / (d*n)   if n is even
    # fftfreq = [0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1] / (d*n)   if n is odd
    KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(xsteps, d=dx)) + machine_eps  # machine epsilon
    KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ysteps, d=dy)) + machine_eps  # machine epsilon
    # ky, kx = np.meshgrid(KX, KY, indexing='ij')
    # kx, ky = np.meshgrid(KX, KY, indexing='xy')
    kx, ky = np.meshgrid(KY, KX, indexing='xy')

    k = np.sqrt(kx**2 + ky**2)
    ke = np.sqrt(kx**2 + ky**2 + machine_eps**2)

    #g function
    if t == 0:
        g = mu0 / 2 * np.exp(-ke * z)
    else:
        g = mu0/2 * (1-np.exp(-ke*t)) / (t*ke) * np.exp(-ke*z)

    Bzft = - ke * bnvft / (1j * kx * np.sin(theta) * np.cos(phi) + 1j * ky * np.sin(theta) * np.sin(phi) - ke * np.cos(theta))
    Mxft = 1j * kx * Whanning(z*0.8,kx,ky) * Bzft / (g * ke**2)
    Myft = 1j * ky * Whanning(z*0.8,kx,ky) * Bzft / (g * ke**2)

    Mx = Image(np.fft.ifft2(np.fft.ifftshift(Mxft)))
    Mx.crop_back()
    Mx = Mx.img

    My = Image(np.fft.ifft2(np.fft.ifftshift(Myft)))
    My.crop_back()
    My = My.img

    Mx = Mx -np.median(Mx [:,:])
    My = My -np.median(My [:,:])

    Mx = np.real(Mx) / muB / 1e18 
    My = np.real(My) / muB / 1e18 

    return Mx,My