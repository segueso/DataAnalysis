import h5py
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit
from copy import deepcopy

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment

lorentzian = lambda x, I, x0, gamma:1 - I * (gamma / 2)**2 / ((x - x0)**2 + (gamma / 2)**2)
HFLorentzian = lambda x, I0, x0, gamma0, I1, gamma1: 1 - I0 * (gamma0 / 2)**2 / ((x - x0)**2 + (gamma0 / 2)**2) - I1 * (gamma1 / 2)**2 / ((x - (x0+3e6))**2 + (gamma1 / 2)**2)
twoToneLorentzian = lambda x, I0, x0, gamma0, I1, gamma1, I2, gamma2: lorentzian(x, I0, x0, gamma0) + lorentzian(x, I1, x0+3e6, gamma1) + lorentzian(x, I2, x0-3e6, gamma2) - 2

class Analysis():
    def __init__(self, exp: Experiment):
        self._spectra = exp.exp_data # raw spectra
        self._original = exp.data # qs3 fits
        self._shape = exp.shape # initial shape
        self._extent = exp.get_extent()
        self._steps = (exp.dx*1e6, exp.dy*1e6)
        self._freq = exp.exp_dict['frequency']
        self._sig = exp.exp_dict['sig']
        self._ref = exp.exp_dict['ref']
        self._contrast = exp.exp_dict['contrast']
        self._keys = exp.data.keys()

        self.data = self._original.copy() # will change after crop
        self.extent = deepcopy(self._extent) # will change after crop
        self.shape = deepcopy(self._shape) # will change after crop
        self.newFit = None

        self.saveData = False
        self.savePlots = False

    def __fails(self, data: np.ndarray):
        nans = []
        for i in range(len(data)):
            for j in range(len(data[i])):
                if np.isnan(data[i][j]):
                    nans.append((i,j))
        print('Missing pixels: ', len(nans))
        return nans
    
    def __averaged_guess(self, peak: int=0):
        guess = np.zeros((self.shape[0], self.shape[1], 3))

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                guess[i, j][0] = self.mean_neighbors((i, j), self.data[f'odmr:contrast{peak}'])
                guess[i, j][1] = self.mean_neighbors((i, j), self.data[f'odmr:resonanceFrequency{peak}'])
                guess[i, j][2] = self.mean_neighbors((i, j), self.data[f'odmr:FWHM{peak}'])
         
        return guess

    def __save(self):
        pass

    def updateDataPath(self, path: str = None):
        pass

    def save(self, save: bool):
        self.saveData = save
        pass

    def reset_original(self):
        self.data = self._original.copy()
        self.extent = deepcopy(self._extent)
        self.shape = deepcopy(self._shape)

    def get_lines(self):
        return (0, self.shape[0], 0, self.shape[1])

    def crop_scan(self, axis: int, end: bool = True, line: int = None):
        """Truncates the scan data when the measurement was interrupted before finishing

        Args:
            axis (int): 0 for x, 1 for y
            end (bool, optional): If set to True, data will be truncated at the end, otherwise at the beginning. Defaults to True.
            line (int, optional): Limit of truncation. Defaults to None.

        Raises:
            ValueError: if user provides an integer other than 0 and 1 as axis argument
        """
        if line is not None:
            extent = list(self.extent)
            shape = list(self.shape)
            if axis not in (0, 1):
                raise ValueError("Invalid axis value. It should be 0 or 1.")
            
            if axis == 0:
                # cropping data along x
                if end:
                    for key in self.data:
                        self.data[key] = self.data[key][:line, :]
                    extent[1] = self.extent[0] + self._steps[0]*(line-1)
                    shape[0] = line
                else:
                    for key in self.data:
                        self.data[key] = self.data[key][line:, :]
                    extent[0] = self._steps[0]*(line-1)
                    shape[0] = self.shape[0]-line
            elif axis == 1:
                # cropping data along y
                if end:
                    for key in self.data:
                        self.data[key] = self.data[key][:, :line]
                    extent[3] = self.extent[2] + self._steps[1]*(line-1)
                    shape[1] = line
                else:
                    for key in self.data:
                        self.data[key] = self.data[key][:, line:]
                    extent[3] = self._steps[1]*(line-1)
                    shape[1] = self.shape[1]-line
            self.extent = tuple(extent)
            self.shape = tuple(shape)
        
    def crop(self, px: tuple, cut: int=1):
        row = px[0]
        column = px[1]
        if cut == 0:
            return self._freq[row, column], self._contrast[row, column]
        else:
            return self._freq[row, column][cut:-cut], self._contrast[row, column][cut:-cut]

    def random_ommit(self, N: int, f: np.ndarray = None, c: np.ndarray = None):
        """randomly ommit N points in a spectrum and frequency arrays"""
        if f is not None and c is not None:
            kick = np.random.choice(len(c), N, replace=False)
            ret_data = np.delete(c, kick)
            ret_freq = np.delete(f, kick)
        # else:
        #     kick = np.random.choice(len(self._contrast), N, replace=False)
        #     ret_data = np.delete(self._contrast, kick)
        #     ret_freq = np.delete(self._freq, kick)
        return ret_freq, ret_data

    def rolling(self, data: np.ndarray, window: int=3):
        """Generates rolling average over an array (default along axis 0), 
        of a given window size

        Args:
            data (np.ndarray): 1-dim array of length n
            window (int, optional): rolling average size. Defaults to 3.

        Returns:
            np.ndarray: averaged data of length n, concatenated with the 
                        original data points at the boundaries
        """
        n = len(data)
        i = int(window//2)
        kernel = []

        for j in range(0, (n+1-window)):
            k = j + window
            kernel.append(np.sum(data[j:k])/window)

        rolled = np.concatenate((data[:i], np.asarray(kernel), data[-i:]))

        return rolled

    def mean_neighbors(self, pt: tuple, data: np.ndarray):
        """Computes the average of the neighboring pixels, handling special cases
        like boundaries and up to two consecutive failed fits.
        Use only in case of little failed fits.

        Args:
            pt (tuple): xy coordinate in scan where fit failed
            a (np.ndarray): 2 dim. data set

        Returns:
            float: value of missing pixel
        """
        av = []
        row, col = pt
        rows, cols = data.shape

        for i, j in [(row-1, col), (row+1, col), (row, col-1), (row, col+1)]:
            if 0 <= i < rows and 0 <= j < cols and not np.isnan(data[i, j]):
                av.append(data[i, j])

        return np.mean(av)

    
    def missing_pixels(self):
        pass

    def missing_pixels_HF(self):
        pass

    def missing_pixels_twotone(self):
        pass

    def full_refit(self, attempts: int = 3, cut: int = 2, roll: int = 3, n: int = 5):
        """Multifiltering procedure to assure a succesful fitting of single resonance.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
        """
        guess = self.__averaged_guess()
        freq = np.zeros(self.shape)
        freq_err = np.zeros_like(freq)
        fwhm = np.zeros(self.shape)
        fwhm_err = np.zeros_like(fwhm)
        contrast = np.zeros(self.shape)
        contrast_err = np.zeros_like(contrast)

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        popt, pcov = curve_fit(lorentzian, ff, cc, p0=guess[i, j].tolist())
                        contrast[i, j] = popt[0]
                        freq[i,j] = popt[1]
                        fwhm[i, j] = popt[2]
                        
                        errors = np.sqrt(np.diag(pcov))
                        contrast_err[i, j] = errors[0]
                        freq_err[i, j] = errors[1]
                        fwhm_err[i, j] = errors[2]
                        success = True
                    except Exception as e:
                        print(f'Failed at attempt {k+1}/{attempts}. Retrying. Error: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
        
        self.newFit = {'odmr:resonanceFrequency0': freq,
                       'odmr:resonanceFrequency_err0': freq_err,
                       'odmr:FWHM0': fwhm,
                       'odmr:FWHM_err0': fwhm_err,
                       'odmr:contrast0': contrast,
                       'odmr:contrast_err0': contrast_err}
        
        if self.saveData:
            self.__save()

    def full_refit_HF(self, attempts: int = 3, cut: int = 2, roll: int = 3, n: int = 5):
        """Multifiltering procedure to assure a succesful fitting of HF resolved resonance.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
        """
        guessed = self.__averaged_guess()
        # first peak
        freq0 = np.zeros(self.shape)
        freq0_err = np.zeros_like(freq0)
        fwhm0 = np.zeros(self.shape)
        fwhm0_err = np.zeros_like(fwhm0)
        contrast0 = np.zeros(self.shape)
        contrast0_err = np.zeros_like(contrast0)
        # second peak
        freq1 = np.zeros(self.shape) # std error of freq0
        fwhm1 = np.zeros(self.shape)
        fwhm1_err = np.zeros_like(fwhm1)
        contrast1 = np.zeros(self.shape)
        contrast1_err = np.zeros_like(contrast1)

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        guess = guessed[i, j].tolist()
                        guess.extend([guess[0], guess[2]]) # complete guessed params for 2 res peaks
                        popt, pcov = curve_fit(HFLorentzian, ff, cc, p0=guess)
                        contrast0[i, j] = popt[0]
                        freq0[i,j] = popt[1]
                        fwhm0[i, j] = popt[2]
                        contrast1[i, j] = popt[3]
                        freq1[i,j] = popt[1] + 3e6 # not fitted, constrained
                        fwhm1[i, j] = popt[4]
                        
                        errors = np.sqrt(np.diag(pcov))
                        contrast0_err[i, j] = errors[0]
                        freq0_err[i, j] = errors[1]
                        fwhm0_err[i, j] = errors[2]
                        contrast1_err[i, j] = errors[3]
                        fwhm1_err[i, j] = errors[4]
                        success = True
                    except Exception as e:
                        print(f'Failed at attempt {k+1}/{attempts}. Retrying. Error: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
        
        self.newFit = {'odmr:resonanceFrequency0': freq0,
                       'odmr:resonanceFrequency_err0': freq0_err,
                       'odmr:FWHM0': fwhm0,
                       'odmr:FWHM_err0': fwhm0_err,
                       'odmr:contrast0': contrast0,
                       'odmr:contrast_err0': contrast0_err,
                       'odmr:resonanceFrequency1': freq1,
                       'odmr:resonanceFrequency_err1': freq0_err,
                       'odmr:FWHM1': fwhm1,
                       'odmr:FWHM_err1': fwhm1_err,
                       'odmr:contrast1': contrast1,
                       'odmr:contrast_err1': contrast1_err}
        
        if self.saveData:
            self.__save()

    def full_refit_twotone(self, attempts: int = 3, cut: int = 2, roll: int = 3, n: int = 5):
        """Multifiltering procedure to assure a succesful fitting of two-tone-driven resonance, with a full spectrum, i.e. 3 resonances.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
        """
        guessed = self.__averaged_guess(peak=1)
        # denominations follow QS3 convention fltr
        # left peak
        freq0 = np.zeros(self.shape) # std error of freq1
        fwhm0 = np.zeros(self.shape)
        fwhm0_err = np.zeros_like(fwhm0)
        contrast0 = np.zeros(self.shape)
        contrast0_err = np.zeros_like(contrast0)
        # central peak
        freq1 = np.zeros(self.shape) 
        freq1_err = np.zeros_like(freq1)
        fwhm1 = np.zeros(self.shape)
        fwhm1_err = np.zeros_like(fwhm1)
        contrast1 = np.zeros(self.shape)
        contrast1_err = np.zeros_like(contrast1)
        # right peak
        freq2 = np.zeros(self.shape) # std error of freq1
        fwhm2 = np.zeros(self.shape)
        fwhm2_err = np.zeros_like(fwhm2)
        contrast2 = np.zeros(self.shape)
        contrast2_err = np.zeros_like(contrast2)

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        guess = guessed[i, j].tolist()
                        guess.extend([guess[0]/2, guess[2], guess[0]/2, guess[2]]) # complete guessed params for 2 res peaks
                        popt, pcov = curve_fit(twoToneLorentzian, ff, cc, p0=guess)
                        # central peak values
                        contrast1[i, j] = popt[0]
                        freq1[i,j] = popt[1]
                        fwhm1[i, j] = popt[2]
                        # right peak values
                        contrast2[i, j] = popt[3]
                        freq2[i,j] = popt[1] + 3e6 # not fitted, constrained
                        fwhm2[i, j] = popt[4]
                        # left peak values
                        contrast0[i, j] = popt[5]
                        freq0[i,j] = popt[1] - 3e6 # not fitted, constrained
                        fwhm0[i, j] = popt[6]
                        
                        errors = np.sqrt(np.diag(pcov))
                        # central peak
                        contrast1_err[i, j] = errors[0]
                        freq1_err[i, j] = errors[1]
                        fwhm1_err[i, j] = errors[2]
                        # right peak
                        contrast2_err[i, j] = errors[3]
                        fwhm2_err[i, j] = errors[4]
                        # left peak
                        contrast0_err[i, j] = errors[3]
                        fwhm0_err[i, j] = errors[4]
                        success = True
                    except Exception as e:
                        print(f'Failed at attempt {k+1}/{attempts}. Retrying. Error: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
        
        self.newFit = {'odmr:resonanceFrequency0': freq0,
                       'odmr:resonanceFrequency_err0': freq1_err,
                       'odmr:FWHM0': fwhm0,
                       'odmr:FWHM_err0': fwhm0_err,
                       'odmr:contrast0': contrast0,
                       'odmr:contrast_err0': contrast0_err,
                       'odmr:resonanceFrequency1': freq1,
                       'odmr:resonanceFrequency_err1': freq1_err,
                       'odmr:FWHM1': fwhm1,
                       'odmr:FWHM_err1': fwhm1_err,
                       'odmr:contrast1': contrast1,
                       'odmr:contrast_err1': contrast1_err, 
                       'odmr:resonanceFrequency2': freq2,
                       'odmr:resonanceFrequency_err2': freq1_err,
                       'odmr:FWHM2': fwhm2,
                       'odmr:FWHM_err2': fwhm2_err,
                       'odmr:contrast2': contrast2,
                       'odmr:contrast_err2': contrast2_err}
        
        if self.saveData:
            self.__save()
    # this method is still buggy and requires attention
    def rectify_fit(self, data: np.ndarray):
        rows, cols = data.shape
        faults = []

        for row in range(1, rows - 1):
            for col in range(1, cols - 1):
                ref = data[row, col]
                neighbors = [data[row-1, col], data[row+1, col], data[row, col-1], data[row, col+1]]
                
                if any(neighbor - ref >= 3e6 for neighbor in neighbors):
                    faults.append((row, col))
                    data[row, col] = ref - 3e6
                elif any(neighbor - ref <= -3e6 for neighbor in neighbors):
                    faults.append((row, col))
                    data[row, col] = ref + 3e6
        return data, faults

    def guess(self, peak: int=0):
        return self.__averaged_guess(peak)
    
    def get_fails(self, data: np.ndarray):
        return self.__fails(data)

    
def normalize(data: np.ndarray):
    """Normalizaion of NV fluorescence in case of missing reference trace

    Args:
        data (np.ndarray): _description_

    Returns:
        _type_: _description_
    """
    norm_data = data / np.mean(data[:11])
    return norm_data

def ommit(data: np.ndarray, frequency: np.ndarray, points: tuple):
    """ommit explicit points in a data array and its corresponding frequency array.
    Use only for small amount of points"""
    ret_data = data.tolist()
    ret_freq = frequency.tolist()
    print(len(ret_data))
    for i in points:
        print(i)
        ret_data.pop(i)
        ret_freq.pop(i)
    return np.asarray(ret_data), np.asarray(ret_freq)