import h5py
import json
import os
import sys
import uncertainties

import numpy as np
from scipy.optimize import curve_fit
from copy import deepcopy

sys.path.append('..') # look for modules in parent directory
from load_exp import Experiment

# Calibration of stages (from calibration grid TGQ1). More details in documentation.
RT = 295 # K
# RT_Z_SCALING = 0.75*0.02/0.032 # um/V
RT_Z_SCALING = 0.02 / 0.043 # um/V
# RT_XY_SCALING = 7.5*3/2.08 # um/V
RT_XY_SCALING = 3 / 0.2773 # um/V
V_RT = 4 # V, max Voltage at RT w/o gain (QS3: 3V)
V_Z_RT = 6.6 # V, max Voltage at RT for Z stage (range+center) w/o gain (QS3: 6V)

LT = 11.922 # K
# LT_Z_SCALING = 0.08*0.02/0.009 # um/V
LT_Z_SCALING = 0.02 / 0.1125 # um/V
# LT_XY_SCALING = 1.2*3/1.25 # um/V
LT_XY_SCALING = 3 / 1.042 # um/V
V_LT = 10 # V, max Voltage at LT w/o gain (QS3: 7.5V)
V_Z_LT = 10 # V, max Voltage at LT for Z stage (range+center) w/o gain (QS3: 9V)

#order of arguments: freq, contrast, res, fwhm
lorentzian = lambda x, I, x0, gamma: 1 - I * (gamma / 2)**2 / ((x - x0)**2 + (gamma / 2)**2)
HFLorentzian = lambda x, I0, x0, gamma0, I1, gamma1: 1 - I0 * (gamma0 / 2)**2 / ((x - x0)**2 + (gamma0 / 2)**2) - I1 * (gamma1 / 2)**2 / ((x - (x0+3e6))**2 + (gamma1 / 2)**2)
twoToneLorentzian = lambda x, I0, x0, gamma0, I1, gamma1, I2, gamma2: lorentzian(x, I0, x0, gamma0) + lorentzian(x, I1, x0+3e6, gamma1) + lorentzian(x, I2, x0-3e6, gamma2) - 2

class AnalysisError(Exception):
    pass

class Analysis():
    def __init__(self, exp: Experiment):
        self._spectra = exp.exp_data # raw spectra
        self._original = exp.data # qs3 fits
        self._shape = exp.shape # initial shape
        self._extent = exp.get_extent() # (m)
        self._steps = (exp.dx, exp.dy) # (m)
        if len(exp.exp_dict) > 0: # check if there is any data
            self._freq = exp.exp_dict['frequency']
            self._sig = exp.exp_dict['sig']
            if 'ref' in exp.exp_dict:
                self._ref = exp.exp_dict['ref']
            else:
                self._ref = None
            if 'contrast' in exp.exp_dict:
                self._contrast = exp.exp_dict['contrast']
            else:
                self._contrast = None
        self._keys = exp.data.keys()
        self._units = exp.imageMeta_data['units']
        self._rect = exp.imageMeta_data['rect']
        self.__create_image(exp)
        # self._extentWarning = False

        self.data = self._original.copy() # will change after crop
        self.extent = deepcopy(self._extent) # will change after crop, (m)
        self.shape = deepcopy(self._shape) # will change after crop
        if exp.refit:
            self.newFit = self.data
        else:
            self.newFit = None

        self.saveData = False
        self.savePath = exp.folder
        self.savePlots = False
        self.temp = 300.0

        self.bnv = None

    ### Private methods
    def __create_image(self, exp: Experiment):
        self.image = {'size': self._rect['size'],
                      'left': exp._left,
                      'right': exp._right,
                      'bottom': exp._bottom,
                      'top': exp._top,
                      'center': self._rect['center']}#,
                    #   'resolution': self._rect['res']} pro never needed

    def __fails(self, data: np.ndarray):
        nans = []
        for i in range(len(data)):
            for j in range(len(data[i])):
                if np.isnan(data[i][j]):
                    nans.append((i,j))
        print('Missing pixels: ', len(nans))
        return nans
    
    def __single_guess(self, peak: int=0, px: tuple=None, dset: int=0):
        row, col = px
        if dset==0:
            contrast = np.clip(self.mean_neighbors((row, col), self.data[f'odmr:contrast{peak}']), 0, 1)
            res = self.mean_neighbors((row, col), self.data[f'odmr:resonanceFrequency{peak}'])
            fwhm = np.clip(self.mean_neighbors((row, col), self.data[f'odmr:FWHM{peak}']), 150e3, abs(self._freq[row, col][-1]-self._freq[row, col][0])*2/3)
            return abs(contrast), abs(res), abs(fwhm)
        elif dset==1:
            contrast = self.mean_neighbors((row, col), self.newFit[f'odmr:contrast{peak}'])
            res = self.mean_neighbors((row, col), self.newFit[f'odmr:resonanceFrequency{peak}'])
            fwhm = self.mean_neighbors((row, col), self.newFit[f'odmr:FWHM{peak}'])
            return abs(contrast), abs(res), abs(fwhm)
        else:
            raise ValueError('Invalid dset value. It should be 0 or 1.')

    def __averaged_guess(self, peak: int=0, dset: int=0):
        """Returns ndarray with guess parameters for a lorentzian peak

        Args:
            peak (int, optional): Resonance peak to gain guess from. Defaults to 0.
            dset (int, optional): Data set to gain guess from. 0: QS3, 1: refitted data. Defaults to 0.

        Returns:
            ndarray: averaged guessed values from nearest neighbors of shape: (Analysis().shape[0], Analysis().shape[1], 3)
        """
        guess = np.zeros((self.shape[0], self.shape[1], 3))

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                guess[i, j][0], guess[i, j][1], guess[i, j][2] = self.__single_guess(peak, (i, j), dset)
        return guess
    
    def __voltage_interpolation(self):
        return V_LT + (self.temp - LT) / (RT - LT) * (V_RT - V_LT)
    
    def __voltage_z_interpolation(self):
        """Interpolates the voltage for the Z stage based on the temperature"""
        return V_Z_LT + (self.temp - LT) / (RT - LT) * (V_Z_RT - V_Z_LT)

    def __xy_range_interpolation(self):
        """Based on QS3 method & Patrick's implementation following official attocube documentation (07.2021). 
        Interpolates based on the voltage limits and their corresponding scan range limits, calibrated manually in the setup.
        """
        rRT = V_RT * RT_XY_SCALING # calibrated range, based on max. voltage
        rLT = V_LT * LT_XY_SCALING 
        vT = self.__voltage_interpolation() # max voltage at current temperature

        return vT * (rLT / V_LT + (self.temp - LT) / (RT - LT) * (rRT / V_RT - rLT / V_LT))
    
    def __z_range_interpolation(self):
        """Based on QS3 method & Patrick's implementation following official attocube documentation (07.2021). 
        Interpolates based on the voltage limits and their corresponding scan range limits, calibrated manually in the setup.
        """
        rRT = V_Z_RT * RT_Z_SCALING # calibrated range, based on max. voltage
        rLT = V_Z_LT * LT_Z_SCALING
        vT = self.__voltage_z_interpolation() # max voltage at current temperature

        return vT * (rLT / V_Z_LT + (self.temp - LT) / (RT - LT) * (rRT / V_Z_RT - rLT / V_Z_LT))
    
    def __outputShape(self, shape: tuple, peaks: int, name='odmr'):
        """generates dict containing numpy.dtype arrays, following the QS3 convention 
        to store refitted data conviniently together with the original one.

        Args:
            shape (tuple): resolution of scan, i.e., number of pixels
            peaks (int, optional): number of peaks in the spectrum. Defaults to 1.
            name (str, optional): experiment name. Defaults to 'odmr'.

        Returns:
            dict: containing data array, filled with 'Nans', numpy.dtype and units for all peaks
        """
        scalar_dtype = []
        scalar_units = []
        for i in range(peaks):
            scalar_dtype.extend([
                (f'{name}:resonanceFrequency{i}', np.float64),
                (f'{name}:resonanceFrequency_err{i}', np.float64),
                (f'{name}:FWHM{i}', np.float64),
                (f'{name}:FWHM_err{i}', np.float64),
                (f'{name}:contrast{i}', np.float64),
                (f'{name}:contrast_err{i}', np.float64),
            ])
            scalar_units.extend(['Hz', 'Hz', 'Hz', 'Hz', '', ''])

        scalar_default = np.full(shape=shape, fill_value=np.nan, dtype=scalar_dtype)

        return {
            'scalar_default': scalar_default,
            'scalar_dtype': scalar_dtype,
            'scalar_units': scalar_units,
            }

    def __save(self, name:str, peaks: int):
        hf5_file = h5py.File(os.path.join(self.savePath, 'scalarData.h5'), mode='a', libver='earliest')

        try:
            hf5_file.create_dataset(name, np.shape(self.newFit), dtype=self.__outputShape((1, ), peaks)['scalar_dtype'], data=self.newFit)
        except ValueError:
            # data set already exist >> overwrite
            del hf5_file[name]
            hf5_file.create_dataset(name, np.shape(self.newFit), dtype=self.__outputShape((1,), peaks)['scalar_dtype'], data=self.newFit)

        hf5_file.flush()
        hf5_file.close()

    def __save_meta(self, name:str):
        newRect = self._rect.copy()
        newRect['size'] = [abs(self.extent[1] - self.extent[0]),
                           abs(self.extent[3] - self.extent[2])]
        newRect['center'] = [(self.extent[0] + newRect['size'][0]/2),
                             (self.extent[2] + newRect['size'][1]/2)]
        newRect['res'] = [newRect['size'][0]/self.shape[0],
                          newRect['size'][1]/self.shape[1]]
        newMeta = {'units': self._units,
                   'rect': newRect}
        with open(os.path.join(self.savePath, name+'_imageMeta.json'), 'w') as file:
            json.dump(newMeta, file, indent=4)

    ### Public methods
    ## set & update class properties
    def updateDataPath(self, path: str = None):
        self.savePath = path
        print('New path for data storage: \n\t', self.savePath)
        
    def set_temp(self, temp: float):
        self.temp = temp
        print('Temperature for analysis set to ', temp, ' K')

    def set_save(self, save: bool):
        self.saveData = save

    def save_refit(self, peaks:int, name='refit'):
        if self.saveData:
            try:
                self.__save(name, peaks)
                self.__save_meta(name)
                print('Saved refitted data to: \n\t', self.savePath)
            except Exception as e:
                print('Failed to save refitted data. Error: ', e)
        else:
            print('Nothing to be done. To save change the save status of the class.')

    def reset_original(self):
        self.data = self._original.copy()
        self.extent = deepcopy(self._extent)
        self.shape = deepcopy(self._shape)
        print('INFO: Original scan size & extent were reset.')

    ## inquiring methods
    def get_x(self):
        return np.linspace(self.image['left'], self.image['right']-1, self.shape[0], endpoint=False)
    
    def get_y(self):
        return np.linspace(self.image['bottom'], self.image['top']-1, self.shape[1], endpoint=False)
    
    def get_lines(self):
        return (0, self.shape[0], 0, self.shape[1])
    
    def get_steps(self):
        """Get (dx, dy) from the experiment in meters"""
        return self._steps
    
    ## simple data manipulation
    def extent_interpolation(self):
        """Updates the (metric) extent of the scan, by interpolating over the temperature"""
        print('Transforming into metric extent at ', self.temp, ' K.')
        # If the temperature is not correct, revert to original and set the intended temperature.
        xy_scaling = (self.__xy_range_interpolation() - 0) / (self.__voltage_interpolation() - 0)
        self.extent = tuple([z * xy_scaling for z in self.extent])
        self._extentWarning = True

    def height_interpolation(self):
        """returns the scaling factor for the height of the scan, based on the temperature"""
        # If the temperature is not correct, revert to original and set the intended temperature.
        z_scaling = (self.__z_range_interpolation() - 0) / (self.__voltage_interpolation() - 0)
        print('Height scaling factor at ', self.temp, ' K is ', z_scaling)
        return z_scaling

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
                    extent[0] = self.extent[0] + self._steps[0]*(line-1)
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
                    extent[2] = self.extent[2] + self._steps[1]*(line-1)
                    shape[1] = self.shape[1]-line
            self.extent = tuple(extent)
            self.shape = tuple(shape)
        
    def crop_trace(self, px: tuple, cut: int=0):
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
        Raises: 
            AnalError if window size is set to 0
        """
        if window == 0:
            raise AnalysisError('Not valid window size for rolling average.')
        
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
        neighbors = [(row-1, col), (row+1, col), (row, col-1), (row, col+1), 
                     (row-1, col-1), (row-1, col+1,), (row+1, col-1), (row+1, col+1)]

        for i, j in neighbors:
            if 0 <= i < rows and 0 <= j < cols and not np.isnan(data[i, j]):
                av.append(data[i, j])
        return np.mean(av)
    
    ## fitting
    def guess(self, peak: int=0, dset: int=0):
        return self.__averaged_guess(peak, dset)
    
    def missing_pixels(self, pxs: list):
        if len(pxs)==0:
            print('No more fits failed!')
            pass
        for px in pxs:
            row, col = px
            guess = list(self.__single_guess(peak=0, px=px, dset=1))
            # print(guess)
            f, c = self.crop_trace(px, 0)
            d = self.rolling(c, 3)
            ff, cc = self.random_ommit(1, f, d)
            bounds = ((0, -np.inf, 100e3), (0.5, np.inf, 3e6))
            try:
                popt, pcov = curve_fit(lorentzian, ff, cc, p0=guess, bounds=bounds)
                values = np.array(uncertainties.correlated_values(popt, pcov))
                # errors = np.sqrt(np.diag(pcov))
                # order corresponding to QS3 convention left, central, right
                entry = [values[1].nominal_value,
                        values[1].std_dev,
                        values[2].nominal_value,
                        values[2].std_dev,
                        values[0].nominal_value,
                        values[0].std_dev]
                for i, key in enumerate(self.newFit.dtype.fields.keys()):
                    self.newFit[key][row, col] = entry[i]
                print(f'Fit values for pixel {px} succesfully replaced.')
            except ValueError:
                print(f'Falied replacement at {px}')
                for i, key in enumerate(self.newFit.dtype.fields.keys()):
                    self.newFit[key][row, col] = np.nan

    def missing_pixels_HF(self, pxs: list):
        #TODO: implement simial method as missing_-pixels_twotone()
        if len(pxs)==0:
            print('No more fits failed!')
            pass
        for px in pxs:
            row, col = px
            guess = list(self.__single_guess(peak=0, px=px, dset=1))
            guess.extend([guess[0], guess[2]])
            print(guess)
            f, c = self.crop_trace(px, 0)
            d = self.rolling(c, 3)
            ff, cc = self.random_ommit(1, f, d)
            bounds = ((0, -np.inf, 100e3, 0, 100e3), (0.5, np.inf, np.inf, 0.5, np.inf))
            try:
                popt, pcov = curve_fit(HFLorentzian, ff, cc, p0=guess, bounds=bounds)
                values = np.array(uncertainties.correlated_values(popt, pcov))
                # errors = np.sqrt(np.diag(pcov))
                # order corresponding to QS3 convention left, central, right
                entry = [values[1].nominal_value,
                        values[1].std_dev,
                        values[2].nominal_value,
                        values[2].std_dev,
                        values[0].nominal_value,
                        values[0].std_dev,
                        values[1].nominal_value + 3e6,
                        values[1].std_dev,
                        values[4].nominal_value,
                        values[4].std_dev,
                        values[3].nominal_value,
                        values[3].std_dev]
                for i, key in enumerate(self.newFit.dtype.fields.keys()):
                    self.newFit[key][row, col] = entry[i]
                print(f'Fit values for pixel {px} succesfully replaced.')
            except ValueError:
                print(f'Falied replacement at {px}')
                for i, key in enumerate(self.newFit.dtype.fields.keys()):
                    self.newFit[key][row, col] = np.nan            

    def missing_pixels_twotone(self, pxs: list):
        if len(pxs)==0:
            print('No more fits failed!')
            pass
        for px in pxs:
            row, col = px
            guess = list(self.__single_guess(peak=1, px=px, dset=1))
            guess.extend([guess[0]/2, guess[2], guess[0]/2, guess[2]])
            # print(guess)
            f, c = self.crop_trace(px, 0)
            d = self.rolling(c, 3)
            ff, cc = self.random_ommit(1, f, d)
            bounds = ((0, -np.inf, 100e3, 0, 100e3, 0, 100e3), (0.5, np.inf, 2e6, 0.5, 2e6, 0.5, 2e6))
            popt, pcov = curve_fit(twoToneLorentzian, ff, cc, p0=guess, bounds=bounds)
            values = np.array(uncertainties.correlated_values(popt, pcov))
            # errors = np.sqrt(np.diag(pcov))
            # # order corresponding to QS3 convention left, central, right
            # entry = [popt[1]-3e6, errors[1], popt[6], errors[6], popt[5], errors[5], 
            #          popt[1], errors[1], popt[2], errors[2], popt[0], errors[0],
            #          popt[1]+3e6, errors[1], popt[4], errors[4], popt[3], errors[3]]
            entry = [values[1].nominal_value-3e6,
                     values[1].std_dev,
                     values[6].nominal_value,
                     values[6].std_dev,
                     values[5].nominal_value,
                     values[5].std_dev,
                     values[1].nominal_value,
                     values[1].std_dev,
                     values[2].nominal_value,
                     values[2].std_dev,
                     values[0].nominal_value,
                     values[0].std_dev,
                     values[1].nominal_value + 3e6,
                     values[1].std_dev,
                     values[4].nominal_value,
                     values[4].std_dev,
                     values[3].nominal_value,
                     values[3].std_dev]
            for i, key in enumerate(self.newFit.dtype.fields.keys()):
                self.newFit[key][row, col] = entry[i]
            print(f'Fit values for pixel {px} succesfully replaced.')

    def full_refit(self, attempts: int = 3, cut: int = 2, roll: int = 3, n: int = 5):
        """Multifiltering procedure to assure a succesful fitting of single resonance.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
        """
        guess = self.__averaged_guess()
        # freq = np.zeros(self.shape)
        # freq_err = np.zeros_like(freq)
        # fwhm = np.zeros(self.shape)
        # fwhm_err = np.zeros_like(fwhm)
        # contrast = np.zeros(self.shape)
        # contrast_err = np.zeros_like(contrast)

        output = self.__outputShape(shape=self.shape, peaks=1)
        self.newFit = np.full(self.shape, np.nan, dtype=output['scalar_dtype'])

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop_trace((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        popt, pcov = curve_fit(lorentzian, ff, cc, p0=guess[i, j].tolist())
                        values = np.array(uncertainties.correlated_values(popt, pcov))

                        # check physicality of fit at resonance
                        if not 2e9 < values[1].nominal_value < 4e9:
                            raise RuntimeError('Fit value out of range [2 GHz, 4GHz]')
                        if values[1].std_dev > 10e6:
                            raise RuntimeError('Fit error too high')
                        
                        self.newFit['odmr:resonanceFrequency0'][i, j] = values[1].nominal_value
                        self.newFit['odmr:resonanceFrequency_err0'][i, j] = values[1].std_dev
                        self.newFit['odmr:FWHM0'][i, j] = values[2].nominal_value
                        self.newFit['odmr:FWHM_err0'][i, j] = values[2].std_dev
                        self.newFit['odmr:contrast0'][i, j] = values[0].nominal_value
                        self.newFit['odmr:contrast_err0'][i, j] = values[0].std_dev

                        success = True
                    except Exception as e:
                        print(f'({i, j}) failed at attempt {k+1}/{attempts}. Retrying. \n\tError: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
                    self.newFit['odmr:resonanceFrequency0'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err0'][i, j] = np.nan
                    self.newFit['odmr:FWHM0'][i, j] = np.nan
                    self.newFit['odmr:FWHM_err0'][i, j] = np.nan
                    self.newFit['odmr:contrast0'][i, j] = np.nan
                    self.newFit['odmr:contrast_err0'][i, j] = np.nan


    def full_refit_HF(self, attempts: int = 3, cut: int = 2, roll: int = 3, n: int = 5, dset: int=0, expl_guess: np.ndarray=None):
        """Multifiltering procedure to assure a succesful fitting of HF resolved resonance.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
            dset (int, optional): data set to averaged over for guessed parameters, from Analysis.__single_guess() method.
            expl_guess (ndarray, optional): if given, serves as starting values for the fit procedure 
        """
        guessed = self.__averaged_guess(dset=dset)
        if expl_guess is not None:
            guessed = expl_guess
        # # first peak
        # freq0 = np.zeros(self.shape)
        # freq0_err = np.zeros_like(freq0)
        # fwhm0 = np.zeros(self.shape)
        # fwhm0_err = np.zeros_like(fwhm0)
        # contrast0 = np.zeros(self.shape)
        # contrast0_err = np.zeros_like(contrast0)
        # # second peak
        # freq1 = np.zeros(self.shape) # std error of freq0
        # fwhm1 = np.zeros(self.shape)
        # fwhm1_err = np.zeros_like(fwhm1)
        # contrast1 = np.zeros(self.shape)
        # contrast1_err = np.zeros_like(contrast1)

        output = self.__outputShape(shape=self.shape, peaks=2)
        self.newFit = np.full(self.shape, np.nan, dtype=output['scalar_dtype'])
        # hf = self.__outputShape(shape=self.shape, peaks=1)

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop_trace((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        guess = guessed[i, j].tolist()
                        guess.extend([guess[0], guess[2]]) # complete guessed params for 2 res peaks
                        popt, pcov = curve_fit(HFLorentzian, ff, cc, p0=guess)
                        values = np.array(uncertainties.correlated_values(popt, pcov))

                        # check physicality of fit at resonance
                        if not 2.5e9 < values[1].nominal_value < 3e9:
                            raise RuntimeError
                        if values[1].std_dev > 10e6:
                            raise RuntimeError
                        
                        # first peak
                        self.newFit['odmr:resonanceFrequency0'][i, j] = values[1].nominal_value
                        self.newFit['odmr:resonanceFrequency_err0'][i, j] = values[1].nominal_value
                        # second peak
                        self.newFit['odmr:resonanceFrequency1'][i, j] = values[1].nominal_value + 3e6
                        self.newFit['odmr:resonanceFrequency_err1'][i, j] = values[1].nominal_value
                        
                        for p in range(2):
                            self.newFit[f'odmr:FWHM{p}'][i, j] = values[int(2*(1 + p))].nominal_value
                            self.newFit[f'odmr:FWHM_err{p}'][i, j] = values[int(2*(1 + p))].std_dev
                            self.newFit[f'odmr:contrast{p}'][i, j] = values[int(0 + 3*p)].nominal_value
                            self.newFit[f'odmr:contrast_err{p}'][i, j] = values[int(0 + 3*p)].std_dev

                        # contrast0[i, j] = popt[0]
                        # freq0[i,j] = popt[1]
                        # fwhm0[i, j] = popt[2]
                        # contrast1[i, j] = popt[3]
                        # freq1[i,j] = popt[1] + 3e6 # not fitted, constrained
                        # fwhm1[i, j] = popt[4]
                        
                        # errors = np.sqrt(np.diag(pcov))
                        # contrast0_err[i, j] = errors[0]
                        # freq0_err[i, j] = errors[1]
                        # fwhm0_err[i, j] = errors[2]
                        # contrast1_err[i, j] = errors[3]
                        # fwhm1_err[i, j] = errors[4]
                        success = True
                    except Exception as e:
                        print(f'({i, j}) failed at attempt {k+1}/{attempts}. Retrying. \n\tError: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
                    self.newFit['odmr:resonanceFrequency0'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err0'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency1'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err1'][i, j] = np.nan
                    
                    for p in range(2):
                        self.newFit[f'odmr:FWHM{p}'][i, j] = np.nan
                        self.newFit[f'odmr:FWHM_err{p}'][i, j] = np.nan
                        self.newFit[f'odmr:contrast{p}'][i, j] = np.nan
                        self.newFit[f'odmr:contrast_err{p}'][i, j] = np.nan

        
        # self.newFit = {'odmr:resonanceFrequency0': freq0,
        #                'odmr:resonanceFrequency_err0': freq0_err,
        #                'odmr:FWHM0': fwhm0,
        #                'odmr:FWHM_err0': fwhm0_err,
        #                'odmr:contrast0': contrast0,
        #                'odmr:contrast_err0': contrast0_err,
        #                'odmr:resonanceFrequency1': freq1,
        #                'odmr:resonanceFrequency_err1': freq0_err,
        #                'odmr:FWHM1': fwhm1,
        #                'odmr:FWHM_err1': fwhm1_err,
        #                'odmr:contrast1': contrast1,
        #                'odmr:contrast_err1': contrast1_err}

    def full_refit_twotone(self, attempts: int = 1, cut: int = 2, roll: int = 3, n: int = 5, dset: int=0, expl_guess: np.ndarray=None):
        """Multifiltering procedure to assure a succesful fitting of two-tone-driven resonance, with a full spectrum, i.e. 3 resonances.

        Args:
            attempts (int, optional): Repetitions per pixel. Defaults to 3.
            cut (int, optional): Points to ommit at beginning and end of spectrum. Defaults to 2.
            roll (int, optional): Window size for moving average (min 1). Defaults to 3.
            n (int, optional): Randomly ommits n points. Defaults to 5.
            dset (int, optional): data set to averaged over for guessed parameters, from __single_guess() method.
            expl_guess (ndarray, optional): if given, serves as starting values for the fit procedure. Has shape of data set.
        """
        guessed = self.__averaged_guess(peak=1, dset=dset)
        if expl_guess is not None:
            guessed = expl_guess
        
        # # left peak
        # freq0 = np.zeros(self.shape) # std error of freq1
        # fwhm0 = np.zeros(self.shape)
        # fwhm0_err = np.zeros_like(fwhm0)
        # contrast0 = np.zeros(self.shape)
        # contrast0_err = np.zeros_like(contrast0)
        # # central peak
        # freq1 = np.zeros(self.shape) 
        # freq1_err = np.zeros_like(freq1)
        # fwhm1 = np.zeros(self.shape)
        # fwhm1_err = np.zeros_like(fwhm1)
        # contrast1 = np.zeros(self.shape)
        # contrast1_err = np.zeros_like(contrast1)
        # # right peak
        # freq2 = np.zeros(self.shape) # std error of freq1
        # fwhm2 = np.zeros(self.shape)
        # fwhm2_err = np.zeros_like(fwhm2)
        # contrast2 = np.zeros(self.shape)
        # contrast2_err = np.zeros_like(contrast2)

        output = self.__outputShape(shape=self.shape, peaks=3)
        self.newFit = np.full(self.shape, np.nan, dtype=output['scalar_dtype'])

        # denominations follow QS3 convention fltr
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                k = 0
                success = False

                while k<attempts and not success:
                    try:
                        f, c = self.crop_trace((i, j), cut)
                        d = self.rolling(c, roll)
                        ff, cc = self.random_ommit(n, f, d)
                        guess = guessed[i, j].tolist()
                        guess.extend([guess[0]/2, guess[2], guess[0]/2, guess[2]]) # complete guessed params for 2 res peaks
                        # bounds fmt ((I0_min, x0_min, gamma0_min, I1_min, gamma1_min, I2_min, gamma2_min), (I0_max, x0_max, gamma0_max, I1_max, gamma1_max, I2_max, gamma2_max))
                        bounds = ((0, guess[1]-3e6, 100e3, 0, 100e3, 0, 100e3), (0.5, guess[1]+3e6, 2e6, 0.5, 2e6, 0.5, 2e6))
                        popt, pcov = curve_fit(twoToneLorentzian, ff, cc, p0=guess, bounds=bounds)
                        values = np.array(uncertainties.correlated_values(popt, pcov))

                        # check physicality of fit at resonance
                        if not 2.5e9 < values[1].nominal_value < 3e9:
                            raise RuntimeError
                        if values[1].std_dev > 10e6:
                            raise RuntimeError
                        
                        # left peak
                        self.newFit['odmr:resonanceFrequency0'][i, j] = values[1].nominal_value - 3e6 # not fitted
                        self.newFit['odmr:resonanceFrequency_err0'][i, j] = values[1].nominal_value
                        # central peak
                        self.newFit['odmr:resonanceFrequency1'][i, j] = values[1].nominal_value
                        self.newFit['odmr:resonanceFrequency_err1'][i, j] = values[1].nominal_value
                        # right peak
                        self.newFit['odmr:resonanceFrequency2'][i, j] = values[1].nominal_value + 3e6 # not fitted
                        self.newFit['odmr:resonanceFrequency_err2'][i, j] = values[1].nominal_value
                        # indices for parameters
                        fwhm_idx = [2, 4, 6]
                        cont_idx = [0, 3, 5]
                        for p in range(3):
                            self.newFit[f'odmr:FWHM{p}'][i, j] = values[fwhm_idx[p]].nominal_value
                            self.newFit[f'odmr:FWHM_err{p}'][i, j] = values[fwhm_idx[p]].std_dev
                            self.newFit[f'odmr:contrast{p}'][i, j] = values[cont_idx[p]].nominal_value
                            self.newFit[f'odmr:contrast_err{p}'][i, j] = values[cont_idx[p]].std_dev

                        # # central peak values
                        # contrast1[i, j] = popt[0]
                        # freq1[i,j] = popt[1]
                        # fwhm1[i, j] = popt[2]
                        # # right peak values
                        # contrast2[i, j] = popt[3]
                        # freq2[i,j] = popt[1] + 3e6 # not fitted, constrained
                        # fwhm2[i, j] = popt[4]
                        # # left peak values
                        # contrast0[i, j] = popt[5]
                        # freq0[i,j] = popt[1] - 3e6 # not fitted, constrained
                        # fwhm0[i, j] = popt[6]
                        
                        # errors = np.sqrt(np.diag(pcov))
                        # # central peak
                        # contrast1_err[i, j] = errors[0]
                        # freq1_err[i, j] = errors[1]
                        # fwhm1_err[i, j] = errors[2]
                        # # right peak
                        # contrast2_err[i, j] = errors[3]
                        # fwhm2_err[i, j] = errors[4]
                        # # left peak
                        # contrast0_err[i, j] = errors[3]
                        # fwhm0_err[i, j] = errors[4]

                        success = True
                    except Exception as e:
                        print(f'Pixel {i, j} failed at attempt {k+1}/{attempts}. Error: {e}')
                        k += 1
                        
                if not success:
                    print('Unable to fit pixel ', (i, j))
                    self.newFit['odmr:resonanceFrequency0'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err0'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency1'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err1'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency2'][i, j] = np.nan
                    self.newFit['odmr:resonanceFrequency_err2'][i, j] = np.nan
                    # indices for parameters
                    fwhm_idx = [2, 4, 6]
                    cont_idx = [0, 3, 5]
                    for p in range(3):
                        self.newFit[f'odmr:FWHM{p}'][i, j] = np.nan
                        self.newFit[f'odmr:FWHM_err{p}'][i, j] = np.nan
                        self.newFit[f'odmr:contrast{p}'][i, j] = np.nan
                        self.newFit[f'odmr:contrast_err{p}'][i, j] = np.nan

        
        # self.newFit = {'odmr:resonanceFrequency0': freq0,
        #                'odmr:resonanceFrequency_err0': freq1_err,
        #                'odmr:FWHM0': fwhm0,
        #                'odmr:FWHM_err0': fwhm0_err,
        #                'odmr:contrast0': contrast0,
        #                'odmr:contrast_err0': contrast0_err,
        #                'odmr:resonanceFrequency1': freq1,
        #                'odmr:resonanceFrequency_err1': freq1_err,
        #                'odmr:FWHM1': fwhm1,
        #                'odmr:FWHM_err1': fwhm1_err,
        #                'odmr:contrast1': contrast1,
        #                'odmr:contrast_err1': contrast1_err, 
        #                'odmr:resonanceFrequency2': freq2,
        #                'odmr:resonanceFrequency_err2': freq1_err,
        #                'odmr:FWHM2': fwhm2,
        #                'odmr:FWHM_err2': fwhm2_err,
        #                'odmr:contrast2': contrast2,
        #                'odmr:contrast_err2': contrast2_err}

    # this method is still buggy and requires attention, e.g. data apparently not needed(?)
    def rectify_fit(self, exp: int, peak: int=0, ltol: float=1.5e6, utol: float=3e6, step: float=0.5e6):
        n = int(abs(utol-ltol)/step)+1
        iter = np.linspace(utol, ltol, n)
        
        # single resonance
        if exp == 0:
            pass
        # HF
        elif exp == 1:
            for tol in iter:
                redo = self.get_pixels(self.newFit['odmr:resonanceFrequency0'], tol=tol)
                l = len(redo)
                print(l)
                while l != 0:
                    self.missing_pixels_HF(redo)
                    redo = self.get_pixels(self.newFit['odmr:resonanceFrequency0'], tol=tol)
                    l = len(redo)
                    print(l)
            fails = self.get_fails(self.newFit['odmr:resonanceFrequency0'])
            self.missing_pixels_twotone(fails)
        # two tone
        elif exp == 2: 
            for tol in iter:
                counter = 0
                redo = self.get_pixels(self.newFit[f'odmr:resonanceFrequency{1}'], tol=tol)
                l = len(redo)
                print(l)
                while l != 0:
                    self.missing_pixels_twotone(redo)
                    redo = self.get_pixels(self.newFit[f'odmr:resonanceFrequency{1}'], tol=tol)
                    l = len(redo)
                    print(l)
                    #TODO: not yet correct break criteria
                    if l>0:
                        counter+=1
                    if counter >=3 :
                        break
            fails = self.get_fails(self.newFit['odmr:resonanceFrequency1'])
            self.missing_pixels_twotone(fails)
        else:
            raise ValueError('Invalid exp value. It should be 0, 1 or 2')
    
    def get_pixels(self, data: np.ndarray, tol: float=2.5e6):
        pxs = []
        rows, cols = data.shape

        for row in range(rows-1):
            for col in range(cols-1):
                ref = self.mean_neighbors((row, col), data)
                if abs(data[row, col] - ref) > tol:
                    pxs.append((row, col))
        print('Fishy fits: ', pxs)
        return pxs
        
    def get_fails(self, data: np.ndarray):
        return self.__fails(data)
    
    def get_trace(self, px: tuple):
        row, col = px
        return self._freq[row, col], self._contrast[row, col]
    
    # def get_            


    
# def normalize(data: np.ndarray):
#     """Normalizaion of NV fluorescence in case of missing reference trace

#     Args:
#         data (np.ndarray): _description_

#     Returns:
#         _type_: _description_
#     """
#     norm_data = data / np.mean(data[:11])
#     return norm_data

# def ommit(data: np.ndarray, frequency: np.ndarray, points: tuple):
#     """ommit explicit points in a spectrum array and its corresponding frequency array.
#     Use only for small amount of points"""
#     ret_data = data.tolist()
#     ret_freq = frequency.tolist()
#     print(len(ret_data))
#     for i in points:
#         print(i)
#         ret_data.pop(i)
#         ret_freq.pop(i)
#     return np.asarray(ret_data), np.asarray(ret_freq)