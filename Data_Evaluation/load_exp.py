# Initial Version: William & Chaoxin
import h5py
import json
import numpy as np
import os
import matplotlib.pyplot as plt

# from scipy.signal import find_peaks
# from scipy.optimize import curve_fit
from lxml import etree

class ParamError(Exception):
    pass


class Scalar:
    """loads scalar data file (the most important data from a 2D measurement)
    can be used for quick data checking/manipulations, but also as a subclass for the experiment
    """
    def __init__(self, folder, refit: bool):
        with h5py.File(os.path.join(folder, 'scalarData.h5'), 'r') as f:
            # List all groups
            if not refit:
                data_key = list(f.keys())[0]
                self.scalar_data = np.array(f[data_key])
            elif refit:
                data_key = list(f.keys())[1]
                self.scalar_data = np.array(f[data_key])
        self.data = dictafy(self.scalar_data)


class Experiment:
    """loads a QS3 data set (WIP,since many of the less important data is barely used/needed)"""
    def __init__(self, folder, refit: bool=False):
        self.IVC = 1e4
        self.folder = folder
        print('Opening QS3 experiment from', self.folder)
        # list of the files with data in them after a run
        self.global_data = None
        self.imageMeta_data = None
        self.binList_data = None  # in seq0
        self.integratedCounts_data = None  # in seq0
        self.scope_data = None  # in seq0/eval
        self.exp_data = None  # the other file in seq0/eval
        self.pulse_seq = None  # in seq0/src
        self.pulse_file = None  # in seq/src

        # extra variables that are useful to have
        self.image_size = None                  
        self.exp_name = None
        self.exp_t = None  # experiment time array (integers from 1 to n for n points from the trace)
        self.scope_t = None  # scope time array (integers from 1 to n for n points from the scope)
        self.pulse_seq_name = None
        self.pulse_file_name = None

        self.refit = refit
        self.scalar_class = Scalar(self.folder, self.refit)
        self.scalar_data = self.scalar_class.scalar_data
        self.data = self.scalar_class.data
        self.load_jsons(self.refit) ## load images
        # stepsize
        if self.scalar_data.shape[0] > 1 and self.scalar_data.shape[1] > 1:
            self.dx, self.dy = self.image_size[0]/(self.scalar_data.shape[0]-1), self.image_size[1]/(self.scalar_data.shape[1]-1)
        else:
            self.dx, self.dy = self.image_size[0]/(self.scalar_data.shape[0]), self.image_size[1]/(self.scalar_data.shape[1])
        
        self.shape = self.scalar_data.shape
        self.load_counts()
        self.bin_dict = dictafy(self.binList_data)
        self.counts_dict = dictafy(self.integratedCounts_data)
        self.load_eval()
        self.exp_dict = dictafy(self.exp_data)
        self.scope_dict = dictafy(self.scope_data)
        self.load_src()
        # print('keys in data:')
        # for key in self.data.keys():
        #     print("'" + key + "'")

    def load_jsons(self, refit):
        try:
            with open(os.path.join(self.folder, 'global.json'), "r") as read_file:
                self.global_data = json.load(read_file)
        except Exception:
            print("No \'global.json\' file to be loaded")

        if not refit:
            j_name = 'imageMeta.json'
        elif refit:
            j_name = 'refit_imageMeta.json'

        with open(os.path.join(self.folder, j_name), "r") as read_file:
            self.imageMeta_data = json.load(read_file)
            self.image_size = self.imageMeta_data['rect']['size']
            self.image_center = self.imageMeta_data['rect']['center']
            self._top = self.image_center[1] + self.image_size[1]/2
            self._bottom = self.image_center[1] - self.image_size[1]/2
            
            self._right = self.image_center[0] + self.image_size[0]/2
            self._left = self.image_center[0] - self.image_size[0]/2
            
    def get_extent(self):
        """obtain tuple containing the extent of the scan. SI units (m)"""
        return self._left, self._right, self._bottom, self._top # order to match QS3
    
    def load_counts(self):
        with h5py.File(os.path.join(self.folder, 'seq0', 'binList.h5'), 'r') as f:
            keys = list(f.keys())
            # check if there are any groups in the file, included for compatibility with QSM data
            if len(keys) > 0:
                data_key = list(f.keys())[0]
                self.binList_data = np.array(f[data_key])
            else:
                self.binList_data = None # print("No groups found in the file.")

            # bin lists work the exact same for every pixel, thus it is 1 dimensional

        with h5py.File(os.path.join(self.folder, 'seq0', 'integratedCounts.h5'), 'r') as f:
            keys = list(f.keys())
            # check if there are any groups in the file, included for compatibility with QSM data
            if len(keys) > 0:
                data_key = list(f.keys())[0]
                self.integratedCounts_data = np.array(f[data_key])
            else:
                self.integratedCounts_data = None

            # counts and timetag are the two data points at each 3D position
            # shape is (x pixels, y pixels, len(binList)) --> 3D

    def load_eval(self):
        exp_file = None
        eval_path = os.path.join(self.folder, 'seq0', 'eval')
        for file in os.listdir(eval_path):
            if file.endswith(".h5") and file != 'scope.h5':
                exp_file = file  # should also save this string
                self.exp_name = file.replace('.h5', '')
        if exp_file is None:
            raise ParamError
        with h5py.File(os.path.join(eval_path, exp_file), 'r') as f:
            keys = list(f.keys())
            # check if there are any groups in the file, included for compatibility with QSM data
            if len(keys) > 0:
                data_key = list(f.keys())[0]
                self.exp_data = np.array(f[data_key])
                self.exp_t = np.linspace(1, self.exp_data.shape[2], self.exp_data.shape[2])
            else:
                self.exp_data = None
                self.exp_t = None
        # check for scope and load the data
        if 'scope.h5' in os.listdir(eval_path):
            with h5py.File(os.path.join(eval_path, 'scope.h5'), 'r') as f:
                data_key = list(f.keys())[0]
                self.scope_data = np.array(f[data_key])
            self.scope_t = np.linspace(1, self.scope_data.shape[2],self.scope_data.shape[2])

    def load_src(self):
        # .seq and .pf (both txt file)
        eval_path = os.path.join(self.folder, 'seq0', '')
        for file in os.listdir(eval_path):
            if file.endswith(".seq"):
                self.pulse_seq_name = file
                fh = open(os.path.join(eval_path, file), 'r')
                self.pulse_seq = fh.readlines()
                fh.close()
            elif file.endswith(".pf"):
                self.pulse_file_name = file
                fh = open(os.path.join(eval_path, file), 'r')
                self.pulse_file = fh.readlines()
                fh.close()

    # def get_current_map(self, IVC:float=None, movingAverageSize=0, sigmaVEst=0.003):
    #     # only works for square pulses (histogram to get max and mix)
    #     if IVC is None:
    #         IVC = self.IVC
    #         print('setting IVC to', self.IVC)
    #     currentAmp = np.zeros(self.scalar_data.shape)
    #     highLevel = np.zeros(self.scalar_data.shape)
    #     lowLevel = np.zeros(self.scalar_data.shape)
    #     currentSumHalf = np.zeros(self.scalar_data.shape)
    #     currentZeroLevel = np.zeros(self.scalar_data.shape)
    #     traceMean = np.zeros(self.scalar_data.shape)
    #     for i in range(self.scalar_data.shape[0]):
    #         print('\rProcess: %d / 100'%(int(100*i/self.scalar_data.shape[0])), end='')
    #         for j in range(self.scalar_data.shape[1]):
    #             try:
    #                 trace = self.scope_dict['scope:Trace'][i][j]
    #                 # moving average window via a rectangle convolution
    #                 # valid chops off the ends of the trace
    #                 if movingAverageSize != 0:
    #                     trace = np.convolve(trace, np.ones(movingAverageSize)/movingAverageSize, mode='valid')

    #                 # Compute histogram (0.5 mV steps)
    #                 counts, volts = np.histogram(trace, bins=int(self.data['scope:Vpp'][i][j]/(sigmaVEst/5)))
    #                 centerVolts = (volts[1:] + volts[:-1])/2
    #                 countPeaks, _ = find_peaks(counts, distance=2*sigmaVEst/(sigmaVEst/5))
    #                 countPeaksSortedIndices = np.argsort(counts[countPeaks])[-3:]
    #                 countPeakVals = counts[countPeaks[countPeaksSortedIndices]]
    #                 voltPeakVals = centerVolts[countPeaks[countPeaksSortedIndices]]

    #                 # a = [pos1, pos2, pos3, amp1, amp2, amp3, sigma]
    #                 tripleGaussian = lambda x, pos1, pos2, pos3, amp1, amp2, amp3, sigma: amp1*np.exp(-(x-pos1)**2/(2*sigma**2)) + amp2*np.exp(-(x-pos2)**2/(2*sigma**2)) + amp3*np.exp(-(x-pos3)**2/(2*sigma**2))
    #                 p0 = [*voltPeakVals, *countPeakVals, sigmaVEst]

    #                 popt,pcov = curve_fit(tripleGaussian, centerVolts, counts, p0=p0)
    #                 if i == -1 and j == -1:
    #                     plt.plot(trace/1e4)
    #                     # plt.ylim(-1e-6, 1e-6)
    #                     # plt.savefig('figs/evalHighResScanData/currentTrace.svg')
    #                     plt.show()
    #                     plt.plot(centerVolts, counts, 'r*')
    #                     xx = np.linspace(min(centerVolts), max(centerVolts), 10000)
    #                     plt.plot(xx, tripleGaussian(xx, *popt), 'k-')
    #                     # plt.savefig('figs/evalHighResScanData/hist.svg')
    #                     plt.show()

    #                 voltAmp = abs(max(popt[0:3]) - min(popt[0:3]))/2
    #                 highLevel[i][j] = max(popt[0:3])
    #                 lowLevel[i][j] = min(popt[0:3])
    #                 voltSumHalf = (max(popt[0:3]) + min(popt[0:3]))/2
    #                 voltZeroLevel = popt[np.argsort(popt[0:3])[1]]
    #                 currentAmp[i][j] = voltAmp / IVC
    #                 currentSumHalf[i][j] = voltSumHalf / IVC
    #                 currentZeroLevel[i][j] = voltZeroLevel / IVC
    #                 traceMean[i][j] = np.mean(trace) / IVC
    #             except RuntimeError:
    #                 pass
    #     # return currentAmp, traceMean, currentSumHalf, currentZeroLevel
    #     return lowLevel, highLevel

    # def get_current_map_point(self, x, y, IVC:float=None, movingAverageSize=0, sigmaVEst=0.003, saveFigName=None):
    #     # only works for square pulses (histogram to get max and mix)
    #     if IVC is None:
    #         IVC = self.IVC
    #         print('setting IVC to', self.IVC)

    #     trace = self.scope_dict['scope:Trace'][x][y]
    #     # Sampling rate seems to be close to 7.5 MHz
    #     time = np.linspace(0, np.shape(trace)[0]/7.5e6, np.shape(trace)[0])
    #     # moving average window via a rectangle convolution
    #     # valid chops off the ends of the trace
    #     if movingAverageSize != 0:
    #         trace = np.convolve(trace, np.ones(movingAverageSize)/movingAverageSize, mode='same')

    #     # Compute histogram (0.5 mV steps)
    #     counts, volts = np.histogram(trace, bins=int(self.data['scope:Vpp'][x][y]/(sigmaVEst/5)))
    #     centerVolts = (volts[1:] + volts[:-1])/2
    #     countPeaks, _ = find_peaks(counts, distance=2*sigmaVEst/(sigmaVEst/5))
    #     countPeaksSortedIndices = np.argsort(counts[countPeaks])[-3:]
    #     countPeakVals = counts[countPeaks[countPeaksSortedIndices]]
    #     voltPeakVals = centerVolts[countPeaks[countPeaksSortedIndices]]

    #     # a = [pos1, pos2, pos3, amp1, amp2, amp3, sigma]
    #     tripleGaussian = lambda x, pos1, pos2, pos3, amp1, amp2, amp3, sigma: amp1*np.exp(-(x-pos1)**2/(2*sigma**2)) + amp2*np.exp(-(x-pos2)**2/(2*sigma**2)) + amp3*np.exp(-(x-pos3)**2/(2*sigma**2))
    #     p0 = [*voltPeakVals, *countPeakVals, sigmaVEst]

    #     popt,pcov = curve_fit(tripleGaussian, centerVolts, counts, p0=p0)

    #     # plot central high res linescan  + differential linescan in one plot current density jx
    #     fig = plt.figure(figsize=[0.5 * 18 / 2.54, 6 / 2.54])
    #     ax = fig.add_subplot()
    #     # Set zero where the experiment is repeated

    #     # offset
    #     IOffset = 0

    #     plt.plot((time[500:1000]-time[754])*1e6, trace[500:1000]/1e4*1e6 - IOffset, 'b')
    #     ax.set_xlabel(r'$t$ ($\mu$s)', fontsize=6)
    #     plt.ylim(-0.6, 0.6)

    #     # ax.set_xticks([0, 1, 2, 3])
    #     ax.set_yticks([-0.5, 0, 0.5])
    #     ax.set_ylabel(r'$I$ ($\mu$A)', fontsize=6)
    #     if saveFigName:
    #         plt.savefig(saveFigName, dpi=600, transparent=True, edgecolor='black')
    #     plt.tight_layout()
    #     plt.show()

    #     plt.plot(centerVolts, counts, 'r*')
    #     xx = np.linspace(min(centerVolts), max(centerVolts), 10000)
    #     plt.plot(xx, tripleGaussian(xx, *popt), 'k-')
    #     plt.show()

    #     voltAmp = abs(max(popt[0:3]) - min(popt[0:3]))/2
    #     voltSumHalf = (max(popt[0:3]) + min(popt[0:3]))/2
    #     voltZeroLevel = popt[np.argsort(popt[0:3])[1]]
    #     currentAmp = voltAmp / IVC
    #     currentSumHalf = voltSumHalf / IVC
    #     currentZeroLevel= voltZeroLevel / IVC
    #     traceMean = np.mean(trace) / IVC
    #     return currentAmp, traceMean, currentSumHalf, currentZeroLevel

    # def get_current_map_point_full(self, x, y, IVC:float=None, movingAverageSize=0, sigmaVEst=0.003, saveFigName=None):
    #     # only works for square pulses (histogram to get max and mix)
    #     if IVC is None:
    #         IVC = self.IVC
    #         print('setting IVC to', self.IVC)

    #     trace = self.scope_dict['scope:Trace'][x][y]
    #     # Sampling rate seems to be close to 7.5 MHz
    #     time = np.linspace(0, np.shape(trace)[0]/1.875e6, np.shape(trace)[0])
    #     # moving average window via a rectangle convolution
    #     # valid chops off the ends of the trace
    #     if movingAverageSize != 0:
    #         trace = np.convolve(trace, np.ones(movingAverageSize)/movingAverageSize, mode='same')

    #     # Compute histogram (0.5 mV steps)
    #     counts, volts = np.histogram(trace, bins=int(self.data['scope:Vpp'][x][y]/(sigmaVEst/5)))
    #     centerVolts = (volts[1:] + volts[:-1])/2
    #     countPeaks, _ = find_peaks(counts, distance=2*sigmaVEst/(sigmaVEst/5))
    #     countPeaksSortedIndices = np.argsort(counts[countPeaks])[-3:]
    #     countPeakVals = counts[countPeaks[countPeaksSortedIndices]]
    #     voltPeakVals = centerVolts[countPeaks[countPeaksSortedIndices]]

    #     # a = [pos1, pos2, pos3, amp1, amp2, amp3, sigma]
    #     tripleGaussian = lambda x, pos1, pos2, pos3, amp1, amp2, amp3, sigma: amp1*np.exp(-(x-pos1)**2/(2*sigma**2)) + amp2*np.exp(-(x-pos2)**2/(2*sigma**2)) + amp3*np.exp(-(x-pos3)**2/(2*sigma**2))
    #     p0 = [*voltPeakVals, *countPeakVals, sigmaVEst]

    #     popt,pcov = curve_fit(tripleGaussian, centerVolts, counts, p0=p0)

    #     # # plot central high res linescan  + differential linescan in one plot current density jx
    #     # fig = plt.figure(figsize=[0.5 * 18 / 2.54, 6 / 2.54])
    #     # ax = fig.add_subplot()
    #     # # Set zero where the experiment is repeated
    #     #
    #     # # offset
    #     # IOffset = 0
    #     #
    #     # plt.plot(time*1e6, trace / IVC * 1e6 - IOffset, 'tab:orange')
    #     # ax.set_xlabel(r'$t$ ($\mu$s)', fontsize=6)
    #     # ax.set_ylabel(r'$I$ ($\mu$A)', fontsize=6)
    #     # if saveFigName:
    #     #     plt.savefig(saveFigName, dpi=600, transparent=True, edgecolor='black')
    #     # plt.tight_layout()
    #     # plt.show()
    #     #
    #     # plt.plot(centerVolts, counts, 'r*')
    #     # xx = np.linspace(min(centerVolts), max(centerVolts), 10000)
    #     # plt.plot(xx, tripleGaussian(xx, *popt), 'k-')
    #     # plt.show()

    #     return min(popt[0:3]),  max(popt[0:3])
    
class Image:
    """Class for representing an image. 
    QS3-independent version - use only if strictly necessary
    """
    def __init__(self, resolution=(1,1), size=(1,1), origin=(0,0)):
        # if isinstance(size, QSizeF):
        #     size = size.width(), size.height()
        # if isinstance(origin, Point):
        #     origin = origin.x(), origin.y()
        # self._rect = QRectF(*origin, *size)
        self._size = size # (width, height)
        self._origin = origin
        self._left = origin[0]
        self._right = origin[0] + size[0]
        self._bottom = origin[1] + size[1]
        self._top = origin[1]
        self._center = (origin[0] + size[0]/2, origin[1] + size[1]/2)
        self.data = np.empty(resolution, np.float64) # resolution = array shape
        self.unit = ''

    def resolution(self):
        """The resolution of the image"""
        return self.data.shape

    def origin(self):
        """The center of the image"""
        return self._origin
    
    def center(self):
        """Center of the image"""
        return self._center
    
    def size(self):
        """The size of the image (in world coordinates)"""
        return self._size
    
    def x(self):
        """x-coordinates of rows"""
        return np.linspace(self._left, self._right, self.resolution()[0], endpoint=False)

    def y(self):
        """y-coordinates of lines"""
        return np.linspace(self._top, self._bottom, self.resolution()[1], endpoint=False)
    
    def imshow(self, ax=None, cmap='viridis', centerColormap=False, quantile=1.0, **kwargs):
        if ax is None:
            ax = plt.gca()
        extent = self._left, self._right, self._top, self._bottom # order to match QS3
        if quantile is not None:
            vmax = np.nanquantile(self.data, quantile)
            vmin = np.nanquantile(self.data, 1-quantile)
            kwargs.update(vmax=vmax, vmin=vmin)
        if centerColormap:
            vmax = max(vmax, -vmin)
            kwargs.update(vmax=vmax, vmin=-vmax)
        im = ax.imshow(self.data.T, origin='lower', aspect='equal', extent=extent, cmap=plt.get_cmap(cmap),
                       interpolation='none', **kwargs)
        return im
    
def loadConfocalScan(datapath):
    """import confocal .xml data, requires Image class"""
    with open(datapath) as stream:
        imageTree = etree.parse(stream)
        imageChild = imageTree.getroot()[0]
        attrib = imageChild.attrib
        center = float(attrib['xCenter']), float(attrib['yCenter'])
        width = float(attrib['scanSize'])
        height = float(attrib['scanHeight'])
        integrationTime = float(attrib['timePerPoint'])
        try:  # ensure compatibility with old scans
            scannerOrigin = float(attrib['scannerOriginX']), float(attrib['scannerOriginY'])
        except KeyError:
            scannerOrigin = 0, 0
        from ast import literal_eval
        resolution = literal_eval(attrib['resolution'])

        image = Image(resolution=resolution,
                      size=(width, height),
                      origin=(scannerOrigin[0] + center[0] - width/2, scannerOrigin[1] + center[1] - height/2)
                      )
        image.data = np.fromstring(imageChild.text, dtype=np.float64, sep='\t').reshape(resolution)
        return image
    
def loadTimeTags(file):
        """load time tags, normalized to start at 0s"""
        data = h5py.File(file, 'r')['data']
        timetags = data - data[0]
        return timetags

def dictafy(data):
    ret_dict = dict()
    if data is None:  # don't crash
        return ret_dict
    names = [name for name, typ in data.dtype.fields.items()]  # special line for numpy.dtype class
    for i in range(len(names)):
        if len(data.shape) == 1:
            ret_dict[names[i]] = data[:][names[i]]
        elif len(data.shape) == 2:
            ret_dict[names[i]] = data[:, :][names[i]]
        elif len(data.shape) == 3:
            ret_dict[names[i]] = data[:, :, :][names[i]]
        else:
            print('More than 3D data')
    return ret_dict
