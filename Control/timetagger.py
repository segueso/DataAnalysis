# from Patrick (HIMBI)

from datetime import datetime
import h5py
import os
import numpy as np
from qs3.utils.asyncqt import Runner, Delay
import time

import matplotlib.pyplot as plt

from scipy.fftpack import rfft,rfftfreq


import numpy as np
import h5py
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import sys
import os

def gaussian(x,a,x0,sigma):
    #return 1/np.sqrt(2*np.pi*sigma**2)*np.exp(-(x-x0)**2/sigma**2/2)
    return a*np.exp(-(x - x0) ** 2 / sigma ** 2 / 2)


class tagAnalysis:

    def __init__(self,file, timestep = None):
        self.file = file
        self.timetags = self.loadH5()
        if timestep is None:

            self.timestep = 200*np.mean(np.diff(self.timetags))
            print(self.timestep)
        else:
            self.timestep = timestep

        self.timeBins, self.counts, self.countRate = self.binData()


    def loadH5(self):
        data = h5py.File(self.file, 'r')['data']
        timetags = data - data[0]
        return timetags

    def binData(self):

        start = self.timetags[0]
        end = self.timetags[-1]#in seconds

        timeBins = np.arange(start,end,self.timestep)
        counts = np.bincount(np.digitize(self.timetags, timeBins, right = 1))


        countRate = counts/self.timestep
        if len(timeBins)%2!=0:
            timeBins = timeBins[:-1]
            counts = counts[:-1]
            countRate = countRate[:-1]

        return timeBins, counts[:-1], countRate[:-1]


    def histogram(self,bins=30,**kwargs):
        m = np.mean(self.countRate)
        s = np.std(self.countRate)
        plt.xlabel('Countrate (Ct/s)')
        plt.ylabel('Frequency')
        plt.title('Histogram')
        plt.ylim((0,20000))
        y,b,_=plt.hist(self.countRate,bins=bins,range=[m-3*s,m+3*s],**kwargs)
        c = [(b[i] + b[i + 1]) / 2 for i in range(len(y))]
        x = np.linspace(m - 3 * s, m + 3 * s, 100)
        erg, erg_sd = curve_fit(gaussian, c, y, [max(y), m, s])
        #plt.plot(x, gaussian(x, *erg), color='black')  # ,label=f'sigma: {erg[2]:.2f}')
        #plt.plot(x, gaussian(x, erg[0], erg[1], np.sqrt(erg[1] / self.timestep)),
        #         color='lightgray')  # ,label=f'sigma: {erg[2]:.2f}')

    def fft(self,**kwargs):
        N = self.counts.shape[0]
        h = np.hamming(N)
        fft=np.fft.fft(self.countRate)[2:N//2]
        f=np.fft.fftfreq(N,self.timeBins[1]-self.timeBins[0])[2:N//2]
        plt.plot(f,abs(fft)**2,**kwargs)
        plt.gca().set_xlim((0,50))
        plt.gca().set_title('FFT')
        plt.gca().set_yscale('log')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('PSD')
        plt.ylim((1e10,1e17))

    def notchfilter(self, freq, fftsignal, filterFreqs, width=0.1, filler='mean'):
        N = freq.size

        f = np.zeros(shape=freq.shape)
        sig = np.zeros(shape=fftsignal.shape, dtype='complex')
        f[:N // 2] = freq[N // 2:]
        f[N // 2:] = freq[:N // 2]

        sig[:N // 2] = fftsignal[N // 2:]
        sig[N // 2:] = fftsignal[:N // 2]

        for fNotch in filterFreqs:

            start = np.searchsorted(f, fNotch - width)
            end = np.searchsorted(f, fNotch + width)
            r = end - start
            if filler == 'mean':
                sig[start:end] = np.mean([sig[start - 1], sig[end + 1]])
            if filler == 'copy':
                sig[start:end] = sig[start - r:end - r]

            start = np.searchsorted(f, -fNotch - width)
            end = np.searchsorted(f, -fNotch + width)
            if filler == 'mean':
                sig[start:end] = np.mean([sig[start - 1], sig[end + 1]])
            if filler == 'copy':
                sig[start:end] = sig[start - r:end - r]

        sigOut = np.zeros(shape=fftsignal.shape, dtype='complex')

        sigOut[:N // 2] = sig[N // 2:]
        sigOut[N // 2:] = sig[:N // 2]

        return np.array(sigOut)



path = r'S:\02-ProjectsSetups\NV projects\HIMBI\PillarStudy\data\\'
path = r'data\\'

def triplot(file,timestep,**kwargs):

    t = tagAnalysis(file,timestep)
    plt.subplot(311)
    #plt.title('Countrate')
    plt.plot(t.timeBins,t.countRate,**kwargs)
    plt.xlabel('Time (s)')
    # inset.plot(t.timeBins,t.countRate,**kwargs)
    plt.ylim((0,600e3))
    # inset.set_xlim((0,3))
    # inset.set_xticks([0,3])
    # inset.set_yticks([])
    plt.subplot(312)
    t.histogram(**kwargs)
    plt.subplot(313)
    kwargs['color'] = 'red'
    t.fft(**kwargs)

    plt.subplot(313)
    N = len(t.countRate)
    h = np.hamming(N)
    step = t.timeBins[1] - t.timeBins[0]
    fft = np.fft.fft(t.countRate)
    freq = np.fft.fftfreq(N, step)
    filterFreqs = np.arange(1,10)*1.4
    filteredFFT = t.notchfilter(freq, fft, filterFreqs,
                              width=0.15)
    try:
        filteredFFT = t.notchfilter(freq, filteredFFT, np.arange(1,7)*143,width=15)
        pass
    except:
        pass
    plt.xlim((0,1000))
    plt.ylim((0,1e18))
    plt.yscale('log')

    color = 'teal'
    color = None
    plt.plot(freq, abs(filteredFFT) ** 2, alpha=0.9,color=color)
    plt.subplot(311)
    filteredCoutRate = np.fft.ifft(filteredFFT)
    plt.plot(t.timeBins,filteredCoutRate,alpha=0.9,color=color)
    # inset.plot(t.timeBins, filteredCoutRate, alpha=0.9,color=color)

    plt.subplot(312)
    m = float(np.nanmean(filteredCoutRate))
    s = np.nanstd(filteredCoutRate)
    #plt.hist(filteredCoutRate,bins=30,range=[m-3*s,m+3*s],alpha=0.9,color=color)
    #plt.xlim((0,200e3))

    y, b, _ = plt.hist(filteredCoutRate, bins=30, range=[m - 3 * s, m + 3 * s])
    c = [(b[i] + b[i + 1]) / 2 for i in range(len(y))]
    x = np.linspace(m - 3 * s, m + 3 * s, 100)
    # erg, erg_sd = curve_fit(gaussian, c, y, [max(y), m, s])
    # plt.plot(x, gaussian(x, *erg), color='black')  # ,label=f'sigma: {erg[2]:.2f}')
    # plt.plot(x, gaussian(x, erg[0], erg[1], np.sqrt(erg[1] / timestep)),
    #          color='lightgray')  # ,label=f'sigma: {erg[2]:.2f}')


def timeTageAnalysis(file,T):

    plt.figure(figsize=(10,8))
    plt.clf()
    plt.subplot(311)
    plt.title(f'Countrate for T = {T}')
    # axin1 = plt.gca().inset_axes([0.8, 0.1, 0.3, 0.5])
    triplot(file,timestep=0.5e-3,color='red')
    #triplot(file,timestep=2e-3,inset=axin1)
    #triplot(file,timestep=6e-3,inset=axin1)
    # axin1.set_xlim((0, 3))
    plt.tight_layout()


class timetagger:
    def __init__(self, mic=microscope):
        self.path = "C:\\Users\\SPINvarTNV\\Documents\\QS3v23data\\Measurement Data\\TimeTags\\"
        self.fname = ""
        self.microscope = mic

    def appendDataToTxt(self,data):
        with open(os.path.join(self.path,self.fname+".csv"),'a') as f:
            np.savetxt(f,data)
        print('done')

    def appendDataToFile(self,data):
        f = h5py.File(os.path.join(self.path, self.fname), 'a')
        try:
            f['data'].resize((f['data'].shape[0] + data.shape[0]), axis=0)
            f['data'][-data.shape[0]:] = data

        except Exception as e:
            # Create the dataset at first
            f.create_dataset('data', data=data, compression="gzip", chunks=True,maxshape=(None,))
        f.close()


    def start(self):
        now = datetime.now()
        self.fname = now.strftime("%Y-%m-%d_%H-%M-%S_timeTags.h5")
        self.microscope.photonCounter.newDataAvailable.connect(self.appendDataToFile)
        print(f'Dumping timeTags to {self.fname}')
        return self.fname

    def stop(self):
        self.microscope.photonCounter.newDataAvailable.disconnect(self.appendDataToFile)

    # def plotFFT(self,data, timestep = 1e-3, **kwargs):
    #     l = data.shape[0]

    #     start = data[0]  # in seconds
    #     end = data[-1]  # in seconds

    #     print(end - start)
    #     timeBins = np.arange(start, end, timestep)
    #     counts = np.bincount(np.digitize(data, timeBins, right=1))

    #     N = counts.shape[0]
    #     hamming = np.hamming(N)

    #     fftSignal = 2 * abs(rfft(hamming * counts)[2:N // 2]) ** 2
    #     freq = rfftfreq(N, d=timestep)[2:N // 2]

    #     plt.figure()
    #     plt.plot(freq, fftSignal, **kwargs)
    #     # plt.xlim(0,1000)
    #     plt.xlabel('Frequency (Hz)')
    #     plt.ylabel('Vibration amplitude (a.u.)')
    #     plt.show()
    #     # plt.yscale('log')
    #     return counts

    # def startOscillation(self, amplitude, frequency, axis):
    #     self.microscope.magnetometerControl.xyStage.oscillateAxis(amplitude, frequency, axis)

    # def stopOscillation(self):
    #     self.microscope.magnetometerControl.xyStage.stopStage()

    # def retractStage(self, distance, avgTime=1):
    #         surfacePosition = self.microscope.magnetometerControl.zStage.position(avgTime=avgTime)

    #         self.microscope.magnetometerControl.zStage.disablePid()
    #         time.sleep(0.1)
    #         self.microscope.magnetometerControl.zStage.moveToPosition(surfacePosition - distance)
    #         time.sleep(0.1)

    # def engageStage(self):
    #     self.microscope.magnetometerControl.zStage.enablePid()

    def openAndBin(self, timestep=5):
        data = h5py.File(os.path.join(self.path, self.fname), 'r')['data']

        start = data[0]  # in seconds
        end = data[-1]  # in seconds

        timeBins = np.arange(start, end, timestep)
        counts = np.bincount(np.digitize(data, timeBins, right=1))


    async def playSeq(self,time):
        self.microscope.laser.enabled = True
        # microscope.pulseProgramControl.start()
        # stage = microscope.magnetometerControl.xyStage
        # stage.oscillateAxis(0.009, 18, 'Y')
        fname = self.start()

        await Delay(time)

        self.stop()
        # microscope.pulseProgramControl.stop()
        # stage.stopStage()
        self.microscope.laser.enabled = False

        path = os.path.join(self.path, self.fname)
        # self.plotFFT(data,timestep=1.0e-3)

        # timeTageAnalysis(path, 23)
        # plt.show()
        print("done")


def playTagger(time):
    t = timetagger(microscope)
    runner = Runner(t.playSeq(time))
    runner.start()
    return runner