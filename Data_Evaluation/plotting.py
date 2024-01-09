import os

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

# class Plot():

#     self.traces = ['ODMR Frequency', 
#             'ODMR Error', 
#             'ODMR FWHM', 
#             'ODMR Contrast', 
#             'ODMR Contrast Error', 
#             'ODMR Count Rate', 
#             'AFM Height', 
#             'AFM TF Amplitude',
#             'AFM TF Phase', 
#             'AFM Frequency'
#             ]

def plot_scan(name, data, extent, **kwargs):
    plt.figure()
    plt.title(f'Raw data: {name}')
    plt.imshow(data.T*1e-9, origin='lower', cmap='inferno', extent=extent, interpolation=None)
    plt.xlabel('x ($\mu$m)')
    plt.ylabel('y ($\mu$m)')
    plt.colorbar(label='f (GHz)')
    plt.show()

def saveFigure(path: str, name: str, dir_name: str='plots', timestamp: bool=False, extension: str=None):
    savedir = os.path.join(path, dir_name)
    if extension is None:
        extension = ['svg', 'pdf', 'png', 'jpg']
        for fmt in extension:
            fmtdir = os.path.join(savedir, fmt)
            if not os.path.exists(fmtdir):
                os.makedirs(fmtdir)
            if timestamp:
                t = datetime.now()
                tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
                plotName = os.path.join(fmtdir, tmstp + '_' + name)
            else:
                plotName = os.path.join(fmtdir, name)
            plt.savefig(plotName + '.' + fmt)
    else:
        if not os.path.exists(savedir):
            os.makedirs(savedir)
        if timestamp:
            t = datetime.now()
            tmstp = datetime.strftime(t, '%Y-%m-%d_%H-%M-%S')
            plotName = os.path.join(savedir, tmstp + '_' + name)
        else:
            plotName = os.path.join(savedir, name)
        plt.savefig(plotName+extension)
    pass