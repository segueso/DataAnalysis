import os

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

def saveFigure(path: str, name: str, timestamp: bool=False, extension: str=None):
    savedir = os.path.join(path, 'plots')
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