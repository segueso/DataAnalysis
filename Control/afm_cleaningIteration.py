from qs3.utils.asyncqt import Runner, CancelledError
from qs3.utils import lock, logger

from qs3.core.afm import afm

import numpy as np

async def afmCleaner(center: tuple, wh: tuple, rc: tuple, fast_axis='x', rep: int=1, speed: float=None):
    
    center = (1e-6, 1e-6)
    wh = (0.5e-6, 0.5e-6)
    rc = (50, 50)
    fast_axis = 'y'
    speed = 1e-6/1 # 1 um/s

    AFM = afm.AFM()
    control = AFM.afmScanControl
    time = wh[1]/speed

    if fast_axis == 'x':
        control.

    settings = {
        'centerX': center[0],
        'centerY': center[1],
        'width': wh[0],
        'height': wh[1],
        'rows': rc[0],
        'columns': rc[1],
        'duration': time
    }

    for p in control.scanParameters.children():
        if p.name() in settings.keys():
            p.setValue(settings[p.name()])


    # # read scan limits
    # try:
    #     xi = float(center[0] - wh[0]/2)
    #     yi = float(center[1] - wh[1]/2)
    #     xf = float(center[0] + wh[0]/2)
    #     yf = float(center[1] + wh[1]/2)
    # except Exception:
    #     logger.error('AFM Cleaner: Wrong position declaration.')
    
    # # lock acquisition for xy scanner
    # try:
    #     microscope.xystage.acquireLock()
    # except lock.LockError:
    #     logger.error('AFM Cleaner: Failed to move xy stage - component busy or unavailable')
    #     return
    
    # # setting a different scanning speed
    # if speed is not None:
    #     default_speed = microscope.xystage.velocity()
    #     microscope.xystage.setVelocity(float(speed))
    #     logger.info('AFM Cleaner: xy stage speed is set to {:.3f} V/s'.format(microscope.xystage.velocity()/1e-6))
    
    # scan_duration = 0
    # if microscope.xystage.velocity() != 0:
    #     scan_duration = 
    

async def cleanerIteration(scaling, iterations0):
    pass