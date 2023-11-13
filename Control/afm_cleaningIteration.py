from qs3.utils import logger
from qs3.utils.asyncqt import Runner, Delay

AFM = microscope.afmScanControl

async def afmCleanerStep():
    # try:
    #     AFM.restoreExperimentSettings(AFM.scanSettings)
    #     # logger.info('AFM Cleaner: New step settings correctly loaded')
    # except Exception:
    #     logger.error('AFM Cleaner: Failed to load new settings for cleaning step')
    
    AFM.restoreExperimentSettings(AFM.scanSettings)
    # print(f'AFM Cleaner: Step will take {AFM.scanSettings["scanDuration"] / 60} min')
    try:
        if not AFM.isRunning():
            # AFM.restoreExperimentSettings(AFM.scanSettings)
            AFM.startScan()
            # AFM.sigScanFinished.disconnect()
            logger.info(f'AFM Cleaner: Cleaning step started')
    except Exception:
        logger.error('AFM Cleaner: Could not start cleaning step')  

async def afmCleaner(iterations: int=1):
    global counter
    logger.info(f'AFM Cleaner: Configured {iterations} steps and will last {AFM.scanSettings["scanDuration"] * iterations / 60} min')
    try:
        AFM.sigScanFinished.connect(onFinish)
        while counter < iterations:
            # AFM.sigScanFinished.connect(onFinish)
            await afmCleanerStep()
            await Delay(AFM.scanSettings["scanDuration"]*1.1)
        print('cleaning done')
        counter = 0
        AFM.sigScanFinished.disconnect()
    except Exception as e:
        print(e)
        logger.error('AFM Cleaner: Failed reshaping the scan')
    # AFM.sigScanFinished.disconnect()

def writeSettings(center: tuple, wh: tuple, rc: tuple, fast_axis='x', speed: float=1e-6):
    if fast_axis == 'x':
        fast = 1
        time = wh[1]/speed
        duration = time * rc[0]
    elif fast_axis == 'y':
        fast = 2
        time = wh[0]/speed
        duration = time * rc[1]
    else:
        raise TypeError('AFM Cleaner: Fast axis must be str \'x\' or \'y\'')    

    settings = {
        'centerX': center[0],
        'centerY': center[1],
        'width': wh[0],
        'height': wh[1],
        'rows': rc[0],
        'columns': rc[1],
        'duration': time,
        'fastAxis': fast,
        'scanDuration': duration
    }

    return settings

def rescaleSettings(settings: dict, scaling: float=0.5):
    settings['width'] = settings['width'] * scaling
    settings['height'] = settings['height'] * scaling
    settings['rows'] = int(settings['rows'] * scaling)
    settings['columns'] = int(settings['columns'] * scaling)
    return settings   

def start_step():
    AFM._stepRunner = Runner(afmCleanerStep())
    AFM._stepRunner.start()

def start_cleaner(iterations: int=1):
    AFM._cleanerRunner = Runner(afmCleaner(iterations))
    AFM._cleanerRunner.start()

def onFinish():
    global counter
    counter += 1
    AFM.scanSettings = rescaleSettings(AFM.scanSettings)
    # AFM.sigScanFinished.disconnect()
    print('step finished correctly')
    pass

# dummy settings
if __name__=="__main__":
    counter = 0
    dummy_settings = writeSettings((1.5e-6, 1.5e-6), (1e-6, 1e-6), (5, 5))
    AFM.scanSettings = dummy_settings # use this property to define the settings