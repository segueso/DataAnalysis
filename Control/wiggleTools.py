from qs3.utils.asyncqt import Runner, Delay, CancelledError
from qs3.utils import lock, logger
import numpy as np


async def wiggleWindow(wiggleStart, wiggleEnd, wiggleCycles=20, wiggleVelocity=None):
    """
    Move wiggleCycles times from (x,y)=wiggleStart to (x,y)=wiggleEnd and back.
    If specified, the xystage speed is changed to wiggleVelocity for the duration of this task.
    Units are SI as all QS3.
    """
    try:
        xi = float(wiggleStart[0])
        yi = float(wiggleStart[1])
        xf = float(wiggleEnd[0])
        yf = float(wiggleEnd[1])
        deltax = abs(xf-xi)
        deltay = abs(yf-yi)
        wiggleCycles = int(wiggleCycles)
    except:
        logger.error('Wiggle-Tool: Wrong position declaration')
        return
    try:
        microscope.xystage.acquireLock()
    except lock.LockError:
        logger.error('Wiggle-Tool: Failed to move the scanning tip - the component is busy or unavailable')
        return
    if wiggleVelocity is not None:
        defaultVelocity = microscope.xystage.velocity()
        microscope.xystage.setVelocity(float(wiggleVelocity))
        logger.info('Wiggle-Tool: xystage velocity set to {:.3f} um/s'.format(microscope.xystage.velocity()/1e-6))
    wiggleTime = 0
    if microscope.xystage.velocity() != 0:
        maxDist = max(deltax, deltay)
        wiggleTime = wiggleCycles * 2 * maxDist / microscope.xystage.velocity()
    logger.info('Wiggle-Tool: Running wiggle task will take {:.1f} min'.format(wiggleTime/60))
    try:
        await microscope.xystage.asyncOps.SetPosition((xi, yi))
        for i in range(wiggleCycles):
            await microscope.xystage.asyncOps.SetPosition((xf, yf))
            # await Delay(0.5)  # for testing with Dummy backend
            await microscope.xystage.asyncOps.SetPosition((xi, yi))
            # await Delay(0.5)  # for testing with Dummy backend
            # if i % 10 == 0:
            #     print("Wiggle-Tool: cycle {}/{}".format(i, wiggleCycles))
        logger.info('Wiggle-Tool: Wiggle task done')
    except microscope.xystage.CommandError as e:
        logger.error(e)
    except CancelledError:
        logger.error('Wiggle-Tool: Task cancelled')
    finally:
        if wiggleVelocity is not None:
            microscope.xystage.setVelocity(defaultVelocity)
            logger.info('Wiggle-Tool: xystage velocity set to {:.3f} um/s'.format(microscope.xystage.velocity()/1e-6))
        microscope.xystage.releaseLock()
        return


wiggleStart = (1e-6, 1e-6)
wiggleEnd = (2e-6, 2e-6)
wiggleCycles = 20 # 40
wiggleVelocity = None # 1e-6/1
runWiggleWindow = Runner(wiggleWindow(wiggleStart, wiggleEnd, wiggleCycles=wiggleCycles, wiggleVelocity=wiggleVelocity))
runWiggleWindow.start()  # after this was executed, Runner has to be re-initiated
# runWiggleWindow.cancelOperationInProgress()  # this stops the task properly


async def wiggleToPoint(wiggleEnd, wiggleRadius, minPos, maxPos, wiggleCycles=20, wiggleVelocity=None):
    """
    Approach point (x,y)=wiggleEnd in wiggleCycles steps by oscillating with decreasing amplitude around it.
    Initial amplitude is (r_x,r_y)=wiggleRadius.
    Movement is clipped to range within x_max=y_max=maxPos and x_min=y_min=minPos.
    If specified, the xystage speed is changed to wiggleVelocity for the duration of this task.
    Units are SI as all QS3.
    """
    try:
        xf = float(wiggleEnd[0])
        yf = float(wiggleEnd[1])
        xR = abs(float(wiggleRadius[0]))
        yR = abs(float(wiggleRadius[1]))
        cycles = int(wiggleCycles * 2)
        minPos = float(minPos)
        maxPos = float(maxPos)
    except:
        logger.error('Wiggle-Tool: Wrong position declaration')
        return
    posList = []
    for i in range(cycles+1):
        amplitude = (cycles-i)/cycles
        xi = xf + xR * amplitude * (-1)**i
        yi = yf + yR * amplitude * (-1)**i
        posList.append((xi, yi))
    posList = np.clip(np.array(posList), a_min=minPos, a_max=maxPos)
    try:
        microscope.xystage.acquireLock()
    except lock.LockError:
        logger.error('Wiggle-Tool: Failed to move the scanning tip - the component is busy or unavailable')
        return
    if wiggleVelocity is not None:
        defaultVelocity = microscope.xystage.velocity()
        microscope.xystage.setVelocity(float(wiggleVelocity))
        logger.info('Wiggle-Tool: xystage velocity set to {:.3f} um/s'.format(microscope.xystage.velocity()/1e-6))
    wiggleTime = 0
    if microscope.xystage.velocity() != 0:
        dist = np.sqrt((np.diff(posList, axis=0)**2).sum(axis=1)).sum(axis=0)
        wiggleTime = dist / microscope.xystage.velocity()
    logger.info('Wiggle-Tool: Running wiggle task will take {:.1f} min'.format(wiggleTime/60))
    try:
        for i in range(posList.shape[0]):
            await microscope.xystage.asyncOps.SetPosition(tuple(posList[i]))
            # await Delay(0.5)  # for testing with Dummy backend
            # if i % 20 == 0:
            #     print("Wiggle-Tool: cycle {}/{}".format(i//2, wiggleCycles))
        logger.info('Wiggle-Tool: Wiggle task done')
    except microscope.xystage.CommandError as e:
        logger.error(e)
    except CancelledError:
        logger.error('Wiggle-Tool: Task cancelled')
    finally:
        if wiggleVelocity is not None:
            microscope.xystage.setVelocity(defaultVelocity)
            logger.info('Wiggle-Tool: xystage velocity set to {:.3f} um/s'.format(microscope.xystage.velocity()/1e-6))
        microscope.xystage.releaseLock()
        return

# minPos = 0e-6
# maxPos = 4e-6
# NOTE: below only works for backends that use this syntax!
limitsDict = microscope.xystage.scanRange()
minPos = limitsDict["xMin"]
maxPos = limitsDict["xMax"]
wiggleEnd = (1e-6, 1e-6)
wiggleRadius = (0.5e-6, 0.5e-6)
wiggleCycles = 20
wiggleVelocity = None
runWigglePoint = Runner(wiggleToPoint(wiggleEnd, wiggleRadius, minPos, maxPos, wiggleCycles, wiggleVelocity=wiggleVelocity))
runWigglePoint.start()  # after this was executed, Runner has to be re-initiated
# runWigglePoint.cancelOperationInProgress()  # this stops the task properly
