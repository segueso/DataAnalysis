# todo: more to load? and why not ALL the ones from xystage (how would comanderror work best?)
# is the code below fine?
# script stops working when moving is requested by goto button while running. -> I think this code catches the error that is correctly thrown in this case... do we have to put try except around all await?
# do we need a finally to release the lock again???

from qs3.utils.async import Runner, Delay, CancelledError
from qs3.utils import lock, logger

# run this file by in console: run -i "C:\scratch\VarT NV scripts\Control\wiggleFastAxis.py"
# the -i is to import the namespace of microscope, which is by default available in the console but not in the run.
# see also the scripts folder in qs3 for how this works!


async def wiggle(wiggleStart, wiggleEnd, wiggleCycles=100):
    """
    Move wiggleCycles times from (x,y)=wiggleStart to (x,y)=wiggleEnd and back.
    Units are SI as all QS3.
    """
    try:
        xi = float(wiggleStart[0])
        yi = float(wiggleStart[1])
        xf = float(wiggleEnd[0])
        yf = float(wiggleEnd[1])
        deltax = abs(xf-xi)
        deltay = abs(yf-yi)
    except:
        logger.error('Wiggle-Tool: Wrong position declaration')
        return
    wiggleTime = 0
    if microscope.xystage.velocity() != 0:
        maxDist = max(deltax, deltay)
        wiggleTime = wiggleCycles * 2 * maxDist / microscope.xystage.velocity()
    try:
        microscope.xystage.acquireLock()
    except lock.LockError:
        logger.error('Wiggle-Tool: Failed to move the scanning tip - the component is busy or unavailable')
        return
    try:
        logger.info('Wiggle-Tool: Running wiggle task will take {:.0f}min'.format(wiggleTime/60))
        await microscope.xystage.asyncOps.SetPosition((xi, yi))
        for i in range(wiggleCycles):
            await microscope.xystage.asyncOps.SetPosition((xf, yf))
            # await Delay(1)  # for testing with Dummy backend
            await microscope.xystage.asyncOps.SetPosition((xi, yi))
            # await Delay(1)  # for testing with Dummy backend
            # if i % 10 == 0:
            #     print("Wiggle-Tool: cycle {}/{}".format(i, wiggleCycles))
        logger.info('Wiggle-Tool: Wiggle task done')
    except microscope.xystage.CommandError as e:
        logger.error(e)
    except CancelledError:
        logger.error('Wiggle-Tool: Task cancelled')
    finally:
        microscope.xystage.releaseLock()
        return


wiggleStart = (1e-6, 1e-6)
wiggleEnd = (2e-6, 2e-6)
wiggleCycles = 20
# r = Runner(wiggle(wiggleStart, wiggleEnd, wiggleCycles))
# r.start()  # after this was executed, Runner has to be re-initiated
# r.cancelOperationInProgress()  # this stops the task properly




############
# Old Code #
############
#
# async def wiggleSingleAxis(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles=100):
#     if wiggleAxis == 'x':
#         xi = wiggleStart
#         yi = wiggleSetSlowAxisPoint
#         xf = wiggleEnd
#         yf = wiggleSetSlowAxisPoint
#     elif wiggleAxis == 'y':
#         xi = wiggleSetSlowAxisPoint
#         yi = wiggleStart
#         xf = wiggleSetSlowAxisPoint
#         yf = wiggleEnd
#     else:
#         logger.error('Wiggle-Tool: Wrong axis declaration')
#         return
#     wiggleTime = 0
#     if microscope.xystage.velocity() != 0:
#         wiggleTime = wiggleCycles * 2 * abs(wiggleStart - wiggleEnd) / microscope.xystage.velocity()
#     try:
#         microscope.xystage.acquireLock()
#         logger.info('Wiggle-Tool: Running wiggle task will take {:.0f}min'.format(wiggleTime/60))
#         await microscope.xystage.asyncOps.SetPosition((xi, yi))
#         for i in range(wiggleCycles):
#             await microscope.xystage.asyncOps.SetPosition((xf, yf))
#             # await Delay(1)  # for testing with Dummy backend
#             await microscope.xystage.asyncOps.SetPosition((xi, yi))
#             # await Delay(1)  # for testing with Dummy backend
#             if i % 10 == 0:
#                 print("Wiggle-Tool: cycle {}/{}".format(i, wiggleCycles))
#         microscope.xystage.releaseLock()
#     except lock.LockError:
#         logger.error('Wiggle-Tool: Failed to move the scanning tip - the component is busy or unavailable')
#         return
#     except microscope.xystage.CommandError as e:
#         logger.error(e)
#         return
#     except CancelledError:
#         logger.error('Wiggle-Tool: Task cancelled')
#         return

# wiggleStart = 1.4e-6
# wiggleEnd = 2.2e-6
# wiggleSetSlowAxisPoint = 1.9e-6
# wiggleAxis = 'y'
# wiggleCycles = 100
# r = Runner(wiggleSingleAxis(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles))
# r.start()
# r.cancelOperationInProgress() # this stops the task properly


########

# # for testing:
# class Stage:
#     def setPosition(self, pos, blocking=True):
#         print(pos)
#     def velocity(self):
#         return 1
#
# stage = microscope.xystage.backend
# # stage = Stage()  # for testing
#
# def wiggle(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles=100):
#     if wiggleAxis == 'x':
#         xi = wiggleStart
#         yi = wiggleSetSlowAxisPoint
#         xf = wiggleEnd
#         yf = wiggleSetSlowAxisPoint
#
#     if wiggleAxis == 'y':
#         xi = wiggleSetSlowAxisPoint
#         yi = wiggleStart
#         xf = wiggleSetSlowAxisPoint
#         yf = wiggleEnd
#
#     #print('wiggle starting')
#     stage.setPosition([xi,yi], blocking=True)
#     for i in range(wiggleCycles):
#         #print('cycle {}/{}'.format(iter, wiggleCycles))
#         stage.setPosition([xf,yf], blocking=True)
#         stage.setPosition([xi,yi], blocking=True)
#     #print('wiggle done')
#
#
# wiggleStart = 1.4e-6
# wiggleEnd = 2.2e-6
# wiggleSetSlowAxisPoint = 1.9e-6
# wiggleAxis = 'y'
# wiggleCycles = 100
#
# wiggleTime = wiggleCycles*2*abs(wiggleStart-wiggleEnd)/stage.velocity()
# print('wiggle will take {:.0f}min'.format(wiggleTime/60))
# wiggle(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles) # run it