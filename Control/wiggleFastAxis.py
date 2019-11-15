from qs3.utils.async import Runner, Delay, CancelledError
from qs3.utils import lock, logger

# todo: more to load? and why not ALL the ones from xystage (how would comanderror work best?)
# is the code below fine?
# script stops working when moving is requested by goto button while running. -> I think this code catches the error that is correctly thrown in this case... do we have to put try except around all await?

async def wiggletask(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles=100):
    if wiggleAxis == 'x':
        xi = wiggleStart
        yi = wiggleSetSlowAxisPoint
        xf = wiggleEnd
        yf = wiggleSetSlowAxisPoint
    elif wiggleAxis == 'y':
        xi = wiggleSetSlowAxisPoint
        yi = wiggleStart
        xf = wiggleSetSlowAxisPoint
        yf = wiggleEnd
    else:
        logger.error('Wrong wiggle axis declaration')
        return
    wiggleTime = 0
    if microscope.xystage.velocity() != 0:
        wiggleTime = wiggleCycles * 2 * abs(wiggleStart - wiggleEnd) / microscope.xystage.velocity()
    try:
        microscope.xystage.acquireLock()
        logger.info('Running wiggle task will take {:.0f}min'.format(wiggleTime/60))
        await microscope.xystage.asyncOps.SetPosition((xi, yi))
        for i in range(wiggleCycles):
            await microscope.xystage.asyncOps.SetPosition((xf, yf))
            await microscope.xystage.asyncOps.SetPosition((xi, yi))
            if i % 10 == 0:
                print("wigglecycle: {}".format(i))
        microscope.xystage.releaseLock()
    except lock.LockError:
        logger.error('Failed to move the scanning tip - the component is busy or unavailable')
    except microscope.xystage.CommandError as e:
        logger.error(e)
    except CancelledError:
        logger.error('Wiggle task cancelled')

wiggleStart = 1.4e-6
wiggleEnd = 2.2e-6
wiggleSetSlowAxisPoint = 1.9e-6
wiggleAxis = 'y'
wiggleCycles = 100
#wiggleTime = wiggleCycles*2*abs(wiggleStart-wiggleEnd)/microscope.xystage.velocity()
#print('wiggle will take {:.0f}min'.format(wiggleTime/60))

r = Runner(wiggletask(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles))
r.start()
# r.cancelOperationInProgress() # this stops the task properly







############
# Old Code #
############

# for testing:
class Stage:
    def setPosition(self, pos, blocking=True):
        print(pos)
    def velocity(self):
        return 1

stage = microscope.xystage.backend
# stage = Stage()  # for testing

def wiggle(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles=100):
    if wiggleAxis == 'x':
        xi = wiggleStart
        yi = wiggleSetSlowAxisPoint
        xf = wiggleEnd
        yf = wiggleSetSlowAxisPoint
    
    if wiggleAxis == 'y':
        xi = wiggleSetSlowAxisPoint
        yi = wiggleStart
        xf = wiggleSetSlowAxisPoint
        yf = wiggleEnd
    
    #print('wiggle starting')
    stage.setPosition([xi,yi], blocking=True)
    for i in range(wiggleCycles):
        #print('cycle {}/{}'.format(iter, wiggleCycles))
        stage.setPosition([xf,yf], blocking=True)
        stage.setPosition([xi,yi], blocking=True)
    #print('wiggle done')


wiggleStart = 1.4e-6
wiggleEnd = 2.2e-6
wiggleSetSlowAxisPoint = 1.9e-6
wiggleAxis = 'y'
wiggleCycles = 100

wiggleTime = wiggleCycles*2*abs(wiggleStart-wiggleEnd)/stage.velocity()
print('wiggle will take {:.0f}min'.format(wiggleTime/60))
wiggle(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles) # run it