from qs3.utils.async import Runner, Delay, CancelledError
async def wiggletask(wiggleStart, wiggleEnd, wiggleSetSlowAxisPoint, wiggleAxis, wiggleCycles=100):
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
    i = 0
    microscope.xystage.acquireLock()
    try:
        await microscope.xystage.asyncOps.SetPosition((xi, yi))
    except CancelledError:
        print('Cancelled')
        microscope.xystage.releaseLock()
        return
    for iter in range(wiggleCycles):
        try:
            await microscope.xystage.asyncOps.SetPosition((xf, yf))
            await microscope.xystage.asyncOps.SetPosition((xi, yi))
        except CancelledError:
            print('Cancelled')
            microscope.xystage.releaseLock()
            return
        if i % 10 == 0:
            print("wigglecycle: {}".format(i))
        i += 1
    microscope.xystage.releaseLock()

wiggleStart = 1.4e-6
wiggleEnd = 2.2e-6
wiggleSetSlowAxisPoint = 1.9e-6
wiggleAxis = 'y'
wiggleCycles = 100
wiggleTime = wiggleCycles*2*abs(wiggleStart-wiggleEnd)/microscope.xystage.velocity()
print('wiggle will take {:.0f}min'.format(wiggleTime/60))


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
    for iter in range(wiggleCycles):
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