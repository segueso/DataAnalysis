import nvratemodel as nv
import numpy as np
from copy import deepcopy
import matplotlib.pyplot as plt



#%% GS Splitting to B_NV conversion factor
if 1:
    Bmin = 5e-3 # unit: T
    Bmax = 15e-3 # unit: T
    thetaB = np.radians(25) # unit: rad
    T = 10 # unit: K
    
    saveit = False
    plotit = True
    
    
    modeldict = nv.makeModelDict(thetaB=thetaB, T=T)
    # nv.printModelDict(modeldict)
    
    if saveit:
        savepath = nv.PATH_DATA # in PC User folder
    else:
        savepath = None
    
    resdict = nv.simulateEigenVsParam(path=savepath, plot=plotit,
                          xParamName='B', x=np.linspace(Bmin, Bmax, 100),
                          plotES=False, plotAvgES=False, plotOrbES=False,
                          **modeldict)
    
    
    #-- plot the relative deviation from the aligned factor:
    xParamName = resdict['xParamName']
    x = np.array(resdict['x'])
    GSresonancesGrad = np.array(resdict['GSresonancesGrad']) # unit: Hz
    
    gradient_aligned = nv.B_convfactor_GSandES
    xunit, xscaled = nv.scaleParam((xParamName,x)) # scale to unit mT for plotting
    
    name = 'Change in gradient of resonances of Hamiltonian vs aligned case\n{}'.format(
        ''.join([
            nv.getParamStr((key, value))+', '
            if key in ['thetaB', 'phiB', 'B', 'Eperp', 'phiE', 'T'] else ''
            for key, value in modeldict.items()
            ])[:-2]
        )
    figResonancesGradientrel = plt.figure(figsize=(9,5))
    figResonancesGradientrel.suptitle(name)
    figResonancesGradientrel.set_tight_layout(True)
    axes = figResonancesGradientrel.add_subplot(111)
    resNames = [r'$f_+$',r'$f_-$']
    for i in range(GSresonancesGrad.shape[1]):
        axes.plot(xscaled, 100*(np.abs(GSresonancesGrad[:,i])-gradient_aligned)/gradient_aligned,
                  label=f'{resNames[i]} of GS', linestyle='dashed')
    axes.set_xlabel(f'{xParamName} [{xunit}]')
    axes.set_ylabel(r'$\Delta \frac{d E}{d B}$ [%]')
    axes.set_xlim(xscaled.min())
    axes.grid(True)
    axes.legend(fontsize='small')



#%% fit function for position of GS resonances to B_NV
if 1:
    
    # resonances = np.array([2.9474e9, 2.7472e9])    # From screenshot 20200402 software sweep see both resonances: Convert to normal situation: 2.647+0.100 = 2.7474 and 2.847+0.100 = 2.9472
    resonances = np.array([2.978955e9, 2.762485e9])    # From screenshot in 20200925_CandCts_vs_T_SF12-16.pptx: Convert to normal situation: (2.66097+2.66400)/2+0.100 = 2.762485 and (2.87744+2.88047)/2+0.100 = 2.978955
    T = 294 # unit: K
    
    # test by hand/initial guesses:
    B = 3.57 # unit: mT
    thetaB = 45 # unit: deg
    
    # range to investigate:
    B_min, B_max = (0, 10) # unit: mT
    thetaB_min, thetaB_max = (0,180) # unit: deg
    
    modeldict = nv.makeModelDict()
    modeldict['B'] = B*1e-3
    modeldict['thetaB'] = np.radians(thetaB)
    modeldict['T'] = T
    
    GSresonances = nv.get_GSresonances(**modeldict) # f+, f-
    print('initial guess error [MHz]: ', (GSresonances-resonances)/1e6)
    
    # fit for minimum:
    def fitfunc(x):
        B, thetaB = x
        modeldict['B'] = B*1e-3
        modeldict['thetaB'] = np.radians(thetaB)
        GSresonances = nv.get_GSresonances(**modeldict) # f+, f-
        return np.linalg.norm((GSresonances-resonances)/1e6) # unit: error in MHz
    
    from scipy.optimize import minimize

    res = minimize(fitfunc, (B, thetaB), bounds=((B_min, B_max),(thetaB_min, thetaB_max)))
    print(res)
    GSresonances = nv.get_GSresonances(**nv.makeModelDict(T=T, B=res.x[0]*1e-3, thetaB=np.radians(res.x[1]))) # f+, f-
    print('fit result error [MHz]: ', (GSresonances-resonances)/1e6)
    
    import matplotlib.colors as pltcls
    num = 50
    x1, x2 = np.meshgrid(np.linspace(B_min,B_max, num), np.linspace(thetaB_min,thetaB_max, num))
    f = lambda B, thetaB: fitfunc((B, thetaB))
    f = np.vectorize(f)
    y = f(x1,x2)
    plt.imshow(y, extent=[B_min,B_max,thetaB_min,thetaB_max], aspect=B_max/thetaB_max,
               origin='lower', norm=pltcls.LogNorm())
    plt.xlabel('B [mT]')
    plt.ylabel('thetaB [°]')
    plt.colorbar(label='Error [MHz]')
    plt.plot(res.x[0], res.x[1], color='red', ls='', marker='o')
    plt.show()
    


