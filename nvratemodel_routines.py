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
    
    B = 10e-3 # unit: T
    modeldict['B'] = B
    GSresonances = nv.get_GSresonances(**modeldict) # f+, f-
    print(GSresonances)


