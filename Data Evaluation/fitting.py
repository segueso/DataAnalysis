# -*- coding: utf-8 -*-
"""
Created on Tue Jul 20 14:37:08 2021

@author: sternst
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, least_squares


###################
## Aux Functions ##
###################
def makeFitPlotLabel(paramsNames, fitparams, fiterrs, paramsFitFlags):
    string = 'Fit:\n{}'.format(''.join([
                   '{}: {:.1e} +/- {:.1e} {}\n'.format(
                           paramsNames[i], fitparams[i], fiterrs[i], 'fix' if not paramsFitFlags[i] else '')
                   for i in range(len(fitparams))
                   ]))
    return string

def flatten2DList(L):
    return [item for sublist in L for item in sublist]

def like2DList(L, value=0.):
    return  [[value for j in sublist] for sublist in L]


########################################################
# Curve fitting routine that supports fixed parameters #
########################################################
def curvefit(func, xdata, ydata, estims, fitflags, sigma=None, bounds=None, **kwargs):
    """
    Curve fitting routine that supports fixed parameters.
    Based on scipy.optimize.curve_fit, for more Details see there:
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.leastsq.html#scipy.optimize.leastsq
    
    Parameters
    ----------
    func : model function used for fit. Takes x as first argument, then all N ordered parameters.
    xdata : xdata to fit to. 1D numpy array.
    ydata : ydata to fit to. 1D numpy array.
    estims : estimates/fixed parameter values. 1D numpy array of length N.
    fitflags : set which parameters are fitted/fix. list of length N with bool-type elements.
    sigma : errors on ydata. 1D numpy array. Optional.
    bounds : bounds within which fit routine optimizes. tuple of two 1D numpy arrays of length N. Optional.
    kwargs : Keyword arguments passed to scipy.optimize.curve_fit or further
             to .leastsq for method='lm' (default for bounds=None) or .least_squares otherwise.
             E.g. with method='lm': epsfcn, factor, diag, ...
             E.g. with method='trf' or 'dogbox': jac, diff_step, x_scale, ...

    Returns
    -------
    fullParams : full set of parameters that func takes, composed of fitted and fixed. tuple of length N.
    fullParams_err : sigmas corresponding to fullParams, fixed ones have value 0. tuple of length N.
    
    
    Hints
    -----
    When the fit does not move the fitted value away from the estimate and/or gives unrealistic small error for it:
    Try the kwargs (comes at the price of increased computation time):
    method='trf', jac='3-point', x_scale=paramsEstim
    Also setting the bounds to the right order of magnitude helps a lot.

    """
    if not True in fitflags:
        return estims, np.zeros(len(fitflags))
    
    fitParamEstim = []
    for i in range(len(fitflags)):
        if fitflags[i]:
            fitParamEstim.append(estims[i])
    
    fitParamBounds = [np.array([]), np.array([])]
    if bounds is None:
        fitParamBounds = [-np.inf, np.inf]
    else:
        for i in range(len(fitflags)):
            if fitflags[i]:
                fitParamBounds[0] = np.append(fitParamBounds[0], bounds[0][i])
                fitParamBounds[1] = np.append(fitParamBounds[1], bounds[1][i])
    
    if sigma is None:
        absolute_sigma = False
    else:
        absolute_sigma = True
    
    if 'x_scale' in kwargs.keys():
        if type(kwargs['x_scale']) != type('jac'):
            try:
                fitx_scale = []
                for i in range(len(fitflags)):
                    if fitflags[i]:
                        fitx_scale.append(kwargs['x_scale'][i])
                kwargs['x_scale'] = fitx_scale
            except TypeError:
                pass # x_scale = 1.0
    if 'diag' in kwargs.keys():
        fitdiag = []
        for i in range(len(fitflags)):
            if fitflags[i]:
                fitdiag.append(kwargs['diag'][i])
        kwargs['diag'] = fitdiag
    if 'diff_step' in kwargs.keys():
        if kwargs['diff_step'] is not None:
            fitdiff_step = []
            for i in range(len(fitflags)):
                if fitflags[i]:
                    fitdiff_step.append(kwargs['diff_step'][i])
            kwargs['diff_step'] = fitdiff_step
    
    
    def makeFullParams(fitparams, flags=fitflags, est=estims):
        params = []
        fitidx = 0
        for i in range(len(flags)):
            if flags[i]:
                params.append(fitparams[fitidx])
                fitidx += 1
            else:
                params.append(est[i])
        return tuple(params)
    func = np.vectorize(func)  # this is required to tell numpy that the function f acts element vise, not with x as the whole array upon f(xarray, ...)
    fitfunc = lambda x, *fitParams: func(x, *makeFullParams(fitParams))
    fitoptimal, covariance = curve_fit(fitfunc,
                                       xdata,
                                       ydata,
                                       sigma=sigma,
                                       p0=fitParamEstim,
                                       absolute_sigma=absolute_sigma, # https://stackoverflow.com/questions/31704940/using-the-absolute-sigma-parameter-in-scipy-optimize-curve-fit
                                       bounds=fitParamBounds,
                                       **kwargs,
                                       )
    fiterr = np.sqrt(np.diag(covariance))
    fullParams = makeFullParams(fitoptimal, flags=fitflags, est=estims)
    fullParams_err = makeFullParams(fiterr, flags=fitflags, est=np.zeros(len(fitflags)))
    return fullParams, fullParams_err


#####################################################################
# Simultaneous curve fitting routine that supports fixed parameters #
#####################################################################
def makeFullParams(fitparams, estims, fitParamIdxs):
    """Given a 1D list of actual fit parameters, return the full 2D list of all parameters."""
    fullparams = like2DList(estims, value=None)
    for i in range(len(estims)):
        for j in range(len(estims[i])):
            idx = fitParamIdxs[i][j]
            if idx is not False:
                fullparams[i][j] = fitparams[idx]
            else:
                fullparams[i][j] = estims[i][j]
    return fullparams

def printfitstatus(optResult, redchi2, fitParamNames, perr):
    d = {-1:"improper input parameters status returned from MINPACK",
          0:"the maximum number of function evaluations is exceeded",
          1:"gtol termination condition is satisfied",
          2:"ftol termination condition is satisfied",
          3:"xtol termination condition is satisfied",
          4:"Both ftol and xtol termination conditions are satisfied",
         }
    print("Fit {}. Reduced chi**2={:.1f}. Status: {}.".format(
        'successfull' if optResult.success else 'failed',
        redchi2, d[optResult.status]))
    print(makeFitPlotLabel(fitParamNames, optResult.x, perr, [True for i in range(len(fitParamNames))]))

def residuals(fitparams, xdata, ydata, funcs, estims, fitParamIdxs, sigma=None):
    """
    Given 1D list of fitparams, return a 1D array of the fit residuals.
    This residuals array is used by the scipy least_squares() method.
    Its algorithm constructs the "cost function" as 1/2*sum(residuals**2).
    Why the 1/2* ? I dont know and it does not matter for the optimization.
    Residuals are (y - f(x))/sigma.
    """
    residuals = []
    fullparams = makeFullParams(fitparams, estims, fitParamIdxs)
    for i in range(len(funcs)):
        if not sigma:
            thissigma = 1.
        else:
            thissigma = sigma[i]
        residuals.append( (ydata[i] - funcs[i](xdata[i], *fullparams[i]))/thissigma ) # this is (vector - vector)/vector.
    return np.concatenate(residuals)

def calculateFitErrors(optResult, absolute_sigma=False):
    """
    Get the 1 sigma fit errors, the covariance matrix, and the reduced chi**2
    for the outcome of a fit result optResult.
    
    Based on
    https://stackoverflow.com/questions/42388139/how-to-compute-standard-deviation-errors-with-scipy-optimize-least-squares
    and http://numerical.recipes/book/book.html
    Correctness of output was checked agains output of curve_fit() when given
    the same fit problems.
    
    Meaning of reduced chi**2:
    https://en.wikipedia.org/wiki/Reduced_chi-squared_statistic
    
    Ignore covariances of fit parameters to obtain the fit errors perr!
    """
    # The inverse of the Hessian matrix of the cost function is the covariance
    # matrix of the fit. Here, the Hessian matrix is approximated from
    # optResult.jac output of least_squares(). More see
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares

    # The code below to obtain the covariance matrix is formally the same as the following simpler one,
    # but the above has the major advantage that it works even when the Jacobian is close to degenerate,
    # which is a common occurrence in real-world least-squares fits:
    # cov = linalg.inv(res.jac.T @ res.jac)  # covariance matrix when jac not degenerate

    U, s, Vh = np.linalg.svd(optResult.jac, full_matrices=False)
    tol = np.finfo(float).eps*s[0]*max(optResult.jac.shape)
    w = s > tol
    cov = (Vh[w].T/s[w]**2) @ Vh[w]  # robust covariance matrix
    
    # If sigma is not provided, the residuals are not "correct" in the mathematical algorithm sense.
    # This meas, the reduced chi**2 (calculated as with sigmas=1) looses its meaning.
    # Likewise, the standard error of the fitted parameters cannot be calculated from cov above.
    # But what one can do is to assume the fit worked perfect, i.e. the reduced chi**2 has to be 1.
    # This is enforeced via absolute_sigma=False.
    # Under this assumption, one can calculate the fit errors as:    
    
    redchi2 = np.sum(optResult.fun**2)/(optResult.fun.size - optResult.x.size) # without sigmas, this does not have the fit metric meaning it otherwise has.
    # optResult.fun is same as residuals(optResult.x, xdata, ydata, funcs, estims, fitParamIdxs, sigma=sigma). optResult.cost*2 could also be used.
    if absolute_sigma is False:
        cov *= redchi2 # see also curve_fit() doc: cov with no sigmas given = "pcov(absolute_sigma=False, sigma given) = pcov(absolute_sigma=True, sigma given) * chisq(popt)/(M-N)"
        # mathematically correct cov ( assume sigmas included in chi**2=cost funct.=sum(res**2), res=(y_i-f_i)/sigma_i )
        redchi2 = 1 # since we enforced this now.
    perr = np.sqrt(np.diag(cov))     # 1sigma uncertainty on fitted parameters
    return perr, cov, redchi2

def simultaneouscurvefit(funcs, xdata, ydata, estims, fitflags, paramNames,
                          sigma=None, absolute_sigma=False, bounds=None,
                          printstatus=True, **kwargs):
    """
    Simultaneously fit several data sets with their respective, different functions. These functions
    can have partially shared variables, that are then fitted simultaneously accross the data sets.
    
    Note: If the various data sets vary significantly in magnitude, a bias towards fitting the larger
    values occurs, if no sigmas are provided. For more on this, see 'Using sigma' section below.
    
    For more help, see also curvefit() above.
    
    Parameters
    ----------
    funcs : list of callables, length M
        The functions to fit to the data sets. y[i]=funcs[i](x[i], *params).
    xdata : list of arrays (size N), length M
        Corresponding to ydata.
    ydata : list of arrays (size N), length M
        Corresponding to xdata.
    estims : list of lists (length K_i), length M
        estims[i] contains the list of estimated parameters for funcs[i].
    fitflags : list of lists (length K_i), length M
        fitflags[i] contains the fit flags for the parameters estims[i]. A flag is True if the
        parameter is fitted and False, if it is kept konstant at the estimated parameter value.
        More, see curvefit() above.
    paramNames : list of lists (length K_i), length M
        paramNames[i] contains the list of names of the parameters of funcs[i]. The name of a
        parameter is used to control the simultaneousness of the fit. Parameter with same name
        of different functions are fitted simultaneously. Unless fitflags fixes some of them. Then,
        only those with fitflags True are fitted simultaneously.
    bounds : 2-tuple of list (length M) of lists (length K_i)
        Upper and lower bounds on the parameters. No bounds (Default) and bounds change the type of
        minimization algorithm ('method' optional argument) that is used.
    sigma : list of arrays (size N), length M
        Uncertainties corresponding to ydata. If known, they should be used! If not available, one
        can use e.g. sigma[i]=np.ones_like(ydata[i])*np.amax(ydata[i]) and absolute_sigma=False.
        This gives the different data set fits similar weight in the residuals. If not specified,
        sigma = 1 is used. For more information, see 'Using sigma' section below.
    absolute_sigma : bool
        For more information refer to 'Using sigma' section below. Generally: If no sigmas are
        provided, one has to use absolute_sigma=False, otherwise the fit errors are not correct.
        If sigmas are provided, both False and True is reasonable, but if the sigmas are trustworthy,
        True should be used.
        
    Otherwise, same parameters as scipy least_squares() method.
    For more information, see scipy least_squares() documentation:
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html#scipy.optimize.least_squares
    More context (e.g. 'sigma' and 'absolute_sigma') can also be infered from the curve_fit() method,
    as it wrappes least_squares() for the same purpose as this function:
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html
    And the legacy function:
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.leastsq.html#scipy.optimize.leastsq
        
    
    Using sigma
    -----------
    If sigmas are not provided, absolute_sigma=False has to be used for the error estimation.
    
    If ydata sets vary significantly in magnitude, this will lead to fit dominance of the larger ones.
    It is the users respinsibility to specify sigma then.
    sigma is always a list of size len(funcs) with array of size ydata[i].size elements.
    If the provided sigma are the actual errors on the ydata, then this relative magnitude of ydata sets
    does not matter any more. See residuals() function above.
    
    If these errors are not available, the user can use e.g. ydata[i].max()
    for funcs[i]. This will normalize all functions in the calculation of the residuals. In that case,
    the user must set absolute_sigma=False, since otherwise the calculated errors are meaningless.
    
    Also note: mathematically stricktly speaking, the calculated errors are in all cases meaningless
    where absolute_sigma=False and the ydata is not normal distributed around funcs. Generally,
    systematic diviations are not accounted for in a correct manner in the fit. For that purpose,
    one can look at the reduced chi**2 if sigmas are provided and absolute_sigma=True. If it is 
    >>1, then the fit has systematic problems. Since absolute_sigma=False (required with no
    sigmas given) enforces that reduced chi**2 = 1, the fit metric of reduced chi**2 cannot be used.
    """
    
    if not True in flatten2DList(fitflags):
        if printstatus:
            print('Fit: output estimates.')
        return estims, like2DList(estims, value=0)

    # prepare possible kwargs to least_squares:
    x_scaleArray = False
    if 'x_scale' in kwargs.keys():
        if type(kwargs['x_scale']) != type('jac'):
            try:
                kwargs['x_scale'][0] # test whether array, list, tuple,... type
                x_scaleArray = True
            except TypeError:
                pass # x_scale = 1.0
    diff_stepArray = False
    if 'diff_step' in kwargs.keys():
        if kwargs['diff_step'] is not None:
            diff_stepArray = True
    
    # create 1D lists for the actual fit paramters:
    fitParamNames = []
    fitParamEstim = []
    fitParamBounds = ([], [])
    fitx_scale = []
    fitdiff_step = []
    # store, where in the 1D lists the full parameters (which have structure as estims ect.) can be found:
    fitParamIdxs = [] # same structure as estims ect.. Contains either indices for the 1D lists or False if not fitted.
    for i in range(len(paramNames)):
        idxlist = []
        for j, paraname in enumerate(paramNames[i]):
            if not fitflags[i][j]:
                idx = False # False in fitParamIdxs means: take value from estims.
            else:
                if paraname not in fitParamNames:
                    fitParamNames.append(paraname)
                    fitParamEstim.append(estims[i][j])
                    if bounds:
                        fitParamBounds[0].append(bounds[0][i][j]) # lower
                        fitParamBounds[1].append(bounds[1][i][j]) # upper
                    if x_scaleArray:
                        fitx_scale.append(kwargs['x_scale'][i][j])
                    if diff_stepArray:
                        fitdiff_step.append(kwargs['diff_step'][i][j])
                else: # paraname is already in fitParamNames
                    idx = fitParamNames.index(paraname)
                    if bounds:
                        if fitParamBounds[0][idx] != bounds[0][i][j] or fitParamBounds[1][idx] != bounds[1][i][j]:
                            raise ValueError("Inconsistent bounds on simulatneous fit parameter '{}'.".format(paraname))
                    if x_scaleArray:
                        if fitx_scale[idx] != kwargs['x_scale'][i][j]:
                            raise ValueError("Inconsistent x_scale on simulatneous fit parameter '{}'.".format(paraname))
                    if diff_stepArray:
                        if fitdiff_step[idx] != kwargs['diff_step'][i][j]:
                            raise ValueError("Inconsistent diff_step on simulatneous fit parameter '{}'.".format(paraname))
                idx = fitParamNames.index(paraname)
            idxlist.append(idx)
        fitParamIdxs.append(idxlist)
    if not bounds:
        fitParamBounds = (-np.inf, np.inf) # Default of least_squares().
    if x_scaleArray:
        kwargs['x_scale'] = fitx_scale
    if diff_stepArray:
        kwargs['diff_step'] = fitdiff_step
    
    optResult = least_squares(residuals, fitParamEstim,
                  args=(xdata, ydata, funcs, estims, fitParamIdxs), kwargs={'sigma': sigma},
                  bounds=fitParamBounds,
                  **kwargs,
                  )
    
    fullParams = makeFullParams(optResult.x, estims, fitParamIdxs)
    perr, cov, redchi2 = calculateFitErrors(optResult, absolute_sigma=absolute_sigma)    
    fullParams_err = makeFullParams(perr, like2DList(estims, value=0), fitParamIdxs)
    
    if printstatus:
        printfitstatus(optResult, redchi2, fitParamNames, perr)
    
    return fullParams, fullParams_err





if __name__ == "__main__":
    
#####################
# Test the curvefit #
#####################
    def func(x, a, b, c):
        return a*x+b+c*x**2
    func = np.vectorize(func)
    
    a_real = 2
    b_real = 3
    c_real = 4
    
    a_est = 2.1
    b_est = 3.2
    c_est = 3.8
    
    # specify the parameters to curvefit():
    paramNames = ['a', 'b', 'c']
    fitflags = [True, True, True]
    paramsEstim = [a_est, b_est, c_est]
    paramsLowBound = [0.1, 0.2, 1]
    paramsUpBound = [50, 10, 30]
    
    # generate test data:
    paramsReal = [a_real, b_real, c_real]
    xdata = np.linspace(0, 3, num=15)
    yError = 2.0
    ydata = func(xdata, *paramsReal)+np.random.normal(loc=0, scale=yError, size=xdata.size)
    sigma = np.zeros(xdata.size)+yError # note: absolute_sigma = True for sigma given, else False.
    
    # perform fit: (optional parameters are tested here, but they are not required for a successful fit)
    fitparams, fiterrs = curvefit(func, xdata, ydata, paramsEstim, fitflags,
                                  sigma=sigma, bounds=(paramsLowBound, paramsUpBound),
                                  )
    
    # plot result:
    fig = plt.figure()
    axes = fig.add_subplot()
    axes.errorbar(xdata, ydata, yerr=sigma,
              linestyle='',
              marker='.',
              label='data',
              )
    xdense = np.linspace(xdata[0], xdata[-1], num=50)
    axes.plot(xdense, func(xdense, *fitparams),
              linestyle='-',
              marker='',
              label=makeFitPlotLabel(
                  paramNames, fitparams, fiterrs, fitflags),
              )
    axes.legend(fontsize='small')
    plt.show()
    
    
#################################
# Test the simultaneouscurvefit #
#################################
    # set up the fit problem:
    def func1(x, a, b):
        return a*x+b
    func1 = np.vectorize(func1)
    def func2(x, a, b, c):
        return a*x+b+c*x**2
    func2 = np.vectorize(func2)
    def func3(x, c, d):
        return c*d*np.sqrt(x)
    func3 = np.vectorize(func3)
    
    a_real = 2
    b_real = 3
    c_real = 4
    d_real = 5
    
    a_est = 2.3
    b_est = 3.9
    c_est = 3.8
    d_est = 10.1
    
    # specify the parameters to simultaneouscurvefit():
    funcs = [func1,
             func2,
             func3]
    paramNames = [['a', 'b'],
                  ['a', 'b', 'c'],
                  ['c', 'd']]
    fitflags = [[True, False],
                [True, True, False],
                [False, True]]
    # fitflags = like2DList(paramNames, value=False) # this simply plots the estimated functions.
    paramsEstim = [[a_est, b_est],
                   [a_est, b_est, c_est],
                   [c_est, d_est]]
    paramsLowBound = [[0.1, 0.2],
                      [0.1, 0.2, 1],
                      [1, 0.1]]
    # paramsLowBound = like2DList(paramNames, value=-np.inf)
    paramsUpBound = [[50, 50],
                     [50, 50, 50],
                     [50, 50]]
    # paramsUpBound = like2DList(paramNames, value=np.inf)
    
    # generate test data:
    paramsReal = [[a_real, b_real],
                  [a_real, b_real, c_real],
                  [c_real, d_real]]
    xdata = [np.linspace(0, 3, num=15) for i in range(len(funcs))]
    yError = 2.0
    ydata = [
        funcs[i](xdata[i], *paramsReal[i])
        +np.random.normal(loc=0, scale=yError, size=xdata[i].size)
        for i in range(len(funcs))]
    sigma = [np.zeros(xdata[i].size)+yError for i in range(len(funcs))]
    
    # perform fit: (many optional parameters are tested here, but they are not required for a successful fit)
    fullParams, fullParams_err = simultaneouscurvefit(
        funcs, xdata, ydata, paramsEstim, fitflags, paramNames,
        sigma=sigma, absolute_sigma=True, bounds=(paramsLowBound, paramsUpBound),
        x_scale=paramsEstim,
        diff_step=like2DList(paramNames, value=1e-5),
        verbose=1,
        method='dogbox',
        jac='3-point',
        )
    
    # plot result:
    fig = plt.figure()
    axes = fig.add_subplot()
    plotidxRange = len(funcs)
    plotincr = 1/plotidxRange
    for i in range(plotidxRange):
        coloridx = i%plotidxRange
        RGBcolor = [1.0 - 4*(plotincr*coloridx - 0.5)**2,
                    (plotincr*coloridx)**3,
                    (1 - plotincr*coloridx)**3]
        axes.errorbar(xdata[i], ydata[i], yerr=sigma[i],
                  color = RGBcolor,    
                  linestyle='',
                  marker='.',
                  label='data {}'.format(i+1),
                  )
        xdense = np.linspace(xdata[i][0], xdata[i][-1], num=50)
        axes.plot(xdense, funcs[i](xdense, *fullParams[i]),
                  color = RGBcolor,
                  linestyle='-',
                  marker='',
                  label='{}. sim. {}'.format(i+1, makeFitPlotLabel(
                      paramNames[i], fullParams[i], fullParams_err[i], fitflags[i])
                      ),
                  )
    axes.legend(fontsize='small')
    plt.show()

