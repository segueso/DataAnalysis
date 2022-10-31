# -*- coding: utf-8 -*-
"""
Created on Wed Aug  4 11:49:21 2021

@author: sternst
"""

import os
import numpy as np

###################
## Aux Functions ##
###################

def ensure_dir(file_path):
    """If a file is to be saved to file_path, this function
    ensures that the folder specified in this path exists or
    is created if it does not. The valide file_path is returned.
    """
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    return file_path

def weighted_avg_and_std(values, errors):
    """
    Return the weighted average and standard error of the
    weighted mean (with variance weights) based on errors
    of the values. Assuming Gaussian distributions.
    values, errors -- Numpy ndarrays with the same shape.
    NaN values are ignored.
    See https://en.wikipedia.org/wiki/Weighted_arithmetic_mean
    """
    valid = np.logical_not(np.isnan(values) | np.isnan(errors))
    average = np.average(values[valid], weights=1/errors[valid]**2)
    stderr = np.sqrt(1/np.sum(1/errors[valid]**2))
    return (average, stderr)

def getIndx(value, array):
    """return index in array which is closest to the given value"""
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def sortarrays(sortarray, *sortaccordingly, order='decr'):
    """
    input: any number of np.arrays or lists
    output: all arrays are sorted in the same manner and according to values in first array.
    return tuple of np.arrays, first element is the sorted sortarray.

    order: 'incr' or 'decr'
    """
    sortarray = np.array(sortarray)
    sortaccordinglyList = (np.array(arr) for arr in sortaccordingly)
    inds = sortarray.argsort()
    if order == 'decr':
        inds = inds[::-1]
    return (sortarray[inds], *(arr[inds] for arr in sortaccordinglyList))
