# -*- coding: utf-8 -*-
"""
author: Sebastián Guerrero (guerrers@phys.ethz.ch)
ETH Zürich
Spin Physics Group - Diamond Lab
vartma
"""

from msilib.schema import Error
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

from datetime import datetime


def load_data(date: str, path=r"C:\Cryostation\Temperature Data"):
    """
    Imports temperature data intofor a given date for plotting or more detailed evaluation.

    Parameters
    ----------
    date    string
            required format YYYY.MM.DD
    path    string
            directory where the file is located. Default is in lab computer

    Return
    ------
    data    ndarray
            contains timestamps and measured variables as columns
    """

    dt = datetime.strptime(date, "%Y.%m.%d")
    dt_str = datetime.strftime(dt, "%m_%d_%Y")

    docs = os.scandir(path)
    prefix_d = "MI_DiagnosticsDataLog"
    prefix_t = "MI_TempDataLog"
    
    try:
        file = os.path.join(path, prefix_t + " " + dt_str + ".csv")
        data = pd.read_csv(file)
        print("Succesfully loaded the file: ", file)
        return data
        
    except FileNotFoundError:
        try:
            file = os.path.join(path, prefix_d + " " + dt_str + ".csv")
            data = pd.read_csv(file)
            print("Succesfully loaded the file: ", file)
            return data
        except FileNotFoundError:
            raise OSError(f"No Temperature data for the entry date: {date}") from None


def quick_plot(data, tuser=1, save=False, direc=r"C:\Users\SPINvarTNV\Documents\Python Scripts\Temperature_Plots"):
    """
    Creates a quick plot with standardize settings for fast visualization

    Parameters
    ----------
    data    ndarray
            data frame containing temperature, imported using the method load_data()
    tuser   int
            1: sample temperature from T_u (default)
            4: sample temperature from T_s
    save    bool
            saves the outputted plot if set to True. Default: False
    dir     string
            path to directory to save the plot. Only relevant if save=True
    """

    labels = data.axes[1][3:]
    n = data.shape[0]

    # divide data array in timestamps (tmstp) and temperature (temps) information
    temps = data.iloc[:, 3:]
    tmstp = data.iloc[:, :3]

    # definition of temporal axis
    start = datetime.strptime(tmstp.iloc[0, 2], ' %H:%M:%S')
    end = datetime.strptime(tmstp.iloc[-1, 2], ' %H:%M:%S')
    elapsed = end-start

    tmstp.insert(3, "axis", np.linspace(1, elapsed.seconds, num=n))

    # obtain date from timestamp for data management
    date_obj = datetime.strptime(tmstp.iloc[0, 0], '%m/%d/%Y')
    date = date_obj.strftime('%Y.%m.%d')

    # metadata: plotting parameters
    labels = data.axes[1][3:]
    colors = ['royalblue', 'forestgreen', 'olivedrab', 'slategrey', 'forestgreen']
    layer = [3, 5, 1, 2, 4]
    line = ['solid', 'solid', 'dashed', 'dashed', 'solid']
    fmt = ['png', 'pdf', 'svg']

    # plotting
    plt.figure(figsize=(9,5))
    plt.title(f'Cool Down - {date}, {tmstp.iloc[0, 1]}')
    for i, col in enumerate(temps):
        #exclude empty array
        if (i!=tuser):
            plt.plot(tmstp.iloc[:, 3]/3600, temps[col], label=labels[i], color=colors[i], zorder=layer[i], linestyle=line[i], linewidth=2, alpha=0.7)
    plt.xlabel('t [h]')
    plt.ylabel('T [K]')
    plt.legend()

    # saving
    if not os.path.exists(direc):
        os.mkdir(direc)

    if save:
        for i in range(len(fmt)):
            plt.savefig(os.path.join(direc, f'CoolDown-{date}-{tmstp.iloc[1, 0]}_quickplot.{fmt[i]}'))
    
    plt.show()
    return