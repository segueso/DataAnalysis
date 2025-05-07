import os
import sys

from datetime import datetime
from matplotlib.widgets import Slider
from scipy.interpolate import interp2d
from skimage.draw import line, polygon

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.append('..') # look for modules in parent directory
from analysis import Analysis

class Rect():
    """
    Rectangle class for drawing rotated rectangles on images to generate linecuts
    """

    def __init__(self, corners=None):
        if corners is None:
            self.center = np.array([50, 50])
            self.width = 30
            self.height = 10
            self.angle = 0
            
            corners = self.get_rotated_corners()
        else:
            self.load(corners)
        self.rect = patches.Polygon(corners, closed=True, fill=False, edgecolor='w', linewidth=2, linestyle='--')

    def draw(self):
        corners = self.get_rotated_corners()
        self.rect.set_xy(corners[[0, 1, 2, 3, 0]])
        return self.rect

    def get_rotated_corners(self):
        """Compute the four corners of the rotated rectangle."""
        theta = np.radians(self.angle)
        dx, dy = self.width / 2, self.height / 2
        corners = np.array([
            [-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]
        ])
        rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        rotated_corners = (rotation_matrix @ corners.T).T + self.center
        return rotated_corners.astype(int)

    def update(self, width, height, angle, x, y):
        """Update the rectangle patch with the current parameters."""
        self.width = width
        self.height = height
        self.angle = angle
        self.center = np.array([x, y])
        corners = self.get_rotated_corners()
        self.rect.set_xy(corners[[0, 1, 2, 3, 0]])

    def load(self, corners):
        self.width = np.linalg.norm(corners[0] - corners[1])
        self.height = np.linalg.norm(corners[1] - corners[2])
        self.angle = np.degrees(np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0]))
        self.center = np.mean(corners, axis=0, dtype=int)
        print('Loaded ROI: w=', self.width, ', h=', self.height, ', phi=', self.angle, ', center=', self.center)


class LinecutTool():
    """
    A tool for visualizing and manipulating linecuts on a given dataset.
    Attributes:
        a (Analysis): An instance of the Analysis class.
        data (ndarray): The dataset to be visualized.
        roi (Rect): A rectangular region of interest within the dataset.
        numcuts (int): The number of linecuts to be displayed.
        fig (Figure): The matplotlib figure object.
        ax (Axes): The matplotlib axes object.
    Methods:
        update_roi(event):
            Updates the region of interest based on slider changes and redraws the figure.
        update_cuts(numcuts):
            Updates the number of linecuts to be displayed.
        extract_linecut():
            Extracts the linecut data from the dataset.
        show():
            Displays the matplotlib figure.
    """
    def __init__(self, data: np.ndarray, roi: Rect, name: str='Exp. Name'):
        plt.close('all')
        self.data = data
        self.roi = roi
        self.numcuts = 1

        self.fig, self.ax = plt.subplots(2, 1)
        self.fig.set_size_inches(10, 8)
        self.fig.suptitle(name)
        self.ax[0].set_position([0.55, 0.55, 0.35, 0.35])
        self.ax[0].imshow(data, cmap='inferno', origin='upper')

        self.__create_sliders()
        self.ax[0].add_patch(roi.draw())

        self.ax[1].set_position([0.13, 0.1, 0.74, 0.35])
        self.ax_profile = self.ax[1]
        self.extract_linecut()
        plt.show()

    def __create_sliders(self):
        slider_params = [
            ('Num Cuts', 1, 30, self.numcuts, 0.85),
            ('Rotation (°)', -90, 90, self.roi.angle, 0.75),
            ('Width', 5, self.data.shape[1], self.roi.width, 0.7),
            ('Height', 5, self.data.shape[0], self.roi.height, 0.65),
            ('X Position', 0, self.data.shape[1], self.roi.center[0], 0.6),
            ('Y Position', 0, self.data.shape[0], self.roi.center[1], 0.55)
        ]

        self.sliders = {}

        for name, min_val, max_val, init_val, pos in slider_params:
            ax_slider = plt.axes([0.15, pos, 0.33, 0.03])
            if name == 'Num Cuts':
                slider = Slider(ax_slider, name, min_val, max_val, valinit=init_val, valstep=1)
                slider.on_changed(self.update_cuts)
            else:
                slider = Slider(ax_slider, name, min_val, max_val, valinit=init_val, valstep=1)
                slider.on_changed(self.update_roi)
            self.sliders[name] = slider
    
    def extract_linecut(self):
        """"
        Extracts the linecut data from the dataset and updates the linecut plot.
        
        Returns:
            ndarray: The linecut data.
            tuple: The left and right edges of the region of interest.
        """
        self.ax_profile.clear()

        corners = self.roi.get_rotated_corners()
        p1, p2, p3, p4 = corners

        left_edge = np.linspace(p1, p4, self.numcuts, dtype=int)
        right_edge = np.linspace(p2, p3, self.numcuts, dtype=int)

        lines = []
        
        for i in range(self.numcuts):
            start, end = left_edge[i], right_edge[i]

            rr, cc = line(start[1], start[0], end[1], end[0])
            valid_mask = (rr >= 0) & (rr < self.data.shape[0]) & (cc >= 0) & (cc < self.data.shape[1])
            rr, cc = rr[valid_mask], cc[valid_mask]

            line_cut = self.data[rr, cc] #.tolist()
            lines.append(line_cut)
            self.ax_profile.plot(line_cut, label=f'Cut {i+1}')

        self.ax_profile.set_title('Linecut Profiles')
        self.ax_profile.set_xlabel('Pixel No.')
        self.ax_profile.set_ylabel('Intensity')
        plt.draw()
        if self.numcuts > 1:
            self.ax_profile.legend()
            return np.array(lines, dtype=object), [left_edge, right_edge]
        else:
            return np.array(lines[0]), [left_edge, right_edge]

    def update_roi(self, event=None):
        """ Update the region of interest based on slider changes and redraw the figure. """
        self.roi.update(
            self.sliders['Width'].val,
            self.sliders['Height'].val,
            self.sliders['Rotation (°)'].val,
            self.sliders['X Position'].val,
            self.sliders['Y Position'].val
        )
        self.extract_linecut()
    
    def update_cuts(self, event=None):
        """ Update the number of linecuts to be displayed. """
        self.numcuts = self.sliders['Num Cuts'].val
        self.extract_linecut()

    def extract_noise(data: np.ndarray, roi: Rect):
        corners = roi.get_rotated_corners()
        p1, p2, p3, p4 = corners
        rr, cc = polygon([p1[0], p2[0], p3[0], p4[0]], [p1[1], p2[1], p3[1], p4[1]])
        valid_mask = (rr >= 0) & (rr < data.shape[0]) & (cc >= 0) & (cc < data.shape[1])
        rr, cc = rr[valid_mask], cc[valid_mask]
        noise = np.mean(data[rr, cc])
        sigma = np.std(data[rr, cc])
        return noise, sigma
    
    def extract_data(self, data: np.ndarray=None, roi: Rect=None):
        if data is None and roi is None:
            corners = self.roi.get_rotated_corners()
            p1, p2, p3, p4 = corners
            rr, cc = polygon([p1[0], p2[0], p3[0], p4[0]], [p1[1], p2[1], p3[1], p4[1]])
            valid_mask = (rr >= 0) & (rr < self.data.shape[0]) & (cc >= 0) & (cc < self.data.shape[1])
            rr, cc = rr[valid_mask], cc[valid_mask]
            return self.data[rr, cc]
        else:
            corners = roi.get_rotated_corners()
            p1, p2, p3, p4 = corners
            rr, cc = polygon([p1[0], p2[0], p3[0], p4[0]], [p1[1], p2[1], p3[1], p4[1]])
            valid_mask = (rr >= 0) & (rr < data.shape[0]) & (cc >= 0) & (cc < data.shape[1])
            rr, cc = rr[valid_mask], cc[valid_mask]
            return data[rr, cc]


### Example Usage ###
if __name__ == '__main__':

    # Load the data
    image = np.zeros((100, 100))

    #some shape with value 1
    image[10:50, 40:50] = 3.3
    image[10:30, 20:60] = 3
    image[50:60, 20:60] = 2
    image[10:60, 60:80] = 4.5
    data = (image + np.random.normal(0, 0.1, image.shape))

    # Create a region of interest
    roi = Rect()

    # Create the linecut tool
    tool = LinecutTool(data, roi, 'test')

    # Extract the linecut data
    tool.numcuts = 15
    lines = tool.extract_linecut()
    print(lines.shape, type(lines))

    # Extract the noise level
    noise, sigma = LinecutTool.extract_noise(data, roi)
    print(f'Noise level: {noise}, Standard deviation: {sigma}')