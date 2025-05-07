import numpy as np
import matplotlib.pyplot as plt
import sys

sys.path.append('..') # look for modules in parent directory
from linecuts import Rect

class Image:
    # some basic image modifications used for prepping data for FTs in the B <-> J conversions
    def __init__(self, img):
        self.img = np.array(img)  # a 2d array
        self.img_backup = np.copy(self.img)  # for when self.img gets manipulated
        self.x, self.y = np.shape(self.img)
        self.x_backup, self.y_backup = np.shape(self.img)

    def reset(self):
        """ Resets the image to its original state """
        self.img = np.copy(self.img_backup)
        self.x, self.y = self.x_backup, self.y_backup

    def periodic(self, n: int=3):
        """ Periodically repeats the image in both x and y directions """
        # n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        new_img = np.empty((n*self.x, n*self.y))
        for i in range(n):
            for j in range(n):
                new_img[i*self.x:(i+1)*self.x, j*self.y:(j+1)*self.y] = np.copy(self.img)
        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def reflect(self):
        """ Reflects the image about its edges """
        new_img = np.empty((3*self.x, 3*self.y))
        new_img[1*self.x:2*self.x, 1*self.y:2*self.y] = np.copy(self.img)
        new_img[0*self.x:1*self.x, 1*self.y:2*self.y] = np.copy(np.flipud(self.img))  # left side middle
        new_img[2*self.x:3*self.x, 1*self.y:2*self.y] = np.copy(np.flipud(self.img))  # right side middle
        new_img[1*self.x:2*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(self.img))  # bottom middle
        new_img[1*self.x:2*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(self.img))  # top middle
        new_img[0*self.x:1*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # bottom left
        new_img[2*self.x:3*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # top right
        new_img[2*self.x:3*self.x, 0*self.y:1*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # bottom right
        new_img[0*self.x:1*self.x, 2*self.y:3*self.y] = np.copy(np.fliplr(np.flipud(self.img)))  # top left
        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def expand(self):
        """ Expands the image by one pixel in all directions """
        # takes the edge point and extends it in all directions
        new_img = np.zeros((3*self.x, 3*self.y))
        new_img[1*self.x:2*self.x, 1*self.y:2*self.y] = np.copy(self.img)

        tempImg = np.copy(self.img)

        new_img[1*self.x:2*self.x, 0*self.y:1*self.y] = np.tile(tempImg[:, 0], (self.y, 1)).transpose()     # top
        new_img[1*self.x:2*self.x, 2*self.y:3*self.y] = np.tile(tempImg[:, -1], (self.y, 1)).transpose()    # bottom
        new_img[0*self.x:1*self.x, 1*self.y:2*self.y] = np.tile(tempImg[0, :], (self.x, 1))                 # left
        new_img[2*self.x:3*self.x, 1*self.y:2*self.y] = np.tile(tempImg[-1, :], (self.x, 1))                # right

        new_img[0*self.x:1*self.x, 0*self.y:1*self.y] = np.full((self.x, self.y), tempImg[0][0])            # bottom left
        new_img[2*self.x:3*self.x, 2*self.y:3*self.y] = np.full((self.x, self.y), tempImg[-1][-1])          # top right
        new_img[2*self.x:3*self.x, 0*self.y:1*self.y] = np.full((self.x, self.y), tempImg[-1][0])           # bottom right
        new_img[0*self.x:1*self.x, 2*self.y:3*self.y] = np.full((self.x, self.y), tempImg[0][-1])           # top left

        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def crop_back(self, n: int=3):
        # assumes a nxn version as the img, and you want the 1x1 version from the middle back
        # n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        if self.x % n != 0 or self.y % n != 0:
            print('WARNING: Data might be lost during crop.')
        self.x = int(self.x/n)
        self.y = int(self.y/n)
        lower = int((n-1)/2)
        higher = int((n+1)/2)
        self.img = self.img[lower*self.x:higher*self.x, lower*self.y:higher*self.y]
    
    def pad_image(self, pad_width: int=1):
        """
        Pads a 2D data set (image object) with its border values.
        
        Parameters:
        pad_width (int): The number of pixels to pad around the edges of the image.
        
        Returns:
        2D numpy array: The padded image.
        """
        
        # Create a new image with zeros and the desired padding
        padded_image = np.zeros((self.x + 2*pad_width, self.y + 2*pad_width))
        
        # Copy the original image into the center of the new image
        padded_image[pad_width:-pad_width, pad_width:-pad_width] = self.img

        # padded_image[0, padded_image:-1]
        for i in range(pad_width):
            # Copy the top and bottom rows of the original image to the top and bottom padding
            padded_image[i, pad_width:-pad_width] = self.img[1, :]
            padded_image[-i-1, pad_width:-pad_width] = self.img[-2, :]
            # Copy the left and right columns of the original image to the left and right padding
            padded_image[pad_width:-pad_width, i] = self.img[:, 1]
            padded_image[pad_width:-pad_width, -i-1] = self.img[:, -2]
            # use the average of the corner values to fill in the corners
            padded_image[i, i] = (padded_image[i, i+1] + padded_image[i+1, i+1] + padded_image[i+1, i]) / 3 # bottom left
            padded_image[i, -i-1] = (padded_image[i, -i-2] + padded_image[i+1, -i-2] + padded_image[i+1, -i-1]) / 3 # bottom right
            padded_image[-i-1, i] = (padded_image[-i-2, i] + padded_image[-i-2, i+1] + padded_image[-i, i+1]) / 3 # top left
            padded_image[-i-1, -i-1] = (padded_image[-i-2, -i] + padded_image[-i, -i-2] + padded_image[-i-2, -i-2]) / 3 # top right
        
        return padded_image
    
    def mask_image(self, rect: Rect):
        """ Masks the image with a rectangle """
        from skimage.draw import polygon

        vertices = rect.get_rotated_corners()
        rr, cc = polygon(vertices[:, 0], vertices[:, 1])
        mask = np.zeros((self.x, self.y), dtype=bool)
        mask[rr, cc] = True
        masked_image = np.full((self.x, self.y), np.nan)
        masked_image[mask] = self.img[mask]
        return masked_image
    

def pad_image(image, pad_width: int=1):
    """
    Pads a 2D data set (image) with its border values.
    
    Parameters:
    image (2D numpy array): The input image to be padded.
    pad_width (int): The number of pixels to pad around the edges of the image.
    
    Returns:
    2D numpy array: The padded image.
    """
    
    rows, cols = image.shape
    
    # Create a new image with zeros and the desired padding
    padded_image = np.zeros((rows + 2*pad_width, cols + 2*pad_width))
    
    # Copy the original image into the center of the new image
    padded_image[pad_width:-pad_width, pad_width:-pad_width] = image

    # padded_image[0, padded_image:-1]
    for i in range(pad_width):
        # Copy the top and bottom rows of the original image to the top and bottom padding
        padded_image[i, pad_width:-pad_width] = image[1, :]
        padded_image[-i-1, pad_width:-pad_width] = image[-2, :]
        # Copy the left and right columns of the original image to the left and right padding
        padded_image[pad_width:-pad_width, i] = image[:, 1]
        padded_image[pad_width:-pad_width, -i-1] = image[:, -2]
        # use the average of the corner values to fill in the corners
        padded_image[i, i] = (padded_image[i, i+1] + padded_image[i+1, i+1] + padded_image[i+1, i]) / 3 # bottom left
        padded_image[i, -i-1] = (padded_image[i, -i-2] + padded_image[i+1, -i-2] + padded_image[i+1, -i-1]) / 3 # bottom right
        padded_image[-i-1, i] = (padded_image[-i-2, i] + padded_image[-i-2, i+1] + padded_image[-i, i+1]) / 3 # top left
        padded_image[-i-1, -i-1] = (padded_image[-i-2, -i] + padded_image[-i, -i-2] + padded_image[-i-2, -i-2]) / 3 # top right
    
    return padded_image

def smooth_image(image, kernel=None):
    """
    Smooths a 2D data set (image) by averaging/filtering using a 3x3 kernel.
    
    Parameters:
    image (2D numpy array): The input image to be smoothed.
    
    Returns:
    2D numpy array: The smoothed image.
    """

    rows, cols = image.shape
    
    padded_image = pad_image(image, pad_width=1)
    smoothed_image = np.copy(padded_image)
    
    if kernel is None:
        kernel = np.array([[1, 1, 1],
                           [1, 1, 1],
                           [1, 1, 1]]) / 9.0
        for i in range(1, rows+1):
            for j in range(1, cols+1):
                region = padded_image[i-1:i+2, j-1:j+2]
                smoothed_value = np.sum(region * kernel)
                smoothed_image[i, j] = smoothed_value
    else:
        for i in range(1, rows+1):
            for j in range(1, cols+1):
                region = padded_image[i-1:i+2, j-1:j+2]
                smoothed_value = np.sum(region * kernel)
                smoothed_image[i, j] = smoothed_value
 
    return smoothed_image[1:-1, 1:-1]

def mean_plane(image):
    """
    Fits a plane to the 2D data set (image) and subtracts it from the image.
    
    Args:
        image (2D numpy array): The input image to be flattened.
    
    Returns:
        2D numpy array: The flattened image.
    """
    
    rows, cols = image.shape
    x = np.arange(cols)
    y = np.arange(rows)
    X, Y = np.meshgrid(x, y)
    
    A = np.vstack([X.ravel(), Y.ravel(), np.ones(cols*rows)]).T
    B = image.ravel()
    
    m, n, c = np.linalg.lstsq(A, B, rcond=None)[0]
    plane = m*X + n*Y + c
    
    return image - plane
