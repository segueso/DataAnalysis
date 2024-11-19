import numpy as np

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
