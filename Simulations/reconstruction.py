import numpy as np

class Image:
    # some basic image modifications used for prepping data for FTs in the B <-> J conversions
    def __init__(self, img):
        self.img = np.array(img)  # a 2d array
        self.img_backup = np.copy(self.img)  # for when self.img gets manipulated
        self.x, self.y = np.shape(self.img)
        self.x_backup, self.y_backup = np.shape(self.img)

    def reset(self):
        self.img = np.copy(self.img_backup)
        self.x, self.y = self.x_backup, self.y_backup

    def periodic(self, n=3):
        n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        new_img = np.empty((n*self.x, n*self.y))
        for i in range(n):
            for j in range(n):
                new_img[i*self.x:(i+1)*self.x, j*self.y:(j+1)*self.y] = np.copy(self.img)
        self.img = new_img
        self.x, self.y = np.shape(self.img)

    def reflect(self):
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

    def crop_back(self, n=3):
        # assumes a nxn version as the img, and you want the 1x1 version from the middle back
        n = int(n)
        if n % 2 == 0:
            n = min(0, n-1)  # should be odd
        if self.x % n != 0 or self.y % n != 0:
            print('WARNING: Data might be lost during crop.')
        self.x = int(self.x/n)
        self.y = int(self.y/n)
        lower = int((n-1)/2)
        higher = int((n+1)/2)
        self.img = self.img[lower*self.x:higher*self.x, lower*self.y:higher*self.y]

def Mxyz(Mx,My,Mz,t,z,steps,theta,phi):
    # constant
    mu0 = 4*np.pi*1e-7 #V·s/(A·m)
    muB = 9.274009994*1e-24 #[J/T]
    machine_eps = 0.00001   

    if t == 0:
        Mx = Mx * muB * 1e18
        My = My * muB * 1e18
        Mz = Mz * muB * 1e18
    else:
        Mx = Mx * muB * 1e27
        My = My * muB * 1e27
        Mz = Mz * muB * 1e27

    imgMx = Image(Mx)
    imgMx.reflect()
    imgMx = imgMx.img

    imgMy = Image(My)
    imgMy.reflect()
    imgMy = imgMy.img

    imgMz = Image(Mz)
    imgMz.reflect()
    imgMz = imgMz.img

    xsteps, ysteps = np.shape(imgMx)

    # compute FT Mxft Myft Mzft
    Mxft = np.fft.fftshift(np.fft.fft2(imgMx))
    Myft = np.fft.fftshift(np.fft.fft2(imgMy))
    Mzft = np.fft.fftshift(np.fft.fft2(imgMz))

    # compute FT grids
    KX = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(xsteps, d=steps)) + machine_eps  
    KY = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(ysteps, d=steps)) + machine_eps
    kx, ky = np.meshgrid(KX, KY) 
    k = np.sqrt(kx**2 + ky**2)
    ke = np.sqrt(kx**2 + ky**2 + machine_eps**2)

    #g function
    if t == 0:
        g = mu0 / 2 * np.exp(-ke * z)
    else:
        g = mu0 * t/2 * ((1-np.exp(-ke*t))/(ke*t)) * np.exp(-ke * z) # High-speed domain wall racetracks in a magnetic insulator
    
    Mkft = kx * Mxft + ky * Myft
    Bxft = g * (-kx * Mkft / ke - 1j * kx * Mzft)
    Byft = g * (-ky * Mkft / ke - 1j * ky * Mzft)
    Bzft = g * (-1j * Mkft + ke * Mzft)


    Bnvft = np.sin(theta)*np.cos(phi)*Bxft + np.sin(theta)*np.sin(phi)*Byft + np.cos(theta)*Bzft

    Bx = Image(np.fft.ifft2(np.fft.ifftshift(Bxft)))
    Bx.crop_back()
    Bx = Bx.img
    Bx = np.real(Bx)

    By = Image(np.fft.ifft2(np.fft.ifftshift(Byft)))
    By.crop_back()
    By = By.img
    By = np.real(By)

    Bz = Image(np.fft.ifft2(np.fft.ifftshift(Bzft)))
    Bz.crop_back()
    Bz = Bz.img
    Bz = np.real(Bz)

    Bnv = Image(np.fft.ifft2(np.fft.ifftshift(Bnvft)))
    Bnv.crop_back()
    Bnv = Bnv.img
    Bnv = np.real(Bnv)

    return Bx,By,Bz,Bnv