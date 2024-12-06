import numpy as np


def Mxyz2Bxyz(Mx,My,Mz,t,z,steps,theta,phi):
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

    imgMx = img_mod.Image(Mx)
    imgMx.reflect()
    imgMx = imgMx.img

    imgMy = img_mod.Image(My)
    imgMy.reflect()
    imgMy = imgMy.img

    imgMz = img_mod.Image(Mz)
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

    Bx = img_mod.Image(np.fft.ifft2(np.fft.ifftshift(Bxft)))
    Bx.crop_back()
    Bx = Bx.img
    Bx = np.real(Bx)

    By = img_mod.Image(np.fft.ifft2(np.fft.ifftshift(Byft)))
    By.crop_back()
    By = By.img
    By = np.real(By)

    Bz = img_mod.Image(np.fft.ifft2(np.fft.ifftshift(Bzft)))
    Bz.crop_back()
    Bz = Bz.img
    Bz = np.real(Bz)

    Bnv = img_mod.Image(np.fft.ifft2(np.fft.ifftshift(Bnvft)))
    Bnv.crop_back()
    Bnv = Bnv.img
    Bnv = np.real(Bnv)

    return Bx,By,Bz,Bnv