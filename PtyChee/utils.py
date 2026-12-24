"""
Author: Zeyu Wang
Date: September 2025
Description: "PtyChee utilities"
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from datetime import datetime



_LOG_DIR = None
def log_to_file(message, filename="log.txt"):
    """Append a message to the log file of this run.

    The run directory results/<timestamp> is created at the first call and reused afterwards.
    Returns the run directory.
    """
    global _LOG_DIR
    if _LOG_DIR is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _LOG_DIR = os.path.join("results", timestamp)
        os.makedirs(_LOG_DIR, exist_ok=True)

    filepath = os.path.join(_LOG_DIR, filename)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(str(message) + "\n")
    return _LOG_DIR



def get_log_dir():
    """Run directory results/<timestamp> of this run (created at the first call, as log_to_file does), nothing is written."""
    global _LOG_DIR
    if _LOG_DIR is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _LOG_DIR = os.path.join("results", timestamp)
        os.makedirs(_LOG_DIR, exist_ok=True)
    return _LOG_DIR



def set_log_dir(log_dir):
    """Use an existing directory (or None: a new one at the next message) as run directory. Returns the previous one."""
    global _LOG_DIR
    if log_dir is not None and not os.path.isdir(log_dir):
        raise FileNotFoundError(f'result directory not found: {log_dir}')
    previous = _LOG_DIR
    _LOG_DIR = log_dir
    return previous



def print_and_log(message):
    """Print a message and append it to the log file of this run. Returns the run directory."""
    print(message)
    _LOG_DIR = log_to_file(message)
    return _LOG_DIR



def FFT_Log(objectFunc):
    """Log of the modulus of the centred 2D FFT of an image (for display)."""
    return np.log(np.abs(np.fft.fftshift(np.fft.fft2(objectFunc))+1e-5))



def Power_Spectrum_Log(objectFunc):
    """Log of the power spectrum |FFT|^2 of an image, centred and clipped at 1e-12 (for display).

    A Hann window suppresses the horizontal and vertical streaks caused by the non-periodic image borders. The mean is
    removed before windowing and the zero frequency keeps the value of the unwindowed image; the noise level is unchanged.
    """
    ny, nx = objectFunc.shape
    window = np.outer(np.sin(np.pi*(np.arange(ny)+0.5)/ny)**2, np.sin(np.pi*(np.arange(nx)+0.5)/nx)**2)
    mean = np.sum(objectFunc * window) / np.sum(window)
    obj_fft = np.fft.fftshift(np.fft.fft2((objectFunc - mean) * window))
    power_spectrum = np.abs(obj_fft * np.conj(obj_fft)) / np.mean(window**2)
    power_spectrum[ny//2, nx//2] = np.abs(np.sum(objectFunc, dtype=np.complex128))**2
    safe_ps = np.clip(power_spectrum, a_min=1e-12, a_max=None)
    return np.log(safe_ps)



def get_subplot_grid(n):
    """Number of subplot rows and columns (rows <= columns) of a near-square grid holding n panels."""
    row = int(n**0.5)
    col = (n + row - 1) // row 

    if col < row:
        row, col = col, row
    return row, col



def RGB_Complex_Plot(a):
    """Show a complex array as an HSV image: hue = phase, value = amplitude normalized to its maximum."""
    H = ((np.angle(a)+np.pi) % (2*np.pi)) / (2*np.pi)
    S = np.ones_like(H)
    V = np.abs(a) / np.max(np.abs(a))

    HSV = np.stack((H, S, V), axis=-1)
    RGB = hsv_to_rgb(HSV)

    plt.imshow(RGB)
    plt.xticks([])
    plt.yticks([])



def calculate_wavelength(Voltage):
    """Relativistic electron wavelength in Å for an accelerating voltage in kV."""
    emass = 510.99906
    hc = 12.3984244
    return hc/np.sqrt(Voltage * (2*emass + Voltage))



def r_map(y, x, yc, xc):
    """Distance of every pixel of a (y, x) grid from the point (yc, xc), in pixels."""
    xx, yy = np.meshgrid(np.arange(x)-xc, np.arange(y)-yc)
    return np.sqrt(xx**2+yy**2)



def annular_mask(y, x, inner_r, outer_r, yc=None, xc=None):
    """Binary annular mask on a (y, x) grid: 1 where inner_r <= r < outer_r around (yc, xc), default centre (y/2, x/2)."""
    if yc == None:
        yc = y/2
    if xc == None:
        xc = x/2
    rr = r_map(y, x, yc, xc)
    return  np.ones((y, x)) * (rr >= inner_r) * (rr < outer_r)



def Chi_defocus(dy, dx, reciprocalSpace_pixel_size, Voltage, defocus, yc=None, xc=None, Cs=0):
    """Aberration phase of defocus and spherical aberration on the detector grid.

    chi = 2*pi/lambda * (defocus*theta^2/2 + Cs*theta^4/4), theta = |q|*lambda measured from (yc, xc)
    (default centre (dy/2, dx/2)). defocus and Cs in Å, reciprocalSpace_pixel_size in 1/Å/pixel, Voltage in kV.
    Returns chi (dy, dx) in rad and theta (dy, dx) in rad.
    """
    if yc == None:
        yc = dy/2
    if xc == None:
        xc = dx/2

    wavelength = calculate_wavelength(Voltage)

    rr = r_map(dy, dx, yc, xc)
    k_theta = rr*reciprocalSpace_pixel_size*wavelength
    Chi = 2*np.pi/wavelength*(0.5*defocus*k_theta**2+0.25*Cs*k_theta**4)

    return Chi, k_theta



def PACBED_identify(data_4D, BF_threshold=0.5, forced_aperture_radius = None):
    """Position-averaged CBED and bright-field disk geometry of a 4D-STEM dataset.

    The BF disk is the region of the normalized PACBED above BF_threshold; its centre is the centroid of the disk and
    its radius the mean distance of the disk edge from that centre (or forced_aperture_radius when given).
    Logs basic information about the data.
    Returns paCBED (dy, dx), aperture_radius (pixels), center_x, center_y (pixels, 0-based).
    """
    
    print_and_log('')
    print_and_log(f'#################### Data Information ####################')
    print_and_log(f'data shape: {data_4D.shape}')
    print_and_log(f'data type: {data_4D.dtype}')
    print_and_log(f'CBED intensity range: {np.min(data_4D)} – {np.max(data_4D)}')
    average_intensity = np.mean(np.sum(data_4D, axis=(2,3), dtype=np.float32))
    print_and_log(f'average CBED intensity: {average_intensity}')

    paCBED = np.mean(data_4D,(0,1))
    paCBED[paCBED<0] = 0
    aperture_radius = forced_aperture_radius
    CBED_norm = (paCBED - np.amin(paCBED)) / np.ptp(paCBED)
    BFdisk = np.ones(CBED_norm.shape) * (CBED_norm > BF_threshold)
    BFedge = (np.sum(np.abs(np.gradient(BFdisk)), axis=0)) > BF_threshold
    xx,yy = np.meshgrid(np.arange(0,paCBED.shape[1]),np.arange(0,paCBED.shape[0]))
    center_x = np.sum(BFdisk*xx/np.sum(BFdisk))
    center_y = np.sum(BFdisk*yy/np.sum(BFdisk))
    
    if forced_aperture_radius is None:
        aperture_radius = np.average(np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)[BFedge])
    else:
        aperture_radius = forced_aperture_radius

    print_and_log(f'BF center_Y: {center_y}')
    print_and_log(f'BF center_X: {center_x}')
    print_and_log(f'BF threshold: {BF_threshold}')
    print_and_log(f'Aperture Radius: {aperture_radius} pixels')

    return paCBED, aperture_radius, center_x, center_y



def calculate_recipro_pixeSize(Voltage, alpha, aperture_radius):
    """Reciprocal-space pixel size in 1/Å/pixel from the convergence semi-angle alpha (rad) and the BF disk radius (pixels)."""

    wavelength = calculate_wavelength(Voltage)

    reciprocalSpace_pixel_size = alpha/wavelength/aperture_radius

    print_and_log('')
    print_and_log(f'################ Calculatied Calibration #################')
    print_and_log(f'reciprocal space pixel size: {reciprocalSpace_pixel_size} 1/Å/pixel')

    return reciprocalSpace_pixel_size

def _spline3_prefilter_1d(c, axis):
    """Cubic B-spline coefficients along one axis (Unser recursive filter, mirror boundary), in place, float64/complex128."""
    z = np.sqrt(3.0) - 2.0
    c = np.moveaxis(c, axis, 0)
    n = c.shape[0]
    if n == 1:
        return
    c *= (1 - z) * (1 - 1 / z)
    # causal initialization, mirror-symmetric extension (period 2n-2): exact geometric sum
    k = np.arange(2 * n - 2)
    idx = np.where(k < n, k, 2 * n - 2 - k)
    zk = z ** k
    c0 = np.tensordot(zk, c[idx], axes=(0, 0)) / (1 - z ** (2 * n - 2))
    c[0] = c0
    for i in range(1, n):
        c[i] += z * c[i - 1]
    # anti-causal initialization for the mirror boundary
    c[n - 1] = (z / (z * z - 1)) * (c[n - 1] + z * c[n - 2])
    for i in range(n - 2, -1, -1):
        c[i] = z * (c[i + 1] - c[i])


def _bspline3(t):
    """Cubic B-spline kernel."""
    t = np.abs(t)
    return np.where(t < 1, 2 / 3 - t**2 + t**3 / 2, np.where(t < 2, (2 - t)**3 / 6, 0.0))


def rotate(input, angle, axes=(1, 0), reshape=True):
    """Rotate an array in the plane of two axes by angle (degrees), cubic B-spline interpolation.

    Drop-in replacement of scipy.ndimage.rotate(input, angle, axes, reshape) with its defaults (order=3, mode='constant',
    cval=0, prefilter=True): same output shape and centring, same rotation sense, values outside the input are 0.
    Real and complex arrays, the output has the dtype of the input. Uses numpy only.
    """
    a = np.asarray(input)
    axes = sorted([ax % a.ndim for ax in axes])
    a_plane = np.moveaxis(a, axes, (-2, -1))
    lead = a_plane.shape[:-2]
    ny, nx = a_plane.shape[-2:]
    planes = a_plane.reshape(-1, ny, nx).astype(np.complex128 if np.iscomplexobj(a) else np.float64)

    if angle % 90 == 0:                                 # exact cos/sin for multiples of 90 degrees
        q = int(angle // 90) % 4
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][q]
    else:
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    in_shape = np.array([ny, nx])
    if reshape:
        bounds = rot @ np.array([[0, 0, ny, ny], [0, nx, 0, nx]])
        out_shape = (np.ptp(bounds, axis=1) + 0.5).astype(int)
    else:
        out_shape = in_shape.copy()
    offset = (in_shape - 1) / 2 - rot @ ((out_shape - 1) / 2)

    # input coordinates of every output pixel
    oy, ox = np.meshgrid(np.arange(out_shape[0]), np.arange(out_shape[1]), indexing='ij')
    yi = rot[0, 0] * oy + rot[0, 1] * ox + offset[0]
    xi = rot[1, 0] * oy + rot[1, 1] * ox + offset[1]
    eps = 1e-9
    inside = (yi >= -eps) & (yi <= ny - 1 + eps) & (xi >= -eps) & (xi <= nx - 1 + eps)
    yi, xi = yi[inside], xi[inside]

    _spline3_prefilter_1d(planes, 1)
    _spline3_prefilter_1d(planes, 2)

    def mirror(i, n):                                   # mirror boundary index (d c b | a b c d | c b a)
        """Index of a mirror-symmetric boundary extension (d c b | a b c d | c b a) for an axis of length n."""
        if n == 1:
            return np.zeros_like(i)
        p = 2 * n - 2
        i = np.mod(i, p)
        return np.where(i < n, i, p - i)

    y0 = np.floor(yi).astype(int) - 1
    x0 = np.floor(xi).astype(int) - 1
    vals = np.zeros((planes.shape[0], yi.size), dtype=planes.dtype)
    for dyk in range(4):
        iy = y0 + dyk
        wy = _bspline3(yi - iy)
        iy = mirror(iy, ny)
        for dxk in range(4):
            ix = x0 + dxk
            w = wy * _bspline3(xi - ix)
            vals += w * planes[:, iy, mirror(ix, nx)]

    out = np.zeros((planes.shape[0], out_shape[0] * out_shape[1]), dtype=planes.dtype)
    out[:, inside.ravel()] = vals
    out = out.reshape(*lead, out_shape[0], out_shape[1])
    return np.moveaxis(out, (-2, -1), axes).astype(a.dtype, copy=False)
