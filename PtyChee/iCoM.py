"""
Author: Zeyu Wang
Date: September 2025
Description: "CoM and iCoM"
"""

import numpy as np

from .utils import print_and_log



def calculate_CoM(COM, scan_rotation_angle, scan_flip):
    """Rotate (and optionally flip) the CoM vector field from the detector frame into the scan frame.

    COM: complex CoM gx + 1j*gy (sy, sx) from calcualte_CoM_origin.
    scan_rotation_angle: degrees, scan_flip: flip the x component.
    Returns the rotated complex CoM field (sy, sx).
    """

    print_and_log('')
    print_and_log(f'##################### CoM Parameters #####################')

    scan_rotation_angle *= -1
    theta_r = np.pi*scan_rotation_angle/180

    print_and_log(f'CoM rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'CoM flip x: {scan_flip}')

    amp_COM = np.abs(COM)
    phs_COM = np.angle(COM)
    phs_COM_rotate = phs_COM + theta_r

    COM_rotate = amp_COM*np.exp(1j*phs_COM_rotate)

    if scan_flip:
        COM_rotate = - np.real(COM_rotate) + 1j*np.imag(COM_rotate)

    return COM_rotate




def _grad_fd(u):
    """Forward differences of u along x and y (the operator D of the least-squares iCoM)."""
    # forward differences (D u): x pairs (sy, sx-1), y pairs (sy-1, sx)
    return u[:, 1:] - u[:, :-1], u[1:, :] - u[:-1, :]



def _div_fd(px, py):
    """Transpose D^T of the forward-difference operator applied to x and y pair values, returns (sy, sx)."""
    # D^T applied to pair values, (sy, sx)
    out = np.zeros((py.shape[0] + 1, px.shape[1] + 1))
    out[:, :-1] -= px
    out[:, 1:] += px
    out[:-1, :] -= py
    out[1:, :] += py
    return out



def _iCoM_loss(u, gx, gy):
    """Least-squares misfit sum (D u - g)^2 of a potential u to the CoM field (gx, gy) over the pixel pairs inside the scan."""
    # least-squares misfit sum (D u - g)^2 over the pixel pairs inside the scan
    ux, uy = _grad_fd(u)
    return np.sum((ux - gx[:, :-1])**2) + np.sum((uy - gy[:-1, :])**2)



def iter_iCoM(g, lr=0.1, n_iter=50, tol=1e-12):
    """iCoM by least squares, solved by conjugate gradients.

    The potential u minimizes sum (u_{j+1} - u_j - g_j)^2 over neighbouring scan pixels (forward differences,
    g = gx + i*gy). The normal equations D^T D u = D^T g are a Poisson equation with Neumann boundaries at the scan
    edge; conjugate gradients converge to its exact solution at all spatial frequencies (gradient descent converges
    extremely slowly at low frequencies and acts as a high-pass filter). The free constant is fixed by a zero mean.
    lr: not used, kept for compatibility (conjugate gradients choose their own step).
    n_iter: maximum number of iterations, stops earlier when the residual of the normal equations is below tol.
    Returns iCoM (sy, sx) and the misfit of every iteration.
    """
    print_and_log('')
    print_and_log(f'############### Iterative iCoM Parameters ################')
    print_and_log(f'solver: conjugate gradients (least squares, Neumann boundary)')
    print_and_log(f'Maximum Number of Iterations: {n_iter}')

    gx = np.real(g).astype(np.float64)
    gy = np.imag(g).astype(np.float64)

    sy, sx = g.shape
    iCoM = np.zeros((sy, sx))

    b = _div_fd(gx[:, :-1], gy[:-1, :])
    r = b.copy()
    p = r.copy()
    rr = np.sum(r * r)
    rr0 = max(rr, 1e-300)

    loss = []
    for it in range(n_iter):
        if rr <= tol * rr0:
            break
        Ap = _div_fd(*_grad_fd(p))
        alpha = rr / max(np.sum(p * Ap), 1e-300)
        iCoM += alpha * p
        r -= alpha * Ap
        rr_new = np.sum(r * r)
        p = r + (rr_new / rr) * p
        rr = rr_new
        loss.append(_iCoM_loss(iCoM, gx, gy))

    print_and_log(f'Iterations Done: {len(loss)}')
    iCoM -= iCoM.mean()

    return iCoM, np.asarray(loss)



def jacobi_iCoM(g, n_iter=50):
    """iCoM by Jacobi iterations of the same least-squares problem as iter_iCoM (Neumann boundary at the scan edge).

    Every pixel becomes (sum of its neighbours inside the scan + (D^T g) at the pixel) / (number of those neighbours).
    Jacobi converges slowly at low spatial frequencies (many iterations are needed for large scans);
    iter_iCoM (conjugate gradients) solves the same equations much faster.
    Returns iCoM (sy, sx, zero mean) and the misfit of every iteration.
    """
    print_and_log('')
    print_and_log(f'################# Jacobi iCoM Parameters #################')
    print_and_log(f'Number of Iterations: {n_iter}')

    gx = np.real(g).astype(np.float64)
    gy = np.imag(g).astype(np.float64)

    sy, sx = g.shape
    iCoM = np.zeros((sy, sx))

    b = _div_fd(gx[:, :-1], gy[:-1, :])
    n_nb = np.zeros((sy, sx))                   # number of neighbours inside the scan
    n_nb[:, :-1] += 1
    n_nb[:, 1:] += 1
    n_nb[:-1, :] += 1
    n_nb[1:, :] += 1
    n_nb = np.maximum(n_nb, 1)

    loss = np.zeros(n_iter)

    for it in range(n_iter):
        nb = np.zeros((sy, sx))
        nb[:, :-1] += iCoM[:, 1:]
        nb[:, 1:] += iCoM[:, :-1]
        nb[:-1, :] += iCoM[1:, :]
        nb[1:, :] += iCoM[:-1, :]
        iCoM = (nb + b) / n_nb
        loss[it] = _iCoM_loss(iCoM, gx, gy)

    iCoM -= iCoM.mean()

    return iCoM, loss




def anal_iCOM(g, epsilon_iCoM = 1e-6, HPF_pixel = 0):
    """iCoM by Fourier integration of the CoM field (periodic boundary).

    The potential is FFT^-1[(kx*Gx + ky*Gy) / (2*pi*i*|k|^2)], with |k|^2 clipped at epsilon_iCoM to avoid the
    division by zero at k = 0. Frequencies within HPF_pixel of the centre are then removed (high-pass filter, 0 = off).
    Returns iCoM (sy, sx).
    """

    print_and_log('')
    print_and_log(f'############### Analytical iCoM Parameters ###############')
    print_and_log(f'iCoM epsilon: {epsilon_iCoM}')
    print_and_log(f'High Pass Filter radius: {HPF_pixel} pixels')

    sy, sx = g.shape

    gx_rotate_flip = np.real(g)
    gy_rotate_flip = np.imag(g)

    (ny, nx) = gx_rotate_flip.shape
    iky = np.fft.fftfreq(ny)
    ikx = np.fft.fftfreq(nx)
    grid_iky, grid_ikx = np.meshgrid(iky, ikx, indexing='ij')
    k = grid_ikx ** 2 + grid_iky ** 2
    k[k < epsilon_iCoM] = epsilon_iCoM
    That = (np.fft.fft2(gx_rotate_flip) * grid_ikx + np.fft.fft2(gy_rotate_flip) * grid_iky) / (2j * np.pi * k)
    iCOM = np.real(np.fft.ifft2(That))
    #iCOM = np.abs(np.fft.ifft2(That))
    #iCOM -= iCOM.min()

    xx,yy = np.meshgrid(np.arange(sx),np.arange(sy))
    XX = xx - int(sx/2)
    YY = yy - int(sy/2)
    rr = np.sqrt(XX**2+YY**2)
    fft_mask  = 1 - np.ones((sy, sx)) * (rr < HPF_pixel)

    iCoM_fft = np.fft.fftshift(np.fft.fft2(iCOM))
    iCoM_fft *= fft_mask
    iCOM_HPF = np.real(np.fft.ifft2(np.fft.ifftshift(iCoM_fft)))

    return iCOM_HPF



def calculate_dCoM_from_CoM(CoM, dx=1.0, dy=1.0):
    """Differential CoM (dCoM) image: minus the divergence of the CoM field, by forward differences.

    dx, dy: scan pixel sizes. Returns dCoM (sy, sx) (the last row/column only has one of the two terms).
    """

    print_and_log('')
    print_and_log(f'#################### dCoM Parameters #####################')
    print_and_log(f'calculating dCoM from: CoM')

    dcom = np.zeros(CoM.shape)

    dcom[:, :-1] += np.real(CoM[:, 1:] - CoM[:, :-1]) * -1 / dx
    dcom[:-1, :] += np.imag(CoM[1:, :] - CoM[:-1, :]) * -1 / dy

    return dcom



def calculate_dCoM_from_iCoM(iCoM, dx=1.0, dy=1.0):
    """Differential CoM (dCoM) image: minus the Laplacian of the iCoM potential (central differences).

    dx, dy: scan pixel sizes. Returns dCoM (sy-2, sx-2) (the border pixels are dropped).
    """

    print_and_log('')
    print_and_log(f'#################### dCoM Parameters #####################')
    print_and_log(f'calculating dCoM from: iCoM')

    dCoM = (
        (iCoM[1:-1, 2:] - 2*iCoM[1:-1, 1:-1] + iCoM[1:-1, :-2]) / dx**2
      + (iCoM[2:, 1:-1] - 2*iCoM[1:-1, 1:-1] + iCoM[:-2, 1:-1]) / dy**2
    ) * -1
    return dCoM
