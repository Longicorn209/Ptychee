"""
Author: Zeyu Wang
Date: September 2025
Description: "find best rotate angle and flip"
"""

import numpy as np
#import matplotlib.pyplot as plt

from .utils import print_and_log, annular_mask






def calcualte_CoM_origin(data_4D, aperture_radius, center_dx, center_dy,
                  inner_radius,
                  outer_radius,
                  chunk_bytes = 2**28,
                  ):
    """Centre of mass of every CBED inside the annular ROI, in detector pixels relative to the BF centre.

    CoM = sum(I * r) / sum(I) over the ROI (normalized by the intensity in the ROI, so variations of the dose or of
    the total scattered intensity do not appear as CoM contrast). The scan rows are processed in chunks, so no full
    size copy of the 4D data is made. Returns gx + 1j*gy (sy, sx).
    """

    print_and_log('')
    print_and_log(f'################## Original CoM Process ##################')
    print_and_log(f'inner_radiuss: {inner_radius} Alpha')
    print_and_log(f'outer_radius: {outer_radius} Alpha')


    sy, sx, dy, dx = data_4D.shape

    Annular_ROI = annular_mask(dy, dx, aperture_radius*inner_radius, aperture_radius*outer_radius, center_dy, center_dx)

    X, Y = np.meshgrid(np.arange(dx)-center_dx, np.arange(dy)-center_dy)
    weights = np.stack([Annular_ROI, Annular_ROI * X, Annular_ROI * Y])              # (3, dy, dx)

    sums = np.zeros((3, sy, sx))
    rows = max(1, int(chunk_bytes // (sx * dy * dx * 8)))
    for r0 in range(0, sy, rows):
        block = np.asarray(data_4D[r0:r0+rows], dtype=np.float64)
        sums[:, r0:r0+rows] = np.tensordot(weights, block, axes=([1, 2], [2, 3]))

    total = sums[0]
    valid = total > 0
    if not valid.all():
        print_and_log(f'Warning: {np.sum(~valid)} scan positions have no positive intensity in the ROI, their CoM is set to 0')
    gx = np.divide(sums[1], total, out=np.zeros_like(total), where=valid)
    gy = np.divide(sums[2], total, out=np.zeros_like(total), where=valid)

    return gx + 1j*gy




def curl_curve(
        g, 
        test_angle_range = np.arange(-89.0, 90.0, 1.0), 
        dx = 1.0, 
        dy = 1.0
):
    """
    g: complex ndarray (ny, nx)
    test_angle_range: array of angles (degrees)
    dx, dy: grid spacing
    returns:
        angles (n_angles,)
        mean_curl_no_flip (n_angles,)
        mean_curl_flipx (n_angles,)
    """

    print_and_log('')
    print_and_log(f'################# Calculating Curl Curve #################')

    amp = np.abs(g)              # (ny, nx)
    phs = np.angle(g)            # (ny, nx)
    theta_r = np.deg2rad(test_angle_range)[:, None, None]  # (n_angles, 1, 1)

    g_rot = amp[None, :, :] * np.exp(1j * (phs[None, :, :] + theta_r))

    Fx = np.real(g_rot)  # (n_angles, ny, nx)
    Fy = np.imag(g_rot)  # (n_angles, ny, nx)

    dFy_dx = np.gradient(Fy, dx, axis=-1)
    dFx_dy = np.gradient(Fx, dy, axis=-2)
    curl_z = dFy_dx - dFx_dy

    mean_curl = np.mean(np.abs(curl_z), axis=(-2, -1))

    Fx_flip = -Fx
    Fy_flip = Fy
    dFy_dx_flip = np.gradient(Fy_flip, dx, axis=-1)
    dFx_dy_flip = np.gradient(Fx_flip, dy, axis=-2)
    curl_z_flip = dFy_dx_flip - dFx_dy_flip

    mean_curl_flip = np.mean(np.abs(curl_z_flip), axis=(-2, -1))

    ind_min = np.argmin(mean_curl).item()
    ind_flip_min = np.argmin(mean_curl_flip).item()

    if mean_curl[ind_min] <= mean_curl_flip[ind_flip_min]:
        bast_angle_1 = - test_angle_range[ind_min]
        if bast_angle_1 <= 0:
            bast_angle_2 = bast_angle_1 + 180
        else:
            bast_angle_2 = bast_angle_1 - 180
        print_and_log(f'Best Scan Rotate Angle: {bast_angle_1} or {bast_angle_2} degrees')
        print_and_log('No Flipping Required')
    else:
        bast_angle_1 = - test_angle_range[ind_flip_min]
        if bast_angle_1 <= 0:
            bast_angle_2 = bast_angle_1 + 180
        else:
            bast_angle_2 = bast_angle_1 - 180
        print_and_log(f'Best Scan Rotate Angle: {bast_angle_1} or {bast_angle_2} degrees')
        print_and_log('Flipping Required !')

    return test_angle_range, mean_curl, mean_curl_flip

    




