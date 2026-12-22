"""
Author: Zeyu Wang
Date: September 2025
Description: "virtual STEM"
"""

import numpy as np
import time

from .utils import print_and_log, log_to_file, annular_mask



def vSTEM(
        data_4D,
        center_dy,
        center_dx,
        aperture_radius,
        radius_list,
):
    """Virtual STEM images from annular detectors defined on the diffraction patterns.

    radius_list: list of (inner, outer) radii in units of the BF disk radius (aperture_radius, pixels),
    for example [(0, 1), (1, 2), (2, 4)] for BF, ABF/LAADF-like and ADF images. The detector is centred at
    (center_dy, center_dx). The scan rows are processed in chunks, so no full-size copy of the data is made.
    Returns an array (len(radius_list), sy, sx), one image per detector.
    """
    print_and_log('')
    print_and_log(f'#################### vSTEM Parameters ####################')
    print_and_log(f'Radius Range List:')
    for radius_range in radius_list:
        print_and_log(f'({radius_range[0]} - {radius_range[1]}) Alpha')

    sy, sx, dy, dx = data_4D.shape

    n_pic = len(radius_list)

    vSTEM_siries = np.zeros((n_pic, sy, sx))

    start_time = time.time()
    print_and_log('')
    print_and_log(f'##################### vSTEM Process ######################')
    print("\rvSTEM progressing: {:^3.0f}%[{}->{}] ?iter/s ({:0>2}:{:0>2}:{:0>2}<??:??:??)".format(0,"*"*0,"."*10,0,0,0),end = "")
    for i in range(n_pic):
        time_i0 = time.time()

        inner_r = radius_list[i][0]
        outer_r = radius_list[i][1]

        mask = annular_mask(dy, dx, inner_r*aperture_radius, outer_r*aperture_radius, center_dy, center_dx)

        # sum over the detector of data * mask, scan rows in chunks (no full size copy of the 4D data)
        rows = max(1, int(2**28 // (sx * dy * dx * 8)))
        for r0 in range(0, sy, rows):
            block = np.asarray(data_4D[r0:r0+rows], dtype=np.float64)
            vSTEM_siries[i, r0:r0+rows] = np.tensordot(block, mask, axes=([2, 3], [0, 1]))

        time_is = max(time.time()-time_i0, 1e-6)
        speed = 1/time_is
        process = (i+1)/n_pic*100
        aa = "*" * int(process/10)
        bb = "." * (10-int(process/10))
        dur = int(time.time() - start_time)
        time_remain = int((n_pic-i-1)*time_is)
        dur_h = dur//3600
        dur_m = (dur-dur_h*3600)//60
        dur_s = dur-dur_h*3600-dur_m*60
        time_remain_h = time_remain//3600
        time_remain_m = (time_remain-time_remain_h*3600)//60
        time_remain_s = time_remain-time_remain_h*3600-time_remain_m*60
        print("\rvSTEM progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process,aa,bb,speed,dur_h,dur_m,dur_s,time_remain_h,time_remain_m,time_remain_s),end = "")
    print('')
    total_time = time.time() - start_time

    log_to_file("vSTEM progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process,aa,bb,speed,dur_h,dur_m,dur_s,time_remain_h,time_remain_m,time_remain_s))
    print_and_log(f'vSTEM process finished in {total_time} s')

    return vSTEM_siries



def vSTEM_rings(data_4D, center_dy, center_dx, aperture_radius, ring_step=0.05, chunk_bytes=2**28):
    """Images of thin detector rings, for the interactive virtual detector of the report.

    The detector is divided into rings of width ring_step (units of the BF disk radius, at least one pixel) around
    (center_dy, center_dx), out to the farthest detector corner; any annular detector made of whole rings is the sum of
    their images. The scan rows are processed in chunks (one pass over the data).
    Returns rings (n_ring, sy, sx) and the ring edges (n_ring + 1,) in units of the BF disk radius.
    """
    sy, sx, dy, dx = data_4D.shape
    step = max(ring_step, 1.0 / aperture_radius)
    yy, xx = np.meshgrid(np.arange(dy) - center_dy, np.arange(dx) - center_dx, indexing='ij')
    rr = np.sqrt(yy**2 + xx**2) / aperture_radius
    n_ring = int(np.ceil(rr.max() / step + 1e-9))
    edges = np.arange(n_ring + 1) * step
    ring_id = np.minimum((rr / step).astype(np.int64), n_ring - 1).ravel()
    onehot = np.zeros((dy * dx, n_ring))
    onehot[np.arange(dy * dx), ring_id] = 1

    rings = np.zeros((n_ring, sy * sx))
    rows = max(1, int(chunk_bytes // (sx * dy * dx * 8)))
    for r0 in range(0, sy, rows):
        block = np.asarray(data_4D[r0:r0+rows], dtype=np.float64).reshape(-1, dy * dx)
        rings[:, r0*sx:r0*sx + block.shape[0]] = (block @ onehot).T

    print_and_log(f'virtual detector rings: {n_ring} rings of {step:.3g} Alpha')
    return rings.reshape(n_ring, sy, sx), edges