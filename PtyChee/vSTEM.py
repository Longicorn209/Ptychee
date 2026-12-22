"""
Author: Zeyu Wang
Date: September 2025
Description: "virtual STEM"
"""

import numpy as np
import time

from .utils import print_and_log, log_to_file, r_map



def vSTEM(
        data_4D,
        center_dy,
        center_dx,
        aperture_radius,
        radius_list,
        return_rings=False,
):
    """Virtual STEM images from annular detectors defined on the diffraction patterns.

    The 4D data is projected once onto thin detector rings, which gives a 3D stack (n_ring, sy, sx); the image of an
    annular detector is the sum of its rings. The rings are about 0.05 BF disk radius wide (at least one pixel) and the
    radii of radius_list are always ring edges, so the detectors are exact.
    radius_list: list of (inner, outer) radii in units of the BF disk radius (aperture_radius, pixels),
    for example [(0, 1), (1, 2), (2, 4)] for BF, ABF/LAADF-like and ADF images. The detector is centred at
    (center_dy, center_dx). The scan rows are processed in chunks, so no full-size copy of the data is made.
    Returns an array (len(radius_list), sy, sx), one image per detector; with return_rings also the ring stack and the
    ring edges (n_ring + 1,) in units of the BF disk radius.
    """
    print_and_log('')
    print_and_log(f'#################### vSTEM Parameters ####################')
    print_and_log(f'Radius Range List:')
    for radius_range in radius_list:
        print_and_log(f'({radius_range[0]} - {radius_range[1]}) Alpha')

    sy, sx, dy, dx = data_4D.shape

    n_pic = len(radius_list)

    # ring edges: regular grid out to the detector corner, grid edges close to a requested radius are replaced by it
    rr = r_map(dy, dx, center_dy, center_dx)
    step = max(0.05, 1/aperture_radius)
    grid = np.arange(int(np.ceil(rr.max()/aperture_radius/step + 1e-9)) + 1) * step
    radii = np.unique(np.asarray(radius_list, dtype=np.float64))
    radii = radii[(radii > 0) & (radii < grid[-1])]
    keep = np.abs(grid[1:-1, None] - radii).min(axis=1, initial=np.inf) > step/2
    ring_edges = np.unique(np.concatenate([grid[[0, -1]], grid[1:-1][keep], radii]))
    n_ring = len(ring_edges) - 1

    # ring masks (dy*dx, n_ring): ring_edges[k] <= r < ring_edges[k+1]
    ring_id = np.searchsorted(ring_edges*aperture_radius, rr.ravel(), side='right') - 1
    ring_masks = np.zeros((dy*dx, n_ring))
    ring_masks[np.arange(dy*dx), ring_id] = 1

    rings = np.zeros((n_ring, sy, sx))
    rows = max(1, int(2**28 // (sx * dy * dx * 8)))
    n_chunk = int(np.ceil(sy/rows))

    start_time = time.time()
    print_and_log('')
    print_and_log(f'##################### vSTEM Process ######################')
    print("\rvSTEM progressing: {:^3.0f}%[{}->{}] ?iter/s ({:0>2}:{:0>2}:{:0>2}<??:??:??)".format(0,"*"*0,"."*10,0,0,0),end = "")
    for i in range(n_chunk):
        time_i0 = time.time()

        block = np.asarray(data_4D[i*rows:(i+1)*rows], dtype=np.float64).reshape(-1, dy*dx)
        rings[:, i*rows:(i+1)*rows] = (block @ ring_masks).T.reshape(n_ring, -1, sx)

        time_is = max(time.time()-time_i0, 1e-6)
        speed = 1/time_is
        process = (i+1)/n_chunk*100
        aa = "*" * int(process/10)
        bb = "." * (10-int(process/10))
        dur = int(time.time() - start_time)
        time_remain = int((n_chunk-i-1)*time_is)
        dur_h = dur//3600
        dur_m = (dur-dur_h*3600)//60
        dur_s = dur-dur_h*3600-dur_m*60
        time_remain_h = time_remain//3600
        time_remain_m = (time_remain-time_remain_h*3600)//60
        time_remain_s = time_remain-time_remain_h*3600-time_remain_m*60
        print("\rvSTEM progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process,aa,bb,speed,dur_h,dur_m,dur_s,time_remain_h,time_remain_m,time_remain_s),end = "")
    print('')

    vSTEM_siries = np.zeros((n_pic, sy, sx))
    for i in range(n_pic):
        k0, k1 = np.searchsorted(ring_edges, radius_list[i])
        vSTEM_siries[i] = rings[k0:k1].sum(axis=0)
    total_time = time.time() - start_time

    log_to_file("vSTEM progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process,aa,bb,speed,dur_h,dur_m,dur_s,time_remain_h,time_remain_m,time_remain_s))
    print_and_log(f'vSTEM process finished in {total_time} s')

    if return_rings:
        return vSTEM_siries, rings, ring_edges
    return vSTEM_siries
