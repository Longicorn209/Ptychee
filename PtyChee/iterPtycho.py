"""
Author: Zeyu Wang
Date: November 2026
Description: "iterative ptychogrphay"
"""

import os
import shutil
import numpy as np
import time



import torch
from torch.fft import fft2, ifft2, fftn, ifftn, fftshift, ifftshift, fftfreq
import torch.nn.functional as F



from .utils import print_and_log, log_to_file, get_subplot_grid, RGB_Complex_Plot, calculate_wavelength, Chi_defocus
from .output import initial_probe_plot, initial_probe_mixstates_plot, position_cluster_plot, interrupted_error_plot





def calculate_iterPtycho_move(reciprocalSpace_pixel_size, scan_step, data_shape):
    """Scan step in units of real-space (object) pixels.

    The real-space pixel size is 1/(reciprocalSpace_pixel_size*dx). Returns scan_step / real-space pixel size.
    """
    
    dx = data_shape[3]

    realSpace_pixel_size = 1/reciprocalSpace_pixel_size/dx
    ptycho_move = scan_step/realSpace_pixel_size

    print_and_log(f'real space pixel size: {realSpace_pixel_size} Å/pixel')
    print_and_log(f'ptycho move: {ptycho_move} pixels')

    return ptycho_move



def initialize_iterPtycho_patch_position(data_shape, scan_rotation_angle, scan_flip, ptycho_move, Obj_pad):
    """Initial scan positions in object pixels.

    The scan grid (sy, sx) is rotated by scan_rotation_angle (degrees), optionally flipped, scaled by ptycho_move and
    shifted by Obj_pad. Returns posset (sy*sx, 5): [scan row, scan column, object y, object x, position index].
    """

    sy, sx, *_ = data_shape

    positions = np.zeros((sy*sx,2))
    positions[:, 0] = np.repeat(np.arange(sy), sx)
    positions[:, 1] = np.tile(np.arange(sx), sy)

    if scan_flip:  
        scan_rotation_angle *= -1
    theta_r = np.pi*scan_rotation_angle/180
    #R_cw_array = np.array([[np.cos(theta_r), -np.sin(theta_r)], [np.sin(theta_r), np.cos(theta_r)]])
    R_ccw_array = np.array([[np.cos(theta_r), np.sin(theta_r)], [-np.sin(theta_r), np.cos(theta_r)]])
    positions_spin = np.dot(R_ccw_array, positions.T)

    positions_spin[0] -= np.min(positions_spin[0])
    positions_spin[1] -= np.min(positions_spin[1])

    posset = np.zeros((sy*sx,5))
    posset[:, 0] = positions[:, 0]
    posset[:, 1] = positions[:, 1]
    posset[:, 2] = positions_spin[0]*ptycho_move + Obj_pad
    posset[:, 3] = positions_spin[1]*ptycho_move + Obj_pad
    posset[:, 4] = np.arange(sy*sx)

    if scan_flip:
        posset[:, 3] = np.max(posset[:, 3]) - posset[:, 3] + Obj_pad

    return posset



def initialize_iterPtycho_probe(paCBED, reciprocalSpace_pixel_size, Voltage, defocus, show_probe0=False, show_results=None):
    """Initial probe from the PACBED: aperture times defocus phase.

    The aperture is a disk with the area of the BF disk of paCBED (threshold 0.5), centred on the detector grid
    ((dy-1)/2, (dx-1)/2), times the defocus phase chi (defocus in Å, centred at dy/2, dx/2), scaled to the mean
    amplitude of the PACBED, and transformed to real space.
    Returns probe0 (dy, dx) and k_theta (dy, dx), the scattering angles of the propagator grid (centred at dy/2, dx/2).
    """

    dy, dx = paCBED.shape

    chi, k_theta = Chi_defocus(dy, dx, reciprocalSpace_pixel_size, Voltage, defocus)

    Ronchi_norm = (paCBED - np.amin(paCBED)) / np.ptp(paCBED)
    BFdisk = np.ones(Ronchi_norm.shape) * (Ronchi_norm > 0.5)
    # ApeFunc = BFdisk * np.exp(-1j*chi) * np.mean(np.sqrt(paCBED))

    radius = np.sqrt(np.sum(BFdisk) / np.pi)
    qy, qx = np.ogrid[:dy, :dx]
    Aperture = ((qy - (dy - 1) / 2)**2 + (qx - (dx - 1) / 2)**2 <= radius**2).astype(np.float32)
    ApeFunc = Aperture * np.exp(-1j * chi) / np.mean(Aperture) * np.mean(np.sqrt(paCBED))

    # ApeFunc = Aperture * np.exp(-1j * chi) / np.sum(Aperture) * np.sqrt(np.sum(paCBED))

    # ApeFunc = np.sqrt(paCBED)*np.exp(-1j*chi) #/ np.mean(np.sqrt(paCBED))

    
    probe0 = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ApeFunc)))

    if show_probe0:
        initial_probe_plot(probe0, show_results=show_results)

    return probe0, k_theta



def initialize_iterPtycho_probe_mixstates(paCBED, reciprocalSpace_pixel_size, Voltage, defocus, n_state, gene_mode='Hermite', show_probe_mixstates=False, show_results=None):
    """Initial mixed-state probe: probe0 and higher modes generated from it.

    The states beyond the first are probe0 multiplied by Hermite-Gaussian (gene_mode='Hermite') or Laguerre-Gaussian
    (gene_mode='Laguerre') functions, damped with the mode order and sorted by decreasing intensity. n_state: number of probe states.
    Returns proben (n_state, dy, dx) and k_theta.
    """
    print_and_log('')
    print_and_log(f'############### Probe Mixstates Parameters ###############')

    if gene_mode not in ('Hermite', 'Laguerre'):
        raise ValueError("gene_mode must be 'Hermite' or 'Laguerre'")

    probe0, k_theta = initialize_iterPtycho_probe(paCBED, reciprocalSpace_pixel_size, Voltage, defocus)

    dy, dx = probe0.shape

    intensity = np.abs(probe0)**2
    total_energy = intensity.sum()

    xx = (np.arange(dx)-dx/2)
    yy = (np.arange(dy)-dy/2)

    xx_grid, yy_grid = np.meshgrid(xx, yy)
    rr = np.sqrt(xx_grid**2 + yy_grid**2)

    sort_idx = np.argsort(rr.flatten())
    cum_energy = np.cumsum(intensity.flatten()[sort_idx])
    w = rr.flatten()[sort_idx][cum_energy >= 0.9*total_energy][0]

    h_list = [[0,0],[0,1],[1,0],[2,0],[1,1],
            [0,2],[0,3],[1,2],[2,1],[3,0],
            [4,0],[3,1],[2,2],[1,3],[0,4],
            [1,4],[2,3],[3,2],[4,1],[4,2],
            [3,3],[2,4],[3,4],[4,3],[4,4]]
    
    proben = np.zeros((n_state, dy, dx), dtype=np.complex64)

    if gene_mode == 'Hermite':
        X = xx/w
        Y = yy/w

        def hermiteH(n, x):
            """Physicists' Hermite polynomial H_n(x) by recursion."""
            if n == 0:
                return np.ones(len(x))
            elif n == 1:
                return 2*x
            else:
                return 2*x*hermiteH(n-1, x) - 2*(n-1)*hermiteH(n-2, x)

        for i in range(n_state):
            m, n = h_list[i]
            Hx, Hy = np.meshgrid(hermiteH(m, X)*np.exp(-X**2/2), hermiteH(n, Y)*np.exp(-Y**2/2))
            proben[i] = Hx*Hy*probe0/(m+1)**2/(n+1)**2

        intensities = np.sum(np.abs(proben)**2, axis=(-2, -1))
        intensities_order = np.argsort(intensities)[::-1]
        proben = proben[intensities_order]

    elif gene_mode == 'Laguerre':
        X = xx/w
        Y = yy/w
        X_grid, Y_grid = np.meshgrid(X, Y)
        
        R = np.sqrt(X_grid**2 + Y_grid**2)
        theta = np.arctan2(Y_grid, X_grid)

        def laguerre(n, k, x):
            """Generalized Laguerre polynomial L_n^k(x) by recursion."""
            if n == 0:
                return np.ones_like(x)
            elif n == 1:
                return (k + 1 - x)
            else:
                return ( (2*(n-1) + k + 1 - x) * laguerre(n-1, k, x) 
                    - (n-1 + k) * laguerre(n-2, k, x)) / n 
            
        for i in range(n_state):
            p, l = h_list[i]
            L = laguerre(p, l, 2*R**2)
            radial = (R**l)*L*np.exp(-R**2)
            angular = np.cos(l*theta)
            proben[i] = radial*angular*probe0 / ((p+1)**2*(l+1)**2)

        intensities = np.sum(np.abs(proben)**2, axis=(-2, -1))
        intensities_order = np.argsort(intensities)[::-1]
        proben = proben[intensities_order]


    if show_probe_mixstates == True:
        initial_probe_mixstates_plot(proben, show_results=show_results)

    print_and_log(f'Probe States: {n_state}')
    print_and_log(f'Probe Generation Mode: {gene_mode}')
    print_and_log(f'Probe Radius: {w} pixels')

    return proben, k_theta



def inialize_iterPtycho_object_multislice(data_shape, posset, n_slice, Obj_pad):
    """Initial multislice object of ones, large enough for all scan positions plus the probe size and 2*Obj_pad.

    Returns objectn (n_slice, Oy, Ox).
    """
    *_ , dy, dx = data_shape

    print_and_log('')
    print_and_log(f'############# Object Multi-slice Parameters ##############')
    print_and_log(f'Object Slices: {n_slice}')

    syptp = np.max(posset[:, 2]) - np.min(posset[:, 2])
    sxptp = np.max(posset[:, 3]) - np.min(posset[:, 3])

    objectn = np.ones((n_slice, int(syptp+1)+dy+2*Obj_pad, int(sxptp+1)+dx+2*Obj_pad))
    print_and_log(f"recovered objFunc shape: {objectn.shape}")
    return objectn



def initialize_iterPtycho_object_mixstates(objectn, n_object_state, occupancy=None, init_noise=1e-2, seed=0):
    """Mixed-state object (Thibault & Menzel, Nature 494, 68 (2013)), with fixed occupancies as in PtyRAD.

    The measured intensity is the incoherent sum over all object states l and probe states k:
        I = sum_l w_l sum_k |F[ multislice(P_k, O_l) ]|^2,   sum_l w_l = 1
    Every object state O_l is a full multislice stack. The occupancies w_l are fixed during the reconstruction.
    objectn  : (n_slice, Oy, Ox) single-state object
    occupancy: None = uniform, or a list / array of n_object_state non-negative numbers (normalized to sum 1)
    init_noise: rad, std of a random phase added to the states beyond the first; identical states would receive
                identical updates and never separate, so their symmetry has to be broken.
    Returns objectn (n_object_state, n_slice, Oy, Ox) and the occupancies (n_object_state,).
    """
    if occupancy is None:
        occupancy = np.ones(n_object_state)
    occupancy = np.asarray(occupancy, dtype=np.float64).ravel()
    if len(occupancy) != n_object_state:
        raise ValueError(f'object_state_occupancy has {len(occupancy)} entries but n_object_state = {n_object_state}')
    if np.any(occupancy < 0) or occupancy.sum() <= 0:
        raise ValueError('object_state_occupancy must be non-negative and not all zero')
    occupancy = occupancy / occupancy.sum()

    objectn = np.repeat(objectn[None].astype(np.complex64), n_object_state, axis=0)
    if n_object_state > 1:
        rng = np.random.default_rng(seed)
        noise_phase = init_noise * rng.standard_normal(objectn[1:].shape)
        objectn[1:] = objectn[1:] * np.exp(1j * noise_phase)

        print_and_log('')
        print_and_log(f'############## Object Mixstates Parameters ###############')
        print_and_log(f'Object States: {n_object_state}')
        print_and_log(f'Object State Occupancies: {np.round(occupancy, 4).tolist()}')
        print_and_log(f'Object State Initial Phase Noise: {init_noise} rad')

    return objectn, occupancy.astype(np.float32)



def load_iterPtycho_results(resume_dir, posset, proben0, objectn, scan_rotation_angle, scan_flip):
    """Start values of a continued reconstruction from the files of an earlier run in resume_dir.

    Reads the object (Object_States_Complex.npy for several object states, otherwise Object_Complex.npy), the probe
    (Probe_Complex.npy) and, if the positions were corrected, their shifts (scan_position_shift.txt). posset, proben0 and
    objectn are the initial values of this run, their shapes have to match. The files are first copied to
    resume_dir/before_resume_<time>, because the continued run overwrites them.
    Returns posset, proben, objectn and whether separate object states were loaded.
    """
    files = {name: os.path.join(resume_dir, name) for name in ('Object_Complex.npy', 'Object_States_Complex.npy', 'Probe_Complex.npy', 'scan_position_shift.txt',
                                                                  'Object_Phase.tif', 'Object_Phase.png', 'Object_Phase.npy', 'Probe_Complex.png', 'Probe_Comparison.png')}      # this line is only copied
    states_loaded = objectn.shape[0] > 1 and os.path.exists(files['Object_States_Complex.npy'])
    obj = np.load(files['Object_States_Complex.npy' if states_loaded else 'Object_Complex.npy'])
    prb = np.load(files['Probe_Complex.npy'])
    if obj.shape != (objectn.shape if states_loaded else objectn.shape[1:]) or prb.shape != proben0.shape:
        raise ValueError(f'resume_dir: object {obj.shape} and probe {prb.shape} do not match this run, object {objectn.shape} and probe {proben0.shape} (same data crop, n_slice, n_state, n_object_state and Obj_pad needed)')
    objectn = (obj if states_loaded else objectn * obj).astype(np.complex64)      # single-state object: keeps the noise that separates the object states

    if os.path.exists(files['scan_position_shift.txt']):      # shifts in the scan frame -> object frame (inverse of position_correction_plot)
        table = np.loadtxt(files['scan_position_shift.txt'], ndmin=2)
        theta_r = np.pi * scan_rotation_angle / 180 * (-1 if scan_flip else 1)
        shift = np.dot(np.array([[np.cos(theta_r), np.sin(theta_r)], [-np.sin(theta_r), np.cos(theta_r)]]), table[:, 3:5].T).T
        if scan_flip:
            shift[:, 1] *= -1
        posset = posset.copy()
        posset[table[:, 0].astype(np.int64), 2:4] += shift

    backup_dir = os.path.join(resume_dir, 'before_resume_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(backup_dir)
    for path in files.values():
        if os.path.exists(path):
            shutil.copy2(path, backup_dir)

    print_and_log('')
    print_and_log(f'Resume from: {resume_dir}')
    print_and_log(f'    Corrected Scan Positions Loaded: {os.path.exists(files["scan_position_shift.txt"])}')
    print_and_log(f'    Earlier Results Copied to: {backup_dir}')
    return posset, prb.astype(np.complex64), objectn, states_loaded



def object_states_constraint(objectn, occupancy, n_done, start_iteration, init_noise=1e-2, coupling=0):
    """Schedule and coupling of the mixed-state object (objectn (M,n_slice,Oy,Ox)), applied after every iteration.

    n_done < start_iteration : the states are replaced by their occupancy-weighted mean, so the reconstruction is the
                               single-state one (probe, positions and propagator converge on a non-degenerate model first).
    n_done == start_iteration: the states are separated by a random phase of std init_noise on the states beyond the first.
    coupling > 0             : amplitude and phase of every state are pulled towards their occupancy-weighted means
                                   |O_l| <- |O_l| - coupling * (|O_l| - sum_l w_l |O_l|)
                                   phi_l <- phi_l - coupling * wrap(phi_l - arg(sum_l w_l O_l))
                               (similar in spirit to the object-mode similarity loss of PtyRAD), which suppresses states
                               splitting the noise or the lattice between them, so that only variations supported by the
                               data survive. Amplitude and phase are pulled separately: pulling the complex values towards
                               their complex mean would also lower the amplitude wherever the phases of the states differ.
    """
    w = occupancy.view(-1, 1, 1, 1)
    if n_done < start_iteration:
        return (w * objectn).sum(dim=0, keepdim=True).expand_as(objectn).clone()
    if n_done == start_iteration:
        objectn = objectn.clone()
        objectn[1:] = objectn[1:] * torch.exp(1j * init_noise * torch.randn(objectn[1:].shape, device=objectn.device))
    if coupling > 0:
        amp = objectn.abs()
        amp = amp - coupling * (amp - (w * amp).sum(dim=0, keepdim=True))
        dphi = (objectn * (w * objectn).sum(dim=0, keepdim=True).conj()).angle()      # phi_l - mean phase, wrapped
        objectn = amp * torch.exp(1j * (objectn.angle() - coupling * dphi))
    return objectn


def sort_probe_states(proben, keep_first=False):
    """Sort the probe states by energy, strongest first.
    keep_first=True (OPR running): state 0 carries the OPR variation and stays in place, only states 1.. are sorted,
    otherwise near-equal state energies make the OPR variation jump between states from one iteration to the next.
    """
    intensities = proben.abs().pow(2).sum(dim=(-2, -1))
    if keep_first:
        intensities_order = torch.cat([torch.zeros(1, dtype=torch.long, device=proben.device),
                                       torch.argsort(intensities[1:], descending=True) + 1])
    else:
        intensities_order = torch.argsort(intensities, descending=True)
    return proben[intensities_order]


def probe_orthogonalization(proben, n_state, device):
    """Orthogonalize the probe states by diagonalizing their Gram matrix P* P (eigenvectors applied to the states)."""
    # compute upper half of P* @ P
    pairwise_dot_product = torch.zeros((n_state, n_state), dtype=torch.complex64, device=device)

    for i in range(n_state):
        for j in range(i,n_state):
            pairwise_dot_product[i, j] = (proben[i].conj() * proben[j]).sum()
    # compute eigenvectors (effectively cheaper way of computing V* from SVD)
    _, evecs = torch.linalg.eigh(pairwise_dot_product, UPLO="U")
    proben = torch.tensordot(evecs.T, proben, dims=1)
    return proben



def build_pupil_phase_basis(dy, dx, NA, r_mask, device):
    """Aberration basis of the pupil phase up to 5th order, chi = 2pi/lambda * sum_n C_n * basis_n (Krivanek notation).

    rho is the scattering angle (rad, NA at the aperture edge r_mask), theta the azimuth. Every term carries the
    conventional prefactor 1/(order+1), so the fitted coefficients are the usual aberration coefficients
    (C1 defocus, A1 two-fold astigmatism, B2 axial coma, A2 three-fold astigmatism, C3 spherical, ...);
    suffix _a: cos (x) component, _b: sin (y) component.
    Returns basis (21,dy,dx) and the aperture mask (dy,dx).
    """
    y, x = torch.meshgrid(
        torch.linspace(-dy//2, dy//2-1, dy, device=device),
        torch.linspace(-dx//2, dx//2-1, dx, device=device),
        indexing='ij')

    rho_pixels = torch.sqrt(x**2 + y**2)
    mask = rho_pixels <= r_mask
    rho = rho_pixels * NA / r_mask
    theta = torch.atan2(y, x)

    basis = []

    basis.append(torch.ones_like(rho))  # Piston

    basis.append( rho * torch.cos(theta))  # Image shift x
    basis.append( rho * torch.sin(theta))  # Image shift y

    basis.append(0.5 * rho**2 * torch.cos(2*theta))   # A1_a
    basis.append(0.5 * rho**2)                        # C1
    basis.append(0.5 * rho**2 * torch.sin(2*theta))   # A1_b

    basis.append((1/3) * rho**3 * torch.sin(3*theta)) # A2_b
    basis.append((1/3) * rho**3 * torch.sin(theta))   # B2_b
    basis.append((1/3) * rho**3 * torch.cos(theta))   # B2_a
    basis.append((1/3) * rho**3 * torch.cos(3*theta)) # A2_a

    basis.append((1/4) * rho**4 * torch.sin(4*theta))  # A3_b
    basis.append((1/4) * rho**4 * torch.sin(2*theta))  # S3_b
    basis.append((1/4) * rho**4)                        # C3
    basis.append((1/4) * rho**4 * torch.cos(2*theta))  # S3_a
    basis.append((1/4) * rho**4 * torch.cos(4*theta))  # A3_a

    basis.append((1/5) * rho**5 * torch.sin(5*theta))  # A4_b
    basis.append((1/5) * rho**5 * torch.sin(3*theta))  # D4_b
    basis.append((1/5) * rho**5 * torch.sin(theta))    # B4_b
    basis.append((1/5) * rho**5 * torch.cos(theta))    # B4_a
    basis.append((1/5) * rho**5 * torch.cos(3*theta))  # D4_a
    basis.append((1/5) * rho**5 * torch.cos(5*theta))  # A4_a

    basis = torch.stack(basis, dim=0)
    return basis, mask



def unwrap_phase_masked(phase, mask, max_iter=2000, tol=1e-10):
    """2D phase unwrapping inside a mask by unweighted least squares (Ghiglia & Romero, JOSA A 11, 107 (1994)).

    The unwrapped phase u minimizes sum over neighbouring pixel pairs inside the mask of
    (u_i - u_j - wrap(phi_i - phi_j))^2, i.e. its gradient matches the wrapped phase differences. The normal equations
    (a Poisson equation with Neumann boundaries at the mask edge) are solved matrix-free by conjugate gradients in
    float64, so the result is deterministic. The result is then made congruent with the input (u + wrap(phi - u)),
    i.e. it equals phi + 2*pi*k wherever the least-squares solution is within pi of the true phase.
    phase: (dy,dx) wrapped phase (tensor or array); mask: (dy,dx) bool. Returns a float64 numpy array, 0 outside the mask.
    """
    phi = torch.as_tensor(np.asarray(phase.cpu() if torch.is_tensor(phase) else phase), dtype=torch.float64)
    m = torch.as_tensor(np.asarray(mask.cpu() if torch.is_tensor(mask) else mask), dtype=torch.float64)
    wrap = lambda a: torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi
    mx = m[:, 1:] * m[:, :-1]                            # valid horizontal pairs
    my = m[1:, :] * m[:-1, :]                            # valid vertical pairs

    def div(gx, gy):                                     # D^T applied to pair differences
        """Transpose D^T of the forward differences applied to x and y pair values."""
        out = torch.zeros_like(phi)
        out[:, 1:] += gx
        out[:, :-1] -= gx
        out[1:, :] += gy
        out[:-1, :] -= gy
        return out

    def laplace(u):                                      # D^T D u restricted to the valid pairs
        """D^T D u restricted to the pixel pairs inside the mask (masked Neumann Laplacian)."""
        return div((u[:, 1:] - u[:, :-1]) * mx, (u[1:, :] - u[:-1, :]) * my)

    b = div(wrap(phi[:, 1:] - phi[:, :-1]) * mx, wrap(phi[1:, :] - phi[:-1, :]) * my)
    u = torch.zeros_like(phi)
    r = b.clone()
    p = r.clone()
    rr = (r * r).sum()
    rr0 = rr.clamp_min(1e-300)
    for _ in range(max_iter):
        if rr <= tol * rr0:
            break
        Ap = laplace(p)
        alpha = rr / (p * Ap).sum().clamp_min(1e-300)
        u += alpha * p
        r -= alpha * Ap
        rr_new = (r * r).sum()
        p = r + (rr_new / rr) * p
        rr = rr_new

    inside = m > 0
    u = u + torch.angle(torch.exp(1j * (phi - u)[inside]).mean())   # constant offset (free in least squares)
    u = u + wrap(phi - u)                                # congruent with the measured wrapped phase
    return (u * m).numpy()


def fit_probe_with_aberration(probe, wavelength, basis, mask, device):
    """Fit the pupil phase of a probe state with the aberration basis and rebuild the probe from the fit.

    probe: (dy,dx) probe in real space. The pupil phase is unwrapped inside the aperture only (unwrap_phase_masked,
    so the aperture edge does not introduce artificial jumps), and fitted by weighted least squares with the pupil
    amplitude as weight (pixels with little intensity have an unreliable phase). The basis columns are normalized
    before the solve and the solve runs in float64, which makes it well conditioned and reproducible (the raw
    columns span ~10 orders of magnitude). The fitted probe keeps the measured pupil amplitude and replaces the
    pupil phase by the fitted aberration phase.
    Returns a dict: 'probe_fit', 'phi_fit', 'coeff_phase_rad', 'coeff_wavefront_m' (in the unit of wavelength, Å),
    'mask', 'aberration_names', 'aberration_symbols'.
    """
    pupil = torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(probe)))
    amp = torch.abs(pupil)
    phase = torch.angle(pupil)

    mask_np = mask.cpu().numpy()
    phase_unwrap = unwrap_phase_masked(phase, mask_np)

    B = basis.reshape(basis.shape[0], -1).T[mask.flatten()].cpu().double().numpy()     # (N_mask, n_basis)
    y = phase_unwrap[mask_np].astype(np.float64)
    w = amp[mask].cpu().double().numpy()
    w = w / max(w.max(), 1e-30)
    col_norm = np.sqrt((B**2).mean(axis=0))
    col_norm[col_norm == 0] = 1
    c_scaled = np.linalg.lstsq(B / col_norm * w[:, None], y * w, rcond=None)[0]
    coeff_phase = -torch.from_numpy(c_scaled / col_norm).to(torch.float32).to(device)  # rad

    phi_fit = torch.sum(coeff_phase[:, None, None] * basis, dim=0)
    phi_fit[~mask] = 0.0
    pupil_fit = amp * torch.exp(-1j * phi_fit)
    # pupil_fit[~mask] = 0.0
    probe_fit = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(pupil_fit)))


    aberrations_m = (wavelength / (2 * torch.pi)) * coeff_phase

    aberration_names = [
        "Piston", "Image shift x", "Image shift y",
        "Two-fold astigmatism a", "Defocus", "Two-fold astigmatism b",
        "Three-fold astigmatism b", "Axial coma b", "Axial coma a", "Three-fold astigmatism a",
        "Four-fold astigmatism b", "Star aberration b", "Spherical aberration",
        "Star aberration a", "Four-fold astigmatism a",
        "Five-fold astigmatism b", "Three-lobe aberration b", "4th-order axial coma b",
        "4th-order axial coma a", "Three-lobe aberration a", "Five-fold astigmatism a"
    ]

    aberration_symbols = [
        "C0", "A0_a", "A0_b",
        "A1_a", "C1", "A1_b",
        "A2_b", "B2_b", "B2_a", "A2_a",
        "A3_b", "S3_b", "C3", "S3_a", "A3_a",
        "A4_b", "D4_b", "B4_b", "B4_a", "D4_a", "A4_a"
    ]

    return {
        "probe_fit": probe_fit,
        "phi_fit": phi_fit,
        "coeff_phase_rad": coeff_phase,          # rad
        "coeff_wavefront_m": aberrations_m,     # wavefront coefficients in the unit of the wavelength (Å)
        "mask": mask,
        "aberration_names": aberration_names,
        "aberration_symbols": aberration_symbols,
    }


def apply_probe_support_mask(proben_GPU, mask):
    """Probe support constraint: multiply the probe states in Fourier space (aperture plane) by mask."""

    proben_ape_GPU = fftshift(fft2(ifftshift(proben_GPU, dim=(1, 2)), dim=(1, 2)), dim=(1, 2))
    proben_ape_GPU *= mask

    return fftshift(ifft2(ifftshift(proben_ape_GPU, dim=(1, 2)), dim=(1, 2)), dim=(1, 2))


def scan_position_clustering(posset_GPU, n_block, device, plot_cluster=False, mode='BKD', show_results=None):
    """Split the scan positions into n_block spatially compact blocks for the block-wise update.

    mode: 'Morton' (Z-order curve), 'kmean' (k-means of the positions) or 'BKD' (balanced k-d tree: recursive median
    splits along the longer axis, equal block sizes). plot_cluster shows the blocks.
    Returns a list of n_block tensors of posset rows.
    """

    if mode == 'Morton':        
        # Morton order spatial cluster
        pos_y = posset_GPU[:, 2].to(torch.int32)
        pos_x = posset_GPU[:, 3].to(torch.int32)
        max_coord = max(pos_y.max().item(), pos_x.max().item())
        n_bits = max(1, int(max_coord).bit_length())
        morton_code = torch.zeros_like(pos_x)
        for bit in range(n_bits):
            morton_code |= ((pos_x >> bit) & 1) << (2 * bit)
            morton_code |= ((pos_y >> bit) & 1) << (2 * bit + 1)
        position_order = torch.argsort(morton_code)
        posset_sorted = posset_GPU[position_order]
        spatial_blocks = list(torch.tensor_split(posset_sorted, n_block, dim=0))

    if mode == 'kmean':
        # K-mean clustering for scan positions
        time_0 = time.time()
        print_and_log('')
        print('\rK-mean clustering for scan positions started', end="")
        pos_xy = posset_GPU[:, 2:4].to(torch.float32)
        pos_min = pos_xy.min(dim=0).values
        pos_max = pos_xy.max(dim=0).values
        pos_scale = (pos_max - pos_min).clamp_min(1e-8)
        pos_xy_scaled = (pos_xy - pos_min) / pos_scale
        n_block_y = max(1, int(np.sqrt(n_block)))
        n_block_x = int(np.ceil(n_block / n_block_y))
        while n_block_y * n_block_x < n_block:
            n_block_y += 1
        y_centers = torch.linspace(0.5 / n_block_y, 1 - 0.5 / n_block_y, n_block_y, device=device)
        x_centers = torch.linspace(0.5 / n_block_x, 1 - 0.5 / n_block_x, n_block_x, device=device)
        cy, cx = torch.meshgrid(y_centers, x_centers, indexing='ij')
        centroids = torch.stack((cy.flatten(), cx.flatten()), dim=1)[:n_block]
        for _ in range(50):
            dist = torch.cdist(pos_xy_scaled, centroids)
            labels = torch.argmin(dist, dim=1)
            counts = torch.bincount(labels, minlength=n_block)
            empty = torch.where(counts == 0)[0]
            if empty.numel() > 0:
                largest = torch.argsort(counts, descending=True)
                for empty_id, largest_id in zip(empty.tolist(), largest.tolist()):
                    if counts[largest_id] > 1:
                        candidate = torch.where(labels == largest_id)[0]
                        farthest = candidate[torch.argmax(dist[candidate, largest_id])]
                        centroids[empty_id] = pos_xy_scaled[farthest]
                        labels[farthest] = empty_id
                        counts[largest_id] -= 1
                        counts[empty_id] += 1
            new_centroids = torch.zeros_like(centroids)
            new_centroids.index_add_(0, labels, pos_xy_scaled)
            new_centroids = new_centroids / counts.clamp_min(1).to(torch.float32).unsqueeze(1)
            if torch.allclose(centroids, new_centroids, atol=1e-5):
                break
            centroids = new_centroids
        spatial_blocks = [posset_GPU[labels == k] for k in range(n_block) if torch.any(labels == k)]
        print_and_log(f'\rK-mean clustering for scan positions finished in {time.time()-time_0:.2f} s')

    if mode == 'BKD':
        #Balanced KD partition 
        pos_xy = posset_GPU[:, 2:4].to(torch.float32) 
        N_pos = pos_xy.shape[0] 
        n_block = min(n_block, N_pos) 
        spatial_blocks = [] 
        def split_block(indices, n_parts): 
            """Recursively split the positions `indices` into n_parts balanced blocks along their longer axis."""
            n_points = indices.numel() 
            if n_parts == 1: 
                spatial_blocks.append(posset_GPU[indices]) 
                return 
            pos = pos_xy[indices] 
            ranges = pos.max(dim=0).values - pos.min(dim=0).values 
            axis = torch.argmax(ranges).item() 
            order = torch.argsort(pos[:, axis]) 
            indices_sorted = indices[order] 
            n_left_parts = n_parts // 2 
            n_right_parts = n_parts - n_left_parts 
            n_left = (n_points * n_left_parts) // n_parts 
            n_left = max(1, min(n_points - 1, n_left)) 
            n_right = n_points - n_left 
            split_block(indices_sorted[:n_left], n_left_parts) 
            split_block(indices_sorted[n_left:], n_right_parts) 
        indices = torch.arange(N_pos, device=posset_GPU.device) 
        split_block(indices, n_block)


    if plot_cluster:
        # plot scan positions clustering
        position_cluster_plot(spatial_blocks, n_block, show_results=show_results)

    return spatial_blocks



def l2_fft_constraint(object_GPU, n_slice, l2_lambdaTikhonov):
    """Tikhonov (L2 gradient) regularization of every object slice in Fourier space.

    The Fourier modulus is divided by 1 + l2_lambdaTikhonov*|k|^2 (discrete Laplacian symbol), the phase is kept.
    """
    sy, sx = object_GPU.shape[-2:]
    ky = torch.fft.fftfreq(sy, d=1.0, device=object_GPU.device)
    kx = torch.fft.fftfreq(sx, d=1.0, device=object_GPU.device)
    ky, kx = torch.meshgrid(ky, kx, indexing='ij')
    k2 = 4*torch.sin(torch.pi*ky)**2 + 4*torch.sin(torch.pi*kx)**2

    for sn in range(n_slice):
        objSlice = object_GPU[sn]
        objfft = fft2(objSlice)
        objfft_abs = objfft.abs()

        objfft_abs = objfft_abs / (1 + l2_lambdaTikhonov*k2)

        objfft = objfft_abs*torch.exp(1j*objfft.angle())
        object_GPU[sn] = ifft2(objfft)

    return object_GPU



def l1_fft_constraint(object_GPU, n_slice, l1_softThreshold):
    """Soft threshold (L1 sparsity) of the Fourier modulus of every object slice.

    The threshold is l1_softThreshold times the mean modulus of the non-zero frequencies; the zero frequency
    (mean transmission) is not shrunk. The Fourier phase is kept.
    """
    for sn in range(n_slice):
        objSlice = object_GPU[sn]
        objfft = fft2(objSlice)
        objfft_abs = objfft.abs()

        # soft threshold relative to the mean modulus of the non-zero frequencies; the zero frequency
        # (mean transmission, index [0,0] of the unshifted FFT) is excluded from the mean and is not shrunk
        dc = objfft_abs[0, 0].clone()
        threshold = l1_softThreshold*(objfft_abs.sum() - dc)/max(objfft_abs.numel() - 1, 1)

        objfft_abs -= threshold
        objfft_abs[objfft_abs<=0] = 0
        objfft_abs[0, 0] = dc

        objfft = objfft_abs*torch.exp(1j*objfft.angle())
        object_GPU[sn] = ifft2(objfft)

    return object_GPU



def l0_fft_constraint(object_GPU, n_slice, l0_hardThreshold, keep_dc=False):
    """Hard threshold (L0 sparsity) of the Fourier modulus of every object slice.

    Frequencies with a modulus below l0_hardThreshold times the mean modulus are set to zero.
    keep_dc: the zero frequency is excluded from the mean and never set to zero (used for the phase, whose mean is
    arbitrary and may be small); False = original behaviour.
    """
    for sn in range(n_slice):
        objSlice = object_GPU[sn]
        objfft = fft2(objSlice)
        objfft_abs = objfft.abs()

        if keep_dc:
            dc = objfft_abs[0, 0].clone()
            hardThreshold = l0_hardThreshold*(objfft_abs.sum() - dc)/max(objfft_abs.numel() - 1, 1)
            objfft_abs[objfft_abs<=hardThreshold] = 0
            objfft_abs[0, 0] = dc
        else:
            hardThreshold = l0_hardThreshold*objfft_abs.mean()
            objfft_abs[objfft_abs<=hardThreshold] = 0

        objfft = objfft_abs*torch.exp(1j*objfft.angle())
        object_GPU[sn] = ifft2(objfft)

    return object_GPU



def build_kz_filter(Oy, Ox, n_slice, kz_beta, device):
    """kz regularization filter W = 1 - 2/pi * arctan2((kz_beta*qz)^2, qx^2 + qy^2), qz in cycles/slice, qx,qy in cycles/pixel.

    With physical frequencies kz = qz/dz and kr = q/dr this equals 1 - 2/pi*arctan((kz_beta*dz/dr)^2 * kz^2/kr^2),
    so for a fixed kz_beta the physical strength grows with the slice thickness dz. The engines therefore pass
    kz_beta = kz_regularization * slice_thickness / thickness_current when the thickness is optimised,
    i.e. kz_regularization keeps its meaning at the initial slice thickness.
    """
    qy = fftfreq(Oy, device=device)
    qx = fftfreq(Ox, device=device)
    qz = fftfreq(n_slice, device=device)
    qza, qya, qxa = torch.meshgrid(qz, qy, qx, indexing='ij')
    qz2 = (qza * kz_beta) ** 2
    qr2 = qxa ** 2 + qya ** 2
    return 1 - 2 / torch.pi * torch.arctan2(qz2, qr2)


def kz_constraint(object_GPU, Wz):
    """object_GPU (..., n_slice, Oy, Ox): leading dims (object states) are filtered independently."""
    return ifftn(fftn(object_GPU, dim=(-3, -2, -1))*Wz, dim=(-3, -2, -1))


def build_zblur_kernel(zblur_std, slice_thickness, device, dtype):
    """Gaussian blur kernel along z for the CURRENT slice thickness (both zblur_std and slice_thickness in Angstrom)."""
    kernel_size = 2 * int(np.ceil(5 * zblur_std / slice_thickness)) + 1
    z = (torch.arange(kernel_size, device=device) - kernel_size // 2) * slice_thickness
    z_kernel = torch.exp(-0.5 * (z / zblur_std)**2)
    z_kernel /= z_kernel.sum()
    return z_kernel.reshape(1, 1, kernel_size).to(dtype=dtype)


def zblur_constraint(object_GPU, z_kernel):
    """object_GPU (..., n_slice, Oy, Ox): leading dims (object states) are blurred independently."""
    *lead, n_slice, Oy, Ox = object_GPU.shape
    kernel_size = z_kernel.shape[-1]
    pad = kernel_size // 2

    obj = object_GPU.movedim(-3, -1).reshape(-1, 1, n_slice)
    obj = F.pad(obj, (pad, pad), mode='replicate')
    obj = F.conv1d(obj, z_kernel)

    object_GPU = obj.reshape(*lead, Oy, Ox, n_slice).movedim(-1, -3)

    return object_GPU


def rh_constraint(object_GPU, n_slice, rh_hardThreshold=0):
    """Positive phase constraint: phases of every object slice below rh_hardThreshold are set to 0, the amplitude is kept."""
    for sn in range(n_slice):
        objSlice = object_GPU[sn]
        objSlice_phase = objSlice.angle()
        objSlice_abs = objSlice.abs()
                
        objSlice_phase[objSlice_phase<rh_hardThreshold] = 0
        object_GPU[sn] = objSlice_abs*torch.exp(1j*objSlice_phase)

    return object_GPU



def POA_constraint(object_GPU):
    """Pure phase object approximation: set the object amplitude to 1, keep the phase."""
    return torch.exp(1j*object_GPU.angle())



def FFT_phase0_offset(object_GPU, n_slice, FFT_phase_offset=0):
    """Add FFT_phase_offset (rad) to the phase of the zero frequency of the FFT of every object slice, other frequencies unchanged.

    Applied once to the final object after the iterations (not a constraint inside the loop). Changing only the
    zero-frequency (unscattered) component equals adding the constant mean(O) * (exp(i*FFT_phase_offset) - 1) to the slice.
    object_GPU: (n_slice, Oy, Ox), n_slice is kept for compatibility.
    """
    mean = object_GPU.mean(dim=(-2, -1), keepdim=True)
    return object_GPU + mean * (np.exp(1j * FFT_phase_offset) - 1)



def wrap_phase(phase):
    """Wrap a phase (tensor) into [-pi, pi)."""
    return torch.remainder(phase + torch.pi, 2 * torch.pi) - torch.pi



def object_phase_step(object_slice, phase_slice, dObj):
    """Apply a complex object step dObj through the amplitude / phase parameterization O = A exp(i phi).

    Chain rule: dO = exp(i phi) dA + i O dphi, so the gradient with respect to the real parameters is
      dA = Re(dObj exp(-i phi)),   dphi = A Im(dObj exp(-i phi)) / mean(A^2) = Im(dObj conj(O)) / mean(A^2)
    The phase step is normalized by the mean of A^2 over the slice, so that for a unit-amplitude object it equals the
    phase of the complex step to first order; where the amplitude is small the phase moves slowly instead of jumping.
    The phase phi is accumulated directly and never wrapped into +-pi.
    object_slice, phase_slice, dObj: (..., Oy, Ox). Returns the new object and phase.
    """
    amp = object_slice.abs()
    w = dObj * torch.exp(-1j * phase_slice)
    phase_slice = phase_slice + amp * w.imag / amp.pow(2).mean(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    amp = (amp + w.real).clamp_min(0)
    return amp * torch.exp(1j * phase_slice), phase_slice



def sync_object_phase(object_GPU, object_phase):
    """Unwrapped phase congruent with the complex object after a complex-valued constraint: the branch closest to the
    previous unwrapped phase, object_phase + wrap(angle(O) - object_phase)."""
    return object_phase + wrap_phase(object_GPU.angle() - object_phase)



def log_object(object_GPU, object_phase, amp_min=1e-3):
    """log O = ln A + i*phi with the unwrapped phase phi (complex64), exp() of it is the object again.
    amp_min: lower bound of the amplitude A, against ln(0)."""
    return torch.complex(object_GPU.abs().clamp_min(amp_min).log(), object_phase)


def build_adaptive_propagator(k_theta, theta_x, theta_y, slice_thickness, wavelength, dy, dx, device):
    """Fresnel propagators of one slice for every scan position with a local tilt.

    phase = -pi*dz/lambda * (theta^2 - 2*theta_x*tan(tilt_x) - 2*theta_y*tan(tilt_y)), theta = k_theta.
    theta_x, theta_y: tilts (rad) per position; slice_thickness and wavelength in Å.
    Returns (n_pos, dy, dx) complex propagators in unshifted FFT order.
    """
    qy = torch.fft.fftshift(torch.fft.fftfreq(dy, device=device))
    qx = torch.fft.fftshift(torch.fft.fftfreq(dx, device=device))
    qya, qxa = torch.meshgrid(qy, qx, indexing='ij')
    q_norm = torch.sqrt(qxa**2 + qya**2).clamp_min(1e-12)
    kx_theta = k_theta * qxa / q_norm
    ky_theta = k_theta * qya / q_norm
    phase = -torch.pi * slice_thickness / wavelength * (k_theta**2 - 2*kx_theta[None] * torch.tan(theta_x[:, None, None]) - 2*ky_theta[None] * torch.tan(theta_y[:, None, None]))
    return torch.fft.fftshift(torch.exp(1j * phase), dim=(-2, -1))


def adaptive_propagator_k_grids(k_theta, dy, dx, device):
    """kx, ky, k^2 defined exactly as in build_adaptive_propagator, but returned in FFT (un-shifted) order."""
    qy = torch.fft.fftshift(torch.fft.fftfreq(dy, device=device))
    qx = torch.fft.fftshift(torch.fft.fftfreq(dx, device=device))
    qya, qxa = torch.meshgrid(qy, qx, indexing='ij')
    q_norm = torch.sqrt(qxa**2 + qya**2).clamp_min(1e-12)
    kx_theta = torch.fft.fftshift(k_theta * qxa / q_norm, dim=(-2, -1))
    ky_theta = torch.fft.fftshift(k_theta * qya / q_norm, dim=(-2, -1))
    k_square = torch.fft.fftshift(k_theta**2, dim=(-2, -1))
    return kx_theta, ky_theta, k_square


def gaussian_smooth_maps(maps, sigma):
    """Separable Gaussian smoothing of a (C, sy, sx) stack, replicate padding. sigma in scan pixels, 0 = off."""
    if sigma <= 0:
        return maps
    rad = max(1, int(np.ceil(3.0 * sigma)))
    x = torch.arange(-rad, rad + 1, device=maps.device, dtype=maps.dtype)
    kernel = torch.exp(-0.5 * (x / sigma)**2)
    kernel = kernel / kernel.sum()
    n_c = maps.shape[0]
    m = maps.unsqueeze(0)
    m = F.pad(m, (rad, rad, 0, 0), mode='replicate')
    m = F.conv2d(m, kernel.view(1, 1, 1, -1).repeat(n_c, 1, 1, 1), groups=n_c)
    m = F.pad(m, (0, 0, rad, rad), mode='replicate')
    m = F.conv2d(m, kernel.view(1, 1, -1, 1).repeat(n_c, 1, 1, 1), groups=n_c)
    return m[0]


def amplitude_tangent_jacobians(Prb_ms, object_patches, psi_fft, amplitudes, calculated_amplitudes, propagators_block, detector_mask, i_dphase, D_init, e_A=1e-6, blur_otf=None):
    """Forward-mode (tangent) Jacobians dA/dp of the calculated amplitude, for several parameters p_j at once.

    Multislice model: Prb_{n+1} = F^-1[ P * F[Prb_n * O_n] ],  Psi = F[Prb_{N-1} * O_{N-1}],  A = sqrt(sum_states |Psi|^2).
    For every parameter j a tangent D_n = dPrb_n/dp_j is propagated slice by slice:
        D_{n+1} = F^-1[ P * F[D_n * O_n]  +  i*(dphase/dp_j) * P * F[Prb_n * O_n] ]
        dPsi    = F[ D_{N-1} * O_{N-1} ]
        dA/dp_j = sum_states Re( conj(Psi) * dPsi ) / A
    Prb_ms[n]  : (M,S,B,dy,dx) probe entering slice n, for all object states M and probe states S.
    object_patches: (n_slice,M,1,B,dy,dx) object patches, object_patches[n] broadcasts against Prb_ms[n].
    i_dphase[j]: i*d(phase of P)/dp_j (B,dy,dx) for propagator parameters (tilt, thickness), None otherwise.
    D_init[j]  : D_0 = dPrb_0/dp_j (M,S,B,dy,dx) for probe-side parameters (scan position), None otherwise.
    blur_otf   : OTF of the effective CBED blur (build_cbed_blur_otf), None = off; with blur A = sqrt(K * sum_states |Psi|^2)
                 (calculated_amplitudes must be the blurred amplitude) and dA/dp_j = K * sum_states Re( conj(Psi) * dPsi ) / A.
    Returns residual r = (A_meas - A_calc) * mask and the list of J_j = dA/dp_j * mask, each (B,dy,dx).
    """
    with torch.no_grad():
        n_slice = object_patches.shape[0]
        n_par = len(i_dphase)
        mask = detector_mask.to(calculated_amplitudes.dtype)
        residual = (amplitudes - calculated_amplitudes) * mask

        P = propagators_block
        D = list(D_init)
        need_b = any(v is not None for v in i_dphase)
        for sr in range(n_slice - 1):
            patch_sr = object_patches[sr]
            if need_b:
                b_fft = fft2(Prb_ms[sr] * patch_sr, dim=(-2, -1)) * P        # = F[Prb_{sr+1}]
            for j in range(n_par):
                X = 0
                if i_dphase[j] is not None:
                    X = X + i_dphase[j] * b_fft
                if D[j] is not None:
                    X = X + P * fft2(D[j] * patch_sr, dim=(-2, -1))
                D[j] = ifft2(X, dim=(-2, -1))

        amp_floor = e_A * calculated_amplitudes.amax(dim=(-2, -1), keepdim=True)
        A_safe = torch.maximum(calculated_amplitudes, amp_floor).clamp_min(1e-30)
        patch_last = object_patches[-1]
        J = []
        for j in range(n_par):
            dpsi_fft = fftshift(fft2(D[j] * patch_last, dim=(-2, -1)), dim=(-2, -1))
            dI = sum_states((psi_fft.conj() * dpsi_fft).real)
            if blur_otf is not None:
                dI = cbed_blur(dI, blur_otf)
            J.append(dI / A_safe * mask)
        return residual, J


def solve_gn_2x2(g_a, g_b, H_aa, H_ab, H_bb, s, e_damp, step_max):
    """Damped 2x2 Gauss-Newton solve, element-wise over positions: step = s * (H + mu*I)^-1 g, |step| <= step_max.

    mu = e_damp * mean(trace(H)/2) is relative to the average information, so it does not depend on the data scale.
    """
    mu = e_damp * 0.5 * (H_aa + H_bb).mean()
    a = H_aa + mu
    d = H_bb + mu
    det = (a * d - H_ab**2).clamp_min(1e-6 * mu**2)
    step_a = s * (d * g_a - H_ab * g_b) / det
    step_b = s * (-H_ab * g_a + a * g_b) / det
    return step_a.clamp(-step_max, step_max), step_b.clamp(-step_max, step_max)


def accumulate_adaptive_propagator(tilt_g, tilt_H, tilt_c, thick_sum, theta_x_map, theta_y_map, thickness_param, pos_ids, Prb_ms, object_patches, psi_fft, amplitudes, calculated_amplitudes, propagators_block, k_theta, wavelength, detector_mask, dy, dx, device, fit_tilt=True, fit_thickness=True, e_A=1e-6, blur_otf=None):
    """Accumulate Gauss-Newton statistics of the tilt / thickness update (nothing is updated here).

    Per block it stores
      tilt_g[pos]  = [<r,J_x>, <r,J_y>]                 (N_pos, 2)
      tilt_H[pos]  = [<J_x,J_x>, <J_x,J_y>, <J_y,J_y>]  (N_pos, 3)
      tilt_c[pos]  = [<J_x,J_z>, <J_y,J_z>]             (N_pos, 2)  tilt-thickness cross terms, only if both are fitted
      thick_sum   += [<r,J_z>, <J_z,J_z>, <r,r>]        (3,) float32, summed over all blocks of the iteration
    with r = A_meas - A_calc and <.,.> the sum over detector pixels.
    d(phase)/d(parameter) with phase = -pi*dz/lam * (k^2 - 2*kx*tan(tx) - 2*ky*tan(ty)):
      d/dtx = 2*pi*dz/lam * kx / cos^2(tx),  d/dty = 2*pi*dz/lam * ky / cos^2(ty),  d/ddz = -pi/lam * (k^2 - 2*kx*tan(tx) - 2*ky*tan(ty))
    """
    with torch.no_grad():
        n_slice = object_patches.shape[0]
        if n_slice < 2:
            return
        pos_ids = pos_ids.long()
        theta_x = theta_x_map.reshape(-1)[pos_ids]
        theta_y = theta_y_map.reshape(-1)[pos_ids]

        kx_theta, ky_theta, k_square = adaptive_propagator_k_grids(k_theta, dy, dx, device)
        tan_x = torch.tan(theta_x)[:, None, None]
        tan_y = torch.tan(theta_y)[:, None, None]
        cos_x = torch.cos(theta_x)[:, None, None]
        cos_y = torch.cos(theta_y)[:, None, None]
        pref = torch.pi * thickness_param / wavelength

        i_dphase = []   # order: [tx, ty] (if fit_tilt), then [dz] (if fit_thickness)
        if fit_tilt:
            i_dphase.append(1j * 2 * pref * kx_theta[None] / cos_x**2)
            i_dphase.append(1j * 2 * pref * ky_theta[None] / cos_y**2)
        if fit_thickness:
            i_dphase.append(-1j * torch.pi / wavelength * (k_square[None] - 2 * kx_theta[None] * tan_x - 2 * ky_theta[None] * tan_y))

        residual, J = amplitude_tangent_jacobians(Prb_ms, object_patches, psi_fft, amplitudes, calculated_amplitudes, propagators_block, detector_mask, i_dphase, [None] * len(i_dphase), e_A, blur_otf)

        thick_sum[2] += (residual * residual).sum()
        if fit_tilt:
            tilt_g[pos_ids, 0] = (residual * J[0]).sum(dim=(-2, -1))
            tilt_g[pos_ids, 1] = (residual * J[1]).sum(dim=(-2, -1))
            tilt_H[pos_ids, 0] = (J[0] * J[0]).sum(dim=(-2, -1))
            tilt_H[pos_ids, 1] = (J[0] * J[1]).sum(dim=(-2, -1))
            tilt_H[pos_ids, 2] = (J[1] * J[1]).sum(dim=(-2, -1))
        if fit_thickness:
            thick_sum[0] += (residual * J[-1]).sum()
            thick_sum[1] += (J[-1] * J[-1]).sum()
        if fit_tilt and fit_thickness:
            tilt_c[pos_ids, 0] = (J[0] * J[-1]).sum(dim=(-2, -1))
            tilt_c[pos_ids, 1] = (J[1] * J[-1]).sum(dim=(-2, -1))


def update_adaptive_propagator_gn(theta_x_map, theta_y_map, thickness_param, tilt_g, tilt_H, tilt_c, thick_sum, s_apc_theta=0.3, s_apc_thickness=0.3, e_theta=0.1, smooth_sigma=1.0, theta_step_max=1e-3, theta_abs_max=0.05, thickness_step_max_rel=0.05, thickness_min=1e-3, zero_mean_step=False):
    """Gauss-Newton update of the tilt maps and the slice thickness, called once per iteration after all blocks.

    thickness: step = s_apc_thickness * sum<r,Jz> / sum<Jz,Jz>, limited to thickness_step_max_rel per iteration.
    tilt: normal equations g, H are Gaussian-smoothed over the scan (smooth_sigma pixels), then solved per position (solve_gn_2x2).

    Returns the relative Newton decrement (convergence monitor): the decrease of the data misfit <r,r>/2 that the FULL update
    proposed here (s = 1, no step limit) is predicted to give, divided by <r,r>/2:
        2 * (g.d - d.H.d / 2) / <r,r>,   d = (d_thickness, d_tilt per position)
    g and H are the joint data statistics (per-position tilt blocks, thickness, and their cross terms tilt_c);
    d_tilt comes from the smoothed normal equations. It is dimensionless, <= 1, and goes to ~0 when the parameters have nothing left to gain.
    """
    with torch.no_grad():
        sy, sx = theta_x_map.shape
        lin = 0.0
        quad = 0.0
        full_dz = 0.0

        if s_apc_thickness > 0 and thick_sum[1].item() > 0:
            full_dz = (thick_sum[0] / thick_sum[1]).item()
            lin += thick_sum[0].item() * full_dz
            quad += thick_sum[1].item() * full_dz**2
            step_thick = s_apc_thickness * full_dz
            lim = thickness_step_max_rel * thickness_param.item()
            step_thick = max(-lim, min(lim, step_thick))
            thickness_param.add_(step_thick).clamp_(min=thickness_min)

        if s_apc_theta > 0 and tilt_H.abs().sum().item() > 0:
            maps = torch.cat([tilt_g, tilt_H], dim=1).t().reshape(5, sy, sx)
            maps = gaussian_smooth_maps(maps, smooth_sigma)
            full_tx, full_ty = solve_gn_2x2(maps[0], maps[1], maps[2], maps[3], maps[4], 1.0, e_theta, float('inf'))
            full_tx, full_ty = full_tx.reshape(-1), full_ty.reshape(-1)
            lin += (tilt_g[:, 0] * full_tx + tilt_g[:, 1] * full_ty).sum().item()
            quad += (tilt_H[:, 0] * full_tx**2 + 2 * tilt_H[:, 1] * full_tx * full_ty + tilt_H[:, 2] * full_ty**2).sum().item()
            quad += 2 * full_dz * (tilt_c[:, 0] * full_tx + tilt_c[:, 1] * full_ty).sum().item()

            step_tx, step_ty = solve_gn_2x2(maps[0], maps[1], maps[2], maps[3], maps[4], s_apc_theta, e_theta, theta_step_max)
            if zero_mean_step:
                step_tx = step_tx - step_tx.mean()
                step_ty = step_ty - step_ty.mean()
            theta_x_map.add_(step_tx).clamp_(-theta_abs_max, theta_abs_max)
            theta_y_map.add_(step_ty).clamp_(-theta_abs_max, theta_abs_max)

        newton_decrement = 0.0
        if thick_sum[2].item() > 0:
            newton_decrement = 2 * (lin - 0.5 * quad) / thick_sum[2].item()
        return newton_decrement


def subpixel_ramp(pos_y, pos_x, dy, dx, device):
    """Fourier phase ramp exp(-2*pi*i*(qy*fy + qx*fx)) (B,dy,dx) for the fractional part (fy,fx) of the scan positions.

    The object patch is cut at floor(position); the remaining sub-pixel offset is applied to the probe,
    P(k) -> P(k - f), because psi(k) = P(k - p) O(k) is the same wave in the object frame (intensities are identical).
    """
    fy = (pos_y - torch.floor(pos_y)).to(torch.float32)
    fx = (pos_x - torch.floor(pos_x)).to(torch.float32)
    qy = fftfreq(dy, device=device)[None, :, None]
    qx = fftfreq(dx, device=device)[None, None, :]
    return torch.exp(-2j * torch.pi * (qy * fy[:, None, None] + qx * fx[:, None, None]))


def subpixel_shift_probe(probe, ramp, b_size):
    """probe (S,dy,dx) -> per-position sub-pixel shifted probe (S,B,dy,dx). ramp=None: no shift (plain view)."""
    if ramp is None:
        return probe.unsqueeze(1).expand(-1, b_size, -1, -1)
    return ifft2(fft2(probe, dim=(1, 2)).unsqueeze(1) * ramp.unsqueeze(0), dim=(2, 3))


def subpixel_unshift_sum(g, ramp):
    """Adjoint of subpixel_shift_probe followed by the sum over positions: (S,B,dy,dx) -> (S,dy,dx). ramp=None: plain sum."""
    if ramp is None:
        return g.sum(dim=1)
    return ifft2((fft2(g, dim=(2, 3)) * ramp.conj().unsqueeze(0)).sum(dim=1), dim=(1, 2))


def subpixel_shift(p, ramp):
    """Per-position sub-pixel shift of per-position fields p (...,B,dy,dx) (probe frame -> object frame). ramp=None: no shift."""
    if ramp is None:
        return p
    return ifft2(fft2(p, dim=(-2, -1)) * ramp, dim=(-2, -1))


def subpixel_unshift(g, ramp):
    """Adjoint of subpixel_shift, per position, no sum: (...,B,dy,dx) object frame -> probe frame. ramp=None: no shift."""
    if ramp is None:
        return g
    return ifft2(fft2(g, dim=(-2, -1)) * ramp.conj(), dim=(-2, -1))


def sum_states(x):
    """Incoherent sum over all leading state dims (object states M, probe states S): (...,B,dy,dx) -> (B,dy,dx)."""
    return x.reshape(-1, *x.shape[-3:]).sum(dim=0)


def build_block_probe(proben, ramp, b_size, occupancy_sqrt=None, opr_variation=None):
    """Entrance probe of a block of positions for every (object state, probe state) pair: (S,dy,dx) -> (M,S,B,dy,dx).

    opr_variation : (B,dy,dx) OPR variation of the dominant probe state in the probe frame (added to state 0), None = off.
    occupancy_sqrt: (M,) square roots of the object state occupancies, None = single object state (M = 1).
    The factor sqrt(w_l) is carried by the wave, so I = sum over all leading dims of |Psi|^2 = sum_l w_l sum_k |Psi_lk|^2,
    and all gradients of the object states, probe states, positions and propagator parameters contain w_l automatically.
    """
    probe_b = subpixel_shift_probe(proben, ramp, b_size)
    if opr_variation is not None:
        probe_b = torch.cat([(probe_b[0] + subpixel_shift(opr_variation, ramp)).unsqueeze(0), probe_b[1:]], dim=0)
    probe_b = probe_b.unsqueeze(0)
    if occupancy_sqrt is not None:
        probe_b = occupancy_sqrt.view(-1, 1, 1, 1, 1) * probe_b
    return probe_b


def orthonormalize_modes(modes, weights=None):
    """Gram-Schmidt orthonormalization of the modes (K,dy,dx) (QR with a positive real diagonal of R).

    weights (N,K): if given, transformed so that weights @ modes is unchanged (weights @ R^T), else left alone.
    """
    K = modes.shape[0]
    Q, R = torch.linalg.qr(modes.reshape(K, -1).T)
    d = torch.diagonal(R)
    ph = torch.where(d.abs() > 0, d / d.abs().clamp_min(1e-30), torch.ones_like(d))
    Q = Q * ph[None, :]
    R = ph.conj()[:, None] * R
    modes = Q.T.reshape(modes.shape)
    if weights is not None:
        weights = weights @ R.T
    return modes, weights


def project_out_probe(modes, probe0):
    """Remove the component along the shared dominant probe P0 from the modes (K,dy,dx).

    A variation along P0 itself is a per-position complex scaling of P0. Its phase does not change the intensity
    (the phase of every probe state at every position is free), so the weights along P0 would drift as random phases,
    and folding their mean into P0 would shrink P0. The OPR modes are therefore kept orthogonal to P0, and the
    observable part, a real scaling (beam intensity variation), is carried by the separate real OPR scale a_j.
    """
    p = probe0.reshape(-1)
    p = p / p.norm().clamp_min(1e-30)
    U = modes.reshape(modes.shape[0], -1)
    return (U - (U @ p.conj())[:, None] * p[None, :]).reshape(modes.shape)


def initialize_opr_modes(probe0, n_opr_mode, N_pos):
    """Initial OPR modes (K,dy,dx) and weights (N_pos,K) of the dominant probe state.

    The modes start as Hermite-like modulations of the probe, x^m y^n * P0 in the order of the probe mixstates
    (linear, quadratic, ...; P0 itself is left out, see project_out_probe), orthogonal to P0 and orthonormalized;
    the weights and the real scales start at zero (no variation),
    so the first OPR iteration only fits the weights, and the modes follow from the second one (power iteration).
    """
    dy, dx = probe0.shape
    device = probe0.device
    intensity = probe0.abs().pow(2)
    yy = torch.arange(dy, device=device, dtype=torch.float32) - dy / 2
    xx = torch.arange(dx, device=device, dtype=torch.float32) - dx / 2
    Y, X = torch.meshgrid(yy, xx, indexing='ij')
    rr = torch.sqrt(X**2 + Y**2)
    order = torch.argsort(rr.flatten())
    cum_energy = torch.cumsum(intensity.flatten()[order], dim=0)
    w = rr.flatten()[order][cum_energy >= 0.9 * cum_energy[-1]][0].clamp_min(1.0)
    h_list = [[0,0],[0,1],[1,0],[2,0],[1,1],
              [0,2],[0,3],[1,2],[2,1],[3,0],
              [4,0],[3,1],[2,2],[1,3],[0,4],
              [1,4],[2,3],[3,2],[4,1],[4,2],
              [3,3],[2,4],[3,4],[4,3],[4,4]]
    h_list = h_list[1:]
    if n_opr_mode > len(h_list):
        raise ValueError(f'n_opr_mode must not exceed {len(h_list)}')
    modes = torch.stack([(X / w)**m * (Y / w)**n * probe0 for m, n in h_list[:n_opr_mode]], dim=0).to(torch.complex64)
    modes, _ = orthonormalize_modes(project_out_probe(modes, probe0))
    weights = torch.zeros((N_pos, n_opr_mode), dtype=torch.complex64, device=device)
    scale = torch.zeros(N_pos, dtype=torch.float32, device=device)
    return modes, weights, scale


def opr_block_variation(opr_modes, opr_weights, opr_scale, pos_ids, probe0):
    """OPR variation of the dominant probe state for a block of positions (B,dy,dx): a_j P0 + sum_k c_jk U_k."""
    K, dy, dx = opr_modes.shape
    variation = (opr_weights[pos_ids] @ opr_modes.reshape(K, -1)).reshape(-1, dy, dx)
    return variation + opr_scale[pos_ids].view(-1, 1, 1) * probe0


def opr_update(opr_modes, opr_weights, opr_scale, pos_ids, rho, s_opr, probe0):
    """Orthogonal probe relaxation update for one block (Odstrcil et al., Opt. Express 24, 8360 (2016); J. Synchrotron Rad. 25, 9 (2018)).

    The dominant probe state at position j is P_j = (1 + a_j) P_0 + sum_k c_jk U_k: the shared probe P_0 plus a variation
    restricted to K orthonormal modes U_k orthogonal to P_0 (a rank-K approximation of the stack of all per-position
    probes, OPR), and a real scale a_j of P_0 (variable intensity).
    rho (B,dy,dx): per-position update of the dominant probe state in the probe frame. Its block mean is the shared update
    (done by the engine), so the deviations R_j = rho_j - <rho> are what the modes have to explain. Vectorized over modes and positions:
      modes  : U <- orth( U + s_opr * (C^H C + mu)^-1 C^H R )          one damped step of the power (subspace) iteration
      weights: c_j <- (1 - s_opr) c_j + s_opr * (c_j U_old + R_j) U^H   least-squares projection of the target variation
      scales : a_j <- a_j + s_opr * Re<P_0, R_j> / ||P_0||^2               the observable (real) part of R_j along P_0
    mu = B * mean(|c|^2) over ALL positions keeps the modes from jumping to the residual of a single block.
    probe0 (dy,dx): shared dominant probe P0, the modes are kept orthogonal to it (project_out_probe).
    Returns the updated (opr_modes, opr_weights, opr_scale).
    """
    K, dy, dx = opr_modes.shape
    b_size = rho.shape[0]
    R = (rho - rho.mean(dim=0, keepdim=True)).reshape(b_size, -1)
    U = opr_modes.reshape(K, -1)
    c = opr_weights[pos_ids]
    T = c @ U + R

    G = c.conj().T @ c
    mu = b_size * opr_weights.abs().pow(2).mean() + 1e-30
    dU = torch.linalg.solve(G + mu * torch.eye(K, dtype=G.dtype, device=G.device), c.conj().T @ R)
    U_new, _ = orthonormalize_modes(project_out_probe((U + s_opr * dU).reshape(K, dy, dx), probe0))

    opr_weights = opr_weights.clone()
    opr_weights[pos_ids] = (1 - s_opr) * c + s_opr * (T @ U_new.reshape(K, -1).conj().T)

    p = probe0.reshape(-1)
    opr_scale = opr_scale.clone()
    opr_scale[pos_ids] += s_opr * (R @ p.conj()).real / p.abs().pow(2).sum().clamp_min(1e-30)
    return U_new, opr_weights, opr_scale


def opr_finalize(opr_modes, opr_weights, opr_scale, proben, sy, sx, smooth_sigma=0):
    """End of an OPR iteration: smooth the weights and scales over the scan, move their means into the shared probe P_0,
    keep the modes orthogonal to the new P_0, and rotate them to the principal components of the variation (SVD),
    sorted by their energy. The total probe of every position is unchanged except for the smoothing and second-order
    terms. Returns (opr_modes, opr_weights, opr_scale, proben).
    """
    K, dy, dx = opr_modes.shape
    if smooth_sigma > 0:
        maps = torch.cat([opr_weights.real, opr_weights.imag, opr_scale[:, None]], dim=1).T.reshape(2 * K + 1, sy, sx)
        maps = gaussian_smooth_maps(maps, smooth_sigma).reshape(2 * K + 1, -1).T
        opr_weights = torch.complex(maps[:, :K], maps[:, K:2 * K])
        opr_scale = maps[:, 2 * K].contiguous()

    proben = proben.clone()
    scale_mean = opr_scale.mean()
    proben[0] *= 1 + scale_mean
    opr_scale = (1 + opr_scale) / (1 + scale_mean) - 1
    weights_mean = opr_weights.mean(dim=0)
    proben[0] += (weights_mean @ opr_modes.reshape(K, -1)).reshape(dy, dx)
    opr_weights = opr_weights - weights_mean
    opr_modes, opr_weights = orthonormalize_modes(project_out_probe(opr_modes, proben[0]), opr_weights)

    _, S, Wh = torch.linalg.svd(opr_weights, full_matrices=False)
    opr_weights = opr_weights @ Wh.conj().T
    opr_modes = (Wh @ opr_modes.reshape(K, -1)).reshape(K, dy, dx)
    return opr_modes, opr_weights, opr_scale, proben


def collect_opr_parameters(opr_modes, opr_weights, opr_scale, proben, sy, sx, n_opr_mode, s_opr, opr_start_iteration, opr_smooth_sigma):
    """OPR results for saving / plotting (None if OPR was off or never started).

    'opr_modes' (K,dy,dx) orthonormal and orthogonal to proben[0], 'opr_weights' (sy,sx,K), 'opr_scale' (sy,sx) real:
    dominant probe state at scan position (iy,ix) is (1 + opr_scale[iy,ix]) * proben[0] + sum_k opr_weights[iy,ix,k] * opr_modes[k].
    'opr_relative_variation' (K,): rms over the scan of |c_k| / ||P_0||, the relative probe variation carried by every mode.
    """
    if opr_modes is None:
        return None
    probe_norm = proben[0].abs().pow(2).sum().sqrt().clamp_min(1e-30)
    relative_variation = (opr_weights.abs().pow(2).mean(dim=0).sqrt() / probe_norm).cpu().numpy()

    print_and_log(f'')
    print_and_log(f'####################### OPR results ######################')
    for k in range(n_opr_mode):
        print_and_log(f'    OPR mode {k+1}: relative probe variation (rms) = {relative_variation[k]*100:.3f} %')
    print_and_log(f'    OPR scale (probe intensity variation): rms = {opr_scale.pow(2).mean().sqrt().item()*100:.3f} %')

    return {
        'opr_modes': opr_modes.cpu().numpy(),
        'opr_weights': opr_weights.cpu().numpy().reshape(sy, sx, n_opr_mode),
        'opr_scale': opr_scale.cpu().numpy().reshape(sy, sx),
        'opr_relative_variation': relative_variation,
        'mean_probe': proben[0].cpu().numpy(),
        'n_opr_mode': n_opr_mode,
        's_opr': s_opr,
        'opr_start_iteration': opr_start_iteration,
        'opr_smooth_sigma': opr_smooth_sigma,
    }


def accumulate_position(pos_g, pos_H, pos_ids, Prb_ms, object_patches, psi_fft, amplitudes, calculated_amplitudes, propagators_block, detector_mask, dy, dx, device, e_A=1e-6, blur_otf=None):
    """Accumulate Gauss-Newton statistics of the scan-position update (nothing is updated here).

    The tangent starts at the sub-pixel shifted probe, D_0 = dPrb_0/d(position) = F^-1[ -2*pi*i*q * F[Prb_0] ],
    and is propagated through ALL slices (amplitude_tangent_jacobians), so every state and every slice is included.
    pos_g[pos] = [<r,J_y>, <r,J_x>] (N_pos, 2),  pos_H[pos] = [<J_y,J_y>, <J_y,J_x>, <J_x,J_x>] (N_pos, 3).
    Requires the sub-pixel shifted probe, i.e. Prb_ms[0] must have been built with subpixel_shift_probe and a ramp.
    """
    with torch.no_grad():
        pos_ids = pos_ids.long()
        qy = fftfreq(dy, device=device)[:, None]
        qx = fftfreq(dx, device=device)[None, :]
        probe_fft = fft2(Prb_ms[0], dim=(-2, -1))
        D_init = [ifft2(-2j * torch.pi * qy * probe_fft, dim=(-2, -1)), ifft2(-2j * torch.pi * qx * probe_fft, dim=(-2, -1))]

        residual, J = amplitude_tangent_jacobians(Prb_ms, object_patches, psi_fft, amplitudes, calculated_amplitudes, propagators_block, detector_mask, [None, None], D_init, e_A, blur_otf)

        pos_g[pos_ids, 0] = (residual * J[0]).sum(dim=(-2, -1))
        pos_g[pos_ids, 1] = (residual * J[1]).sum(dim=(-2, -1))
        pos_H[pos_ids, 0] = (J[0] * J[0]).sum(dim=(-2, -1))
        pos_H[pos_ids, 1] = (J[0] * J[1]).sum(dim=(-2, -1))
        pos_H[pos_ids, 2] = (J[1] * J[1]).sum(dim=(-2, -1))


def update_scan_positions_gn(posset_blocks, pos_g, pos_H, Oy, Ox, dy, dx, s_position_correction, e_pos=0.1, pos_step_max=0.3, remove_mean=True):
    """Gauss-Newton update of the scan positions, called once per iteration after all blocks (in-place on posset_blocks).

    step = s_position_correction * (H + mu*I)^-1 g per position (solve_gn_2x2), |step| <= pos_step_max pixels.
    remove_mean: a common shift of all positions cannot be observed (the object follows it), so the mean step is removed.
    Returns the sum over positions of |step| (pixels).
    """
    with torch.no_grad():
        if pos_H.abs().sum().item() == 0:
            return 0.0
        step_y, step_x = solve_gn_2x2(pos_g[:, 0], pos_g[:, 1], pos_H[:, 0], pos_H[:, 1], pos_H[:, 2], s_position_correction, e_pos, pos_step_max)
        if remove_mean:
            step_y = step_y - step_y.mean()
            step_x = step_x - step_x.mean()
        for pos_block in posset_blocks:
            ids = pos_block[:, 4].long()
            pos_block[:, 2] += step_y[ids]
            pos_block[:, 3] += step_x[ids]
            pos_block[:, 2].clamp_(0, Oy - 1 - dy)
            pos_block[:, 3].clamp_(0, Ox - 1 - dx)
        return torch.sqrt(step_y**2 + step_x**2).sum()


def poisson_adaptive_cap(data_sqrt, detector_mask, chunk=4096):
    """Cap of the Poisson update factor for every detector pixel, C(r) = <n^2> / <n>^2 (dy, dx), ring averages around the PACBED centre.

    data_sqrt: (N_pos, dy, dx) square root of the data; detector_mask: (dy, dx), pixels with 0 are left out of the averages.
    For Poisson counts of mean lambda <n^2>/<n>^2 = 1 + 1/lambda, about twice the lowest cap without bias,
    (1/lambda - 1)/2; the ratio does not depend on the scale of the data. Rings without electrons get the largest cap
    of the others.
    """
    m = (detector_mask > 0).to(data_sqrt.dtype)
    m1 = sum(b.pow(2).sum(dim=0) for b in data_sqrt.split(chunk)) / data_sqrt.shape[0] * m
    m2 = sum(b.pow(4).sum(dim=0) for b in data_sqrt.split(chunk)) / data_sqrt.shape[0] * m
    dy, dx = m1.shape
    y = torch.arange(dy, device=m1.device, dtype=m1.dtype)[:, None]
    x = torch.arange(dx, device=m1.device, dtype=m1.dtype)[None, :]
    cy, cx = (m1 * y).sum() / m1.sum(), (m1 * x).sum() / m1.sum()
    ring = ((y - cy)**2 + (x - cx)**2).sqrt().round().long()
    n_r = torch.bincount(ring.ravel(), weights=m.ravel()).clamp_min(1)
    m1_r = torch.bincount(ring.ravel(), weights=m1.ravel()) / n_r
    m2_r = torch.bincount(ring.ravel(), weights=m2.ravel()) / n_r
    cap = torch.where(m1_r > 0, m2_r / m1_r.clamp_min(1e-30)**2, torch.zeros_like(m1_r))
    cap = torch.where(m1_r > 0, cap, cap.max())
    return cap[ring].to(data_sqrt.dtype)


def build_cbed_blur_otf(dy, dx, sigma2, gamma, device):
    """Transfer function (OTF) of the effective CBED blur kernel and its derivatives, in rfft2 layout (dy, dx//2+1).

    The kernel is a Gaussian (std sigma) convolved with a 2D Lorentzian (Cauchy) K_L(r) = gamma / (2*pi*(r^2 + gamma^2)^(3/2)),
    whose OTFs are closed forms:  OTF(q) = exp(-2*pi^2*sigma^2*q^2) * exp(-2*pi*gamma*|q|),  q in cycles per detector pixel.
    The kernel is normalized (OTF(0) = 1, total intensity kept), symmetric, and the long Lorentzian tails are not truncated.
    sigma2 = sigma^2 (pixels^2) and gamma (pixels) are 0-d tensors; sigma2 is used as parameter since dOTF/dsigma vanishes at sigma = 0.
    Returns OTF, dOTF/dsigma2, dOTF/dgamma.
    """
    qy = torch.fft.fftfreq(dy, device=device)[:, None]
    qx = torch.fft.rfftfreq(dx, device=device)[None, :]
    q2 = qy**2 + qx**2
    q = q2.sqrt()
    otf = torch.exp(-2 * torch.pi**2 * sigma2 * q2 - 2 * torch.pi * gamma * q)
    return otf, -2 * torch.pi**2 * q2 * otf, -2 * torch.pi * q * otf


def cbed_blur(I, otf):
    """Periodic convolution of detector images I (..., dy, dx) with the blur kernel of transfer function otf (build_cbed_blur_otf).

    The kernel is symmetric, so the operation is its own adjoint (used for the back-propagated residual as well).
    """
    return torch.fft.irfft2(torch.fft.rfft2(I, dim=(-2, -1)) * otf, s=I.shape[-2:], dim=(-2, -1))


def blurred_amplitude(I_c, otf, e_I=1e-6):
    """Blurred model amplitude A = sqrt(max(K * I_c, floor)) and the mask of the pixels above the floor.

    floor = e_I * max(K * I_c) per pattern, the float32 round-off level of the FFT convolution. Below it K * I_c is
    round-off (possibly negative), A_meas / A would be unbounded and the blurred residual would carry it into the bright
    pixels, so these pixels have zero derivative (mask False) and are left out of the back-propagated residual.
    """
    I_b = cbed_blur(I_c, otf)
    floor = e_I * I_b.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    return torch.maximum(I_b, floor).sqrt(), I_b > floor


def accumulate_cbed_blur(blur_sum, I_c, R, v, d_otfs, mask):
    """Accumulate Gauss-Newton (Fisher scoring) statistics of the blur kernel parameters for the noise model in use (nothing is updated here).

    mu = K * I_c is the blurred model intensity (I_c = sum_states |Psi|^2, unblurred), dmu/dp_j = dK/dp_j * I_c, p = (sigma^2, gamma).
    R: update factor of the noise model (chi_fft_R of the engine, before the blur adjoint), proportional to -dL/dmu;
    v: variance scale of the model, mask: detector mask times the pixels above the blur floor. With
        amplitude  R = sqrt(n/mu) - 1,                       v = mu
        anscombe   R = sqrt(n+3/8)/sqrt(mu+3/8) - 1,         v = mu + 3/8
        poisson    R = 0.5*(n/mu - 1) (not clipped: the clip of the engine biases the kernel low at low dose), v = mu
        gaussian   R = (n - mu)/(2*I_ref),                   v = I_ref
    the gradient and the Gauss-Newton (Fisher) matrix of every model are  g_j = sum R dmu_j,  H_jk = sum dmu_j dmu_k / (2 v)
    (for the amplitude model this is the least-squares fit of sqrt(mu) to sqrt(n), for poisson the Fisher scoring of the likelihood).
    blur_sum += [g_s, g_g, H_ss, H_sg, H_gg] (5,), summed over all blocks of the iteration.
    """
    with torch.no_grad():
        dmu = [cbed_blur(I_c, d_otf) * mask for d_otf in d_otfs]
        w = 1 / (2 * v.clamp_min(1e-30))
        blur_sum[0] += (R * dmu[0]).sum()
        blur_sum[1] += (R * dmu[1]).sum()
        blur_sum[2] += (dmu[0] * dmu[0] * w).sum()
        blur_sum[3] += (dmu[0] * dmu[1] * w).sum()
        blur_sum[4] += (dmu[1] * dmu[1] * w).sum()


def update_cbed_blur_gn(blur_par, blur_sum, fit_sigma, fit_gamma, s_cbed_blur, par_max, e_damp=0.1, step_max=0.5):
    """Levenberg-Marquardt update of the blur parameters blur_par = [sigma^2, gamma] (in place), once per iteration.

    step = s_cbed_blur * (H + e_damp*diag(H))^-1 g over the fitted parameters (the others are kept),
    |step| <= step_max (pixels^2 for sigma^2, pixels for gamma), parameters kept in [0, par_max]. A parameter at a bound whose
    step points outwards is kept as well and the other one is solved alone (the joint step would pull it off its optimum).
    """
    with torch.no_grad():
        free = torch.tensor([float(fit_sigma), float(fit_gamma)], dtype=blur_par.dtype, device=blur_par.device)
        for _ in range(2):
            g = blur_sum[:2] * free
            a = blur_sum[2] * (1 + e_damp) * free[0] + (1 - free[0])
            d = blur_sum[4] * (1 + e_damp) * free[1] + (1 - free[1])
            b = blur_sum[3] * free[0] * free[1]
            det = (a * d - b * b).clamp_min(1e-30)
            step = s_cbed_blur * torch.stack([(d * g[0] - b * g[1]) / det, (a * g[1] - b * g[0]) / det])
            free = free * ~(((blur_par <= 0) & (step < 0)) | ((blur_par >= par_max) & (step > 0)))
        blur_par += step.clamp(-step_max, step_max)
        blur_par.clamp_(min=torch.zeros_like(par_max), max=par_max)


def collect_cbed_blur_parameters(blur_par, blur_history, cbed_blur_model, s_cbed_blur, cbed_blur_start_iteration):
    """Final blur kernel parameters as a dict (None if the blur is off), and their log.

    'sigma' (Gaussian std.) and 'gamma' (Lorentzian width) in detector pixels, 'history' (iter_max, 2) of [sigma, gamma].
    FWHM of the parts: Gaussian 2*sqrt(2*ln2)*sigma, 2D Lorentzian 2*sqrt(2^(2/3)-1)*gamma.
    """
    if blur_par is None:
        return None
    sigma = float(blur_par[0].clamp_min(0).sqrt())
    gamma = float(blur_par[1])
    print_and_log(f'Fitted CBED Blur Kernel ({cbed_blur_model}): Gaussian sigma = {sigma:.4f} pixels (FWHM {2.3548 * sigma:.4f}), '
                  f'Lorentzian gamma = {gamma:.4f} pixels (FWHM {1.5328 * gamma:.4f})')
    return {
        'sigma': sigma,
        'gamma': gamma,
        'history': blur_history.cpu().numpy(),
        'cbed_blur_model': cbed_blur_model,
        's_cbed_blur': s_cbed_blur,
        'cbed_blur_start_iteration': cbed_blur_start_iteration,
    }


@torch.no_grad()
def LSQML_engine(iter_max, s_O, s_P,
                data_4D, Voltage, alpha, aperture_radius, 
                posset, proben0, objectn, slice_thickness, k_theta,
                device=None,
                n_block=None, 
                position_clustering=False, 
                plot_cluster = False,
                noise_model='amplitude',
                poisson_clip='adaptive',
                poisson_start_iteration=0,   # noise_model 'poisson': amplitude updates before this iteration, 0 = off
                detector_mask=None,
                e_f=1e-9, 
                e_g=1e-1, 
                e_LSQ=5e-1,
                probe_orthog_constr=False, 
                sorting_probe=True, 
                probe_fit=False,
                probe_support_mask=False,
                object_all_states=False,     # True: object update uses all probe states (incoherent sum) instead of state 0 only
                object_state_occupancy=None, # (n_object_state,) occupancies of the object states (objectn 4D), None = uniform
                object_state_start_iteration=None, # object states are kept identical (single-state model) before this iteration, then separated
                object_state_init_noise=1e-2,      # rad, random phase std. added to the object states beyond the first when they are separated
                object_state_coupling=0,           # 0-1, every iteration pulls the object states towards their occupancy-weighted mean, 0 = off
                s_apc_theta=0,               # step of the adaptive propagator tilt update, 0 = off
                s_apc_thickness=0,           # step of the adaptive propagator thickness update, 0 = off
                apc_start_iteration=None,
                s_position_correction=0,
                pc_start_iteration=None,
                pc_interval = 5,             # after pc_start_iteration the scan positions are updated once every pc_interval iterations
                subpixel_position=True,     # True: cut object patches at floor(position) and apply the sub-pixel part to the probe
                n_opr_mode=0,                # number of orthogonal probe relaxation (OPR) modes of the dominant probe state, 0 = off
                s_opr=0.5,                   # step of the OPR update
                opr_start_iteration=None,
                opr_smooth_sigma=0,          # scan pixels, Gaussian smoothing of the OPR weights over the scan, 0 = off
                s_cbed_blur=0,               # step of the effective CBED blur kernel update, 0 = off
                cbed_blur_model='gaussian',  # fitted kernel: 'gaussian', 'lorentzian' or 'voigt' (Gaussian convolved with Lorentzian)
                cbed_blur_sigma=0,           # detector pixels, Gaussian std. of the blur kernel (start value if fitted, else fixed), 0 = none
                cbed_blur_gamma=0,           # detector pixels, Lorentzian width of the blur kernel (start value if fitted, else fixed), 0 = none
                cbed_blur_start_iteration=None,
                POA=False,
                l2_fft_lambdaTikhonov=0, 
                l1_fft_softThreshold=0, 
                l0_fft_hardThreshold=0, 
                kz_regularization=0, 
                zblur_std=0,
                rh_positive_phase=False, 
                FFT_phase_offset=None,
                object_phase_update=False,   # True: the object phase is updated directly (O = A exp(i phi), chain rule) and kept unwrapped
                fft_constraint_domain='complex',   # 'complex': L2/L1/L0 Fourier constraints on the object, 'log': on log O = ln A + i*phi with the unwrapped phase (needs object_phase_update)
                random_seed=None,            # seed of the random block order and of the object state noise (torch.manual_seed), None = not fixed
                show_results=None,           # display mode of the figures of the engine (position clusters, error at interruption), None = mode of the run
                ):
    """Multislice mixed-state ptychography by the least-squares maximum-likelihood (LSQML) method.

    Block-wise updates of the object and probe with optimal (least-squares) step lengths, after Odstrcil et al. (2018).
    iter_max: iterations; s_O, s_P: object and probe step factors; data_4D (sy, sx, dy, dx); Voltage (kV);
    alpha (rad); aperture_radius (pixels); posset from initialize_iterPtycho_patch_position; proben0 (n_state, dy, dx);
    objectn (n_slice, Oy, Ox) or (n_object_state, n_slice, Oy, Ox) for a mixed-state object; slice_thickness (Å);
    k_theta from the probe initialization.
    Main options: noise_model ('amplitude', 'poisson', 'gaussian', 'anscombe'), detector_mask, regularization epsilons
    (e_f, e_g, e_LSQ), probe constraints (orthogonalization, sorting, aberration fit, support mask), mixed-state object
    (occupancy, start iteration, initial noise, coupling), adaptive propagator (tilt / thickness steps), position
    correction, orthogonal probe relaxation (n_opr_mode, s_opr), object constraints (POA, L2/L1/L0 Fourier, kz
    regularization, z blur, positive phase) and FFT_phase_offset (applied once to the final object). Parameters ending
    in _start_iteration default to 0.25*iter_max. The comments in the signature describe every option.
    poisson_clip limits the Poisson update factor 0.5*(I_m/I_c - 1): 'adaptive' caps every detector ring at a value from
    its mean counts (poisson_adaptive_cap); a number C caps it at C, unbiased for counts >~ 1/(2C) per pixel; True clips
    at sqrt(I_m/I_c), stable but biased low at counts << 1 per pixel; False = pure Poisson, least stable.
    poisson_start_iteration > 0 (noise_model 'poisson'): amplitude updates before this iteration, then the probe is scaled
    once to the total counts of the data and the Poisson updates start; the blur kernel is not fitted earlier. The error
    is the Poisson deviance in both stages.
    object_phase_update: the object update acts on the amplitude and the phase of O = A exp(i phi) (object_phase_step), the
    phase is accumulated without wrapping; the complex constraints are followed by sync_object_phase, the positive phase
    and POA constraints act on the unwrapped phase. fft_constraint_domain = 'log' applies the L2/L1/L0 Fourier
    constraints to log O = ln A + i*phi (unwrapped phi, log_object) instead of O (zero frequency kept); for a weak object
    log O ~ O - 1, so this is the complex-domain constraint extended to strong (> pi) phases.
    Effective CBED blur (all lateral blur from the source over the sample to the detector, as far as a convolution in the
    diffraction plane describes it): the model intensity is K * sum_states |Psi|^2 with K a Gaussian (cbed_blur_sigma)
    convolved with a 2D Lorentzian (cbed_blur_gamma), build_cbed_blur_otf; the residual is back-propagated through K
    (exact gradient for every noise model) and the position / propagator Jacobians include K. s_cbed_blur > 0 fits the parameters selected by
    cbed_blur_model by Gauss-Newton / Fisher scoring with the residual of the noise model in use (accumulate_cbed_blur,
    update_cbed_blur_gn).
    Returns object, probe, probe exit waves, error history, object and probe LSQ step histories, mean position shift
    history, corrected posset, CBED comparison, adaptive propagator parameters, OPR parameters, the unwrapped object
    phase (same shape as the object, None if object_phase_update is off) and the blur kernel parameters (None if off).
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    if random_seed is not None:
        torch.manual_seed(random_seed)

    sy, sx, dy, dx = data_4D.shape
    n_state = proben0.shape[0]
    if objectn.ndim == 3:
        objectn = objectn[None]
    n_object_state = objectn.shape[0]
    n_slice = objectn.shape[1]
    N_pos = sy * sx

    if n_block is None:
        n_block = sy

    n_block = min(n_block, N_pos)

    adaptive_propagator = s_apc_theta > 0 or s_apc_thickness > 0

    position_correction = s_position_correction > 0

    opr = n_opr_mode > 0

    # if s_position_correction > 0:
    #     subpixel_position = True

    if fft_constraint_domain not in ('complex', 'log'):
        raise ValueError("fft_constraint_domain must be 'complex' or 'log'")
    if fft_constraint_domain == 'log' and not object_phase_update:
        raise ValueError("fft_constraint_domain = 'log' needs object_phase_update = True (the wrapped phase has 2*pi jumps)")
    if cbed_blur_model not in ('gaussian', 'lorentzian', 'voigt'):
        raise ValueError("cbed_blur_model must be 'gaussian', 'lorentzian' or 'voigt'")
    if not (isinstance(poisson_clip, bool) or poisson_clip == 'adaptive' or (isinstance(poisson_clip, (int, float)) and poisson_clip > 0)):
        raise ValueError("poisson_clip must be True, False, 'adaptive' or a positive number (cap of the Poisson update factor)")
    cbed_blur_on = s_cbed_blur > 0 or cbed_blur_sigma > 0 or cbed_blur_gamma > 0
    if cbed_blur_start_iteration is None:
        cbed_blur_start_iteration = 0.25 * iter_max
    cbed_blur_start_iteration = int(np.ceil(cbed_blur_start_iteration))
    poisson_start_iteration = int(np.ceil(poisson_start_iteration)) if noise_model == 'poisson' else 0
    cbed_blur_start_iteration = max(cbed_blur_start_iteration, poisson_start_iteration)

    if pc_start_iteration is None:
        pc_start_iteration = 0.25 * iter_max
    if apc_start_iteration is None:
        apc_start_iteration = 0.25 * iter_max
    if opr_start_iteration is None:
        opr_start_iteration = 0.25 * iter_max

    pc_start_iteration = int(np.ceil(pc_start_iteration))
    opr_start_iteration = int(np.ceil(opr_start_iteration))
    if object_state_start_iteration is None:
        object_state_start_iteration = 0.25 * iter_max
    object_state_start_iteration = int(np.ceil(object_state_start_iteration))

    if object_state_occupancy is None:
        object_state_occupancy = np.ones(n_object_state)
    object_state_occupancy = np.asarray(object_state_occupancy, dtype=np.float32).ravel()
    object_state_occupancy = object_state_occupancy / object_state_occupancy.sum()

    if detector_mask is None:
        detector_mask = np.ones((dy, dx), dtype=np.float32)

    print_and_log(f'Initialized Slice Thickness: {slice_thickness} Å')
    print_and_log('')
    print_and_log(f'############### LSQML Iteration Parameters ###############')
    print_and_log(f"Device Using: {device}")
    print_and_log(f'Number of Iterations: {iter_max}')
    print_and_log(f'Step for Updating Object: {s_O}')
    print_and_log(f'Step for Updating Probe: {s_P}')
    print_and_log(f'Noise Model: {noise_model}')
    print_and_log(f'Random Seed: {random_seed}')
    if noise_model == 'poisson':
        print_and_log(f'Poisson Update Clipped: {poisson_clip}')
        if poisson_start_iteration > 0:
            print_and_log(f'Start for Poisson Update: {poisson_start_iteration}th iteration (amplitude update before)')
    print_and_log(f'Epsilon for Recipro Optim: {e_f}')
    print_and_log(f'Epsilon for Real Optim: {e_g}')
    print_and_log(f'Epsilon for LSQ: {e_LSQ}')
    # print_and_log(f'Object Update from All Probe States: {object_all_states}')
    print_and_log(f'')
    print_and_log(f'Probe Constraints:')
    print_and_log(f'    Number of Position Blocks: {n_block}')
    print_and_log(f'    Average Block Size: {N_pos / n_block:.2f} positions')
    print_and_log(f'    Spatial Position Clustering: {position_clustering}')
    print_and_log(f'    Probe Orthog Constraint: {probe_orthog_constr}')
    print_and_log(f'    Probe Support Mask: {probe_support_mask}')
    print_and_log(f'    Sorting Probe by Energy: {sorting_probe}')
    print_and_log(f'')
    print_and_log(f'Object Constraints:')
    print_and_log(f'    Phase Object Approximation (POA): {POA}')
    print_and_log(f'    Object Positive Phase: {rh_positive_phase}')
    print_and_log(f'    Object FFT LambdaTikhonov (L2): {l2_fft_lambdaTikhonov}')
    print_and_log(f'    Object FFT SoftThreshold (L1): {l1_fft_softThreshold}')
    print_and_log(f'    Object FFT HardThreshold (L0): {l0_fft_hardThreshold}')
    print_and_log(f'    Object FFT Constraint Domain: {fft_constraint_domain}')
    print_and_log(f'    Object kz Regularization: {kz_regularization}')
    print_and_log(f'    Object zblur Std: {zblur_std} Å')
    print_and_log(f'    Object FFT phase offset: {FFT_phase_offset}')
    print_and_log(f'    Direct Object Phase Update: {object_phase_update}')
    if n_object_state > 1:
        print_and_log(f'')
        print_and_log(f'Object Mixed States Activited:')
        print_and_log(f'    Object States: {n_object_state}')
        print_and_log(f'    Object State Occupancies: {np.round(object_state_occupancy, 4).tolist()}')
        print_and_log(f'    Start for Separating Object States: {object_state_start_iteration}th iteration')
        print_and_log(f'    Object State Phase Noise at Separation: {object_state_init_noise} rad')
        print_and_log(f'    Object State Coupling: {object_state_coupling}')
    if adaptive_propagator:
        print_and_log(f'')
        print_and_log(f'Adaptive Propagator Activited:')
        print_and_log(f'    Step for Adaptive Propagator Tilt: {s_apc_theta}')
        print_and_log(f'    Step for Adaptive Propagator Thickness: {s_apc_thickness}')
        print_and_log(f'    Start for Adaptive Propagator: {apc_start_iteration}th iteration')
    if position_correction:
        print_and_log(f'')
        print_and_log(f'Scan Position Correction Activited:')
        print_and_log(f'    Step for Position Correction: {s_position_correction}')
        print_and_log(f'    Start for Position Correction: {pc_start_iteration}th iteration')
        print_and_log(f'    Interval for Position Correction: every {pc_interval} iterations')
        print_and_log(f'    Sub-pixel Probe Shift: {subpixel_position}')
    if opr:
        print_and_log(f'')
        print_and_log(f'Orthogonal Probe Relaxation (OPR) Activited:')
        print_and_log(f'    Number of OPR Modes: {n_opr_mode}')
        print_and_log(f'    Step for OPR: {s_opr}')
        print_and_log(f'    Start for OPR: {opr_start_iteration}th iteration')
        print_and_log(f'    Smoothing Sigma of OPR Weights: {opr_smooth_sigma} scan pixels')
    if cbed_blur_on:
        print_and_log(f'')
        print_and_log(f'Effective CBED Blur Activited:')
        print_and_log(f'    Blur Kernel Model: {cbed_blur_model}')
        print_and_log(f'    Initial Gaussian Sigma: {cbed_blur_sigma} pixels')
        print_and_log(f'    Initial Lorentzian Gamma: {cbed_blur_gamma} pixels')
        print_and_log(f'    Step for Blur Kernel Update: {s_cbed_blur}')
        print_and_log(f'    Start for Blur Kernel Update: {cbed_blur_start_iteration}th iteration')



    wavelength = calculate_wavelength(Voltage)
    propagators = np.fft.fftshift(np.exp(-1j*2*np.pi/wavelength*0.5*slice_thickness*k_theta**2))

    data_4D[data_4D < 0] = 0
    data_4D_sqrt_GPU = torch.from_numpy(np.reshape(np.sqrt(data_4D, dtype=np.float32), (N_pos, dy, dx))).to(device)
    if noise_model == 'poisson' and poisson_clip == 'adaptive':
        poisson_cap = poisson_adaptive_cap(data_4D_sqrt_GPU, torch.from_numpy(np.asarray(detector_mask)).to(device))
        print_and_log(f'Adaptive Poisson Cap: {poisson_cap.min().item():.1f} (brightest ring) to {poisson_cap.max().item():.1f} (darkest ring)')
    proben_GPU = torch.from_numpy(proben0.astype(np.complex64)).to(device)
    object_GPU = torch.from_numpy(objectn.astype(np.complex64)).to(device)
    posset_GPU = torch.from_numpy(posset.astype(np.float32)).to(device)
    propagators_GPU = torch.from_numpy(propagators.astype(np.complex64)).to(device)

    occupancy_GPU = torch.from_numpy(object_state_occupancy).to(device)
    occupancy_sqrt = occupancy_GPU.sqrt() if n_object_state > 1 else None
    occupancy_5D = occupancy_GPU.view(-1, 1, 1, 1, 1)
    occupancy_sqrt_5D = occupancy_GPU.sqrt().view(-1, 1, 1, 1, 1)

    opr_modes_GPU = None             # initialized from the dominant probe state at opr_start_iteration
    opr_weights_GPU = None
    opr_scale_GPU = None

    if adaptive_propagator:
        theta_x_map = torch.zeros((sy, sx), dtype=torch.float32, device=device)
        theta_y_map = torch.zeros((sy, sx), dtype=torch.float32, device=device)
        thickness_param = torch.tensor(float(slice_thickness), dtype=torch.float32, device=device)
        k_theta_GPU = torch.as_tensor(k_theta, dtype=torch.float32, device=device)
        thickness_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        tilt_std_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        newton_decrement_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        prop_tilt_g = torch.zeros((sy * sx, 2), dtype=torch.float32, device=device)
        prop_tilt_H = torch.zeros((sy * sx, 3), dtype=torch.float32, device=device)
        prop_tilt_c = torch.zeros((sy * sx, 2), dtype=torch.float32, device=device)
        prop_thick_sum = torch.zeros(3, dtype=torch.float32, device=device)

    _, _, Oy, Ox = object_GPU.shape
    n_obj_2D = n_object_state * n_slice          # object states x slices, for the slice-wise 2D constraints
    object_phase_GPU = object_GPU.angle() if object_phase_update else None   # unwrapped object phase
    y_ind = torch.arange(dy, device=device, dtype=torch.int32)
    x_ind = torch.arange(dx, device=device, dtype=torch.int32)

    err = torch.zeros(iter_max, device=device)
    Prb_LSQ_step = torch.zeros((iter_max, n_state), device=device)
    Obj_LSQ_step = torch.zeros((iter_max, n_slice), device=device)
    pc_shift = torch.zeros(iter_max, device=device)

    pos_g = torch.zeros((N_pos, 2), dtype=torch.float32, device=device)
    pos_H = torch.zeros((N_pos, 3), dtype=torch.float32, device=device)

    if kz_regularization > 0:
        Wz = build_kz_filter(Oy, Ox, n_slice, kz_regularization, device)

    if zblur_std > 0:
        z_kernel = build_zblur_kernel(zblur_std, slice_thickness, device, object_GPU.dtype)

    detector_mask_GPU = torch.from_numpy(detector_mask).to(device=device, dtype=torch.float32)

    # effective CBED blur: A = sqrt(K * sum_states |Psi|^2), K a Gaussian convolved with a Lorentzian, parameters [sigma^2, gamma]
    blur_par = blur_otf = blur_d_otf = None
    if cbed_blur_on:
        fit_blur_sigma = cbed_blur_model in ('gaussian', 'voigt')
        fit_blur_gamma = cbed_blur_model in ('lorentzian', 'voigt')
        blur_par = torch.tensor([float(cbed_blur_sigma)**2, float(cbed_blur_gamma)], dtype=torch.float32, device=device)
        blur_par_max = torch.tensor([(min(dy, dx) / 8)**2, min(dy, dx) / 8], dtype=torch.float32, device=device)
        blur_sum = torch.zeros(5, dtype=torch.float32, device=device)
        blur_history = torch.zeros((iter_max, 2), dtype=torch.float32, device=device)
        blur_otf, *blur_d_otf = build_cbed_blur_otf(dy, dx, blur_par[0], blur_par[1], device)

    if probe_fit or probe_support_mask:
        basis, apeture_mask = build_pupil_phase_basis(dy, dx, alpha, aperture_radius, device)

    if position_clustering:
        spatial_blocks = scan_position_clustering(posset_GPU, n_block, device=device, plot_cluster=plot_cluster, show_results=show_results)


    start_time = time.time()
    print_and_log('')
    print_and_log(f'###################### LSQML Process #####################')
    print("\rLSQML progressing: {:^3.0f}%[{}->{}] ?iter/s ({:0>2}:{:0>2}:{:0>2}<??:??:??)".format(0, "*" * 0, "." * 10, 0, 0, 0), end="")

    for i in range(iter_max):
        time_i0 = time.time()
        err_u = 0
        err_d = 0

        fit_tilt = s_apc_theta > 0 and i >= apc_start_iteration
        fit_thickness = s_apc_thickness > 0 and i >= apc_start_iteration
        pc_active = s_position_correction > 0 and i >= pc_start_iteration and (i - pc_start_iteration) % pc_interval == 0
        fit_blur = s_cbed_blur > 0 and i >= cbed_blur_start_iteration
        if fit_blur:
            blur_sum.zero_()

        update_model = 'amplitude' if i < poisson_start_iteration else noise_model
        if i == poisson_start_iteration - 1:
            I_m_sum = I_c_sum = 0
        if i == poisson_start_iteration and i > 0:      # the amplitude updates leave the total intensity too low at low dose
            I_scale = (I_m_sum / I_c_sum).sqrt()
            proben_GPU = proben_GPU * I_scale
            if opr_weights_GPU is not None:
                opr_weights_GPU = opr_weights_GPU * I_scale

        if adaptive_propagator:
            prop_tilt_g.zero_()
            prop_tilt_H.zero_()
            prop_tilt_c.zero_()
            prop_thick_sum.zero_()

        if pc_active:
            pos_g.zero_()
            pos_H.zero_()


        if position_clustering:
            block_order = torch.randperm(n_block).tolist()
            posset_blocks = [spatial_blocks[j] for j in block_order]
        else:
            idx = torch.randperm(posset_GPU.shape[0], device=device)
            posset_shuffled = posset_GPU[idx]
            posset_blocks = list(torch.tensor_split(posset_shuffled, n_block, dim=0))

        if probe_orthog_constr:
            if opr_modes_GPU is not None and n_state > 1:      # OPR running: state 0 carries the OPR variation, orthogonalize states 1.. only
                proben_GPU[1:] = probe_orthogonalization(proben_GPU[1:], n_state - 1, device=device)
            else:
                proben_GPU = probe_orthogonalization(proben_GPU, n_state, device=device)

        if sorting_probe:
            proben_GPU = sort_probe_states(proben_GPU, keep_first=opr_modes_GPU is not None)

        opr_active = opr and i >= opr_start_iteration
        if opr_active and opr_modes_GPU is None:
            opr_modes_GPU, opr_weights_GPU, opr_scale_GPU = initialize_opr_modes(proben_GPU[0], n_opr_mode, N_pos)

        if i == 0 or (i + 1) % 10 == 0:
            gObj_d = torch.zeros((Oy, Ox), dtype=torch.complex64, device=device)

            for pos_block in posset_blocks:
                b_size = pos_block.shape[0]
                ind_y = (pos_block[:, 2][:, None, None] + y_ind[None, :, None]).to(dtype=torch.int32)
                ind_x = (pos_block[:, 3][:, None, None] + x_ind[None, None, :]).to(dtype=torch.int32)
                indice = ind_y * Ox + ind_x
                if object_all_states:
                    proben_i = proben_GPU.abs().pow(2).sum(dim=0).unsqueeze(0).expand(b_size, dy, dx).to(torch.complex64)
                else:
                    proben_i = proben_GPU[0].abs().pow(2).unsqueeze(0).expand(b_size, dy, dx).to(torch.complex64)
                gObj_d = gObj_d.ravel().index_add_(0, indice.ravel(), proben_i.ravel()).reshape((Oy, Ox))

            # illumination of object state l carries its occupancy w_l
            gObj_d_states = occupancy_GPU.view(-1, 1, 1) * gObj_d.unsqueeze(0)
            gObj_d_reg = (gObj_d_states**2 + (e_g * gObj_d_states.abs().amax(dim=(-2, -1), keepdim=True))**2).sqrt()

        for pos_block in posset_blocks:
            b_size = pos_block.shape[0]
            if b_size == 0:
                continue
            poss_1D = pos_block[:, 4].to(dtype=torch.int32)
            ind_y = (pos_block[:, 2][:, None, None] + y_ind[None, :, None]).to(dtype=torch.int32)
            ind_x = (pos_block[:, 3][:, None, None] + x_ind[None, None, :]).to(dtype=torch.int32)
            indice = ind_y * Ox + ind_x
            # (n_slice, M, 1, B, dy, dx): broadcasts against the waves (M, S, B, dy, dx) of all object / probe state pairs
            Illuminated_patches = object_GPU[:, :, ind_y, ind_x].transpose(0, 1).unsqueeze(2)
            amplitudes_patches = data_4D_sqrt_GPU[poss_1D]

            amplitudes_patches *= detector_mask_GPU

            if adaptive_propagator:
                theta_x_now = theta_x_map.reshape(-1)[poss_1D.long()]
                theta_y_now = theta_y_map.reshape(-1)[poss_1D.long()]
                propagators_block = build_adaptive_propagator(k_theta_GPU, theta_x_now, theta_y_now, thickness_param, wavelength, dy, dx, device)
            else:
                propagators_block = propagators_GPU.unsqueeze(0).expand(b_size, dy, dx)

            ramp = subpixel_ramp(pos_block[:, 2], pos_block[:, 3], dy, dx, device) if subpixel_position else None
            opr_variation = opr_block_variation(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, poss_1D.long(), proben_GPU[0]) if opr_active else None
            Prb_ms = [build_block_probe(proben_GPU, ramp, b_size, occupancy_sqrt, opr_variation)]

            for s in range(n_slice):
                psi = Prb_ms[s] * Illuminated_patches[s]

                if s != n_slice - 1:
                    psifft = fft2(psi, dim=(-2, -1))
                    psifft *= propagators_block
                    Prb_ms.append(ifft2(psifft, dim=(-2, -1)))

            psi_fft = fftshift(fft2(psi, dim=(-2, -1)), dim=(-2, -1))
            if cbed_blur_on:
                I_psi = sum_states(psi_fft.abs().pow(2))
                a_psi_fft, blur_valid = blurred_amplitude(I_psi, blur_otf)       # blurred model amplitude
            else:
                a_psi_fft = sum_states(psi_fft.abs().pow(2)).sqrt()

            if fit_tilt or fit_thickness:
                accumulate_adaptive_propagator(
                    prop_tilt_g, prop_tilt_H, prop_tilt_c, prop_thick_sum,
                    theta_x_map, theta_y_map, thickness_param, poss_1D.long(),
                    Prb_ms, Illuminated_patches, psi_fft, amplitudes_patches,
                    a_psi_fft, propagators_block, k_theta_GPU, wavelength, detector_mask_GPU, dy, dx, device,
                    fit_tilt=fit_tilt, fit_thickness=fit_thickness, blur_otf=blur_otf)

            if pc_active:
                accumulate_position(
                    pos_g, pos_H, poss_1D.long(), Prb_ms, Illuminated_patches, psi_fft, amplitudes_patches,
                    a_psi_fft, propagators_block, detector_mask_GPU, dy, dx, device, blur_otf=blur_otf)


            if update_model == 'amplitude':
                chi_fft_R = amplitudes_patches / (a_psi_fft + e_f) - 1

            elif update_model == 'anscombe':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                chi_fft_R = (I_m + 0.375).sqrt() / ((I_c + 0.375).sqrt() + e_f) - 1

            elif update_model == 'poisson':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                chi_fft_R = 0.5 * (I_m / (I_c + e_f) - 1)
                if poisson_clip is True:      # stable, but biased low where the counts per pixel are << 1 (see NOISE_MODEL_BIAS.md)
                    chi_fft_R = torch.minimum(chi_fft_R, amplitudes_patches / (a_psi_fft + e_f))
                elif poisson_clip == 'adaptive':      # cap of every detector ring from its mean counts (poisson_adaptive_cap)
                    chi_fft_R = torch.minimum(chi_fft_R, poisson_cap)
                elif poisson_clip is not False:      # fixed cap: stable, unbiased for counts per pixel >~ 1/(2*cap)
                    chi_fft_R = chi_fft_R.clamp_max(float(poisson_clip))

            elif update_model == 'gaussian':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                I_ref = I_c.amax(dim=(-2, -1), keepdim=True)
                chi_fft_R = (I_m - I_c) / (2 * I_ref + e_f)


            chi_fft_R *= detector_mask_GPU
            if cbed_blur_on:
                chi_fft_R = chi_fft_R * blur_valid
                if fit_blur:      # kernel fit with the residual and the variance of the noise model in use
                    blur_v = I_ref if noise_model == 'gaussian' else a_psi_fft.pow(2) + (0.375 if noise_model == 'anscombe' else 0)
                    blur_R = 0.5 * (I_m / (I_c + e_f) - 1) * detector_mask_GPU * blur_valid if noise_model == 'poisson' else chi_fft_R   # unclipped: the clip biases the kernel low
                    accumulate_cbed_blur(blur_sum, I_psi, blur_R, blur_v, blur_d_otf, detector_mask_GPU * blur_valid)
                chi_fft_R = cbed_blur(chi_fft_R, blur_otf)      # adjoint of the blur (symmetric kernel)

            chi_fft = psi_fft * chi_fft_R.to(torch.complex64)
            chi = ifft2(ifftshift(chi_fft, dim=(-2, -1)), dim=(-2, -1))


            for sr in range(n_slice - 1, -1, -1):
                if sr != n_slice - 1:
                    chi_fft = fft2(chi, dim=(-2, -1))
                    chi_fft /= propagators_block
                    chi = ifft2(chi_fft, dim=(-2, -1))

                patch_sr = Illuminated_patches[sr]                                   # (M,1,B,dy,dx)

                # object update, all object states at once: (M,B,dy,dx) -> (M,Oy,Ox)
                if object_all_states:
                    gObj_i = (chi * Prb_ms[sr].conj()).sum(dim=1)
                else:
                    gObj_i = chi[:, 0] * Prb_ms[sr][:, 0].conj()
                gObj_u = torch.zeros((n_object_state, Oy * Ox), dtype=torch.complex64, device=device)
                gObj_u = gObj_u.index_add_(1, indice.ravel(), gObj_i.reshape(n_object_state, -1)).reshape((n_object_state, Oy, Ox))
                gObj = gObj_u / gObj_d_reg
                #gObj = gObj_u / (gObj_d  + e_g * gObj_d.abs().max())
                #gObj = gObj_u / (gObj_d_i**2 + (e_g * gObj_d_i.abs().max())**2).sqrt()

                gObj_patches = gObj[:, ind_y, ind_x]                                 # (M,B,dy,dx)
                if object_all_states:
                    gOP = gObj_patches.unsqueeze(1) * Prb_ms[sr]
                    Mr_0 = (gOP.conj() * chi).real.sum(dim=(1, 3, 4))
                    Ml_00 = gOP.abs().pow(2).sum(dim=(1, 3, 4))
                else:
                    gOP = gObj_patches * Prb_ms[sr].sum(dim=1)
                    Mr_0 = (gOP.conj() * chi.sum(dim=1)).real.sum(dim=(2, 3))
                    Ml_00 = gOP.abs().pow(2).sum(dim=(2, 3))
                Ml_00 += e_LSQ * Ml_00.mean(dim=1, keepdim=True)
                a_O = (Mr_0 / Ml_00 * s_O).mean(dim=1) / n_slice                    # (M,) LSQ step of every object state
                Obj_LSQ_step[i][sr] += a_O[0] / n_block
                if object_phase_update:
                    object_GPU[:, sr], object_phase_GPU[:, sr] = object_phase_step(object_GPU[:, sr], object_phase_GPU[:, sr], a_O[:, None, None] * gObj)
                else:
                    object_GPU[:, sr] += a_O[:, None, None] * gObj

                gPrb_i = chi * patch_sr.conj()

                if sr == 0:
                    # d(wave_lk)/dP_k = sqrt(w_l) O_l, summed over the object states
                    gPrb_m = (occupancy_sqrt_5D * gPrb_i).sum(dim=0)                  # (S,B,dy,dx)
                    gPrb_u = subpixel_unshift_sum(gPrb_m, ramp)
                    O_abs2 = (occupancy_5D * patch_sr.abs().pow(2)).sum(dim=(0, 1))   # (B,dy,dx)
                    gPrb_d = O_abs2.sum(dim=0).unsqueeze(0)
                    #gPrb = gPrb_u / (gPrb_d**2 + (e_g * gPrb_d.max())**2).sqrt()
                    #gPrb = gPrb_u / (gPrb_d + e_g * gPrb_d.max())
                    gPrb = gPrb_u / gPrb_d

                    gPO = occupancy_sqrt_5D * subpixel_shift_probe(gPrb, ramp, b_size).unsqueeze(0) * patch_sr
                    Mr_1 = (gPO.conj() * chi).real.sum(dim=(0, 3, 4))
                    Ml_11 = gPO.abs().pow(2).sum(dim=(0, 3, 4))
                    Ml_11 += e_LSQ * Ml_11.mean()
                    a_P = (Mr_1 / Ml_11).mean(dim=1) * s_P
                    Prb_LSQ_step[i] += a_P / n_block

                    if opr_active:
                        # per-position update of the dominant probe state, preconditioned like the object update
                        O_norm = (O_abs2**2 + (e_g * O_abs2.amax(dim=(-2, -1), keepdim=True))**2).sqrt()
                        rho = subpixel_unshift(gPrb_m[0] / O_norm, ramp)
                        opr_modes_GPU, opr_weights_GPU, opr_scale_GPU = opr_update(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, poss_1D.long(), rho, s_opr, proben_GPU[0])

                    proben_GPU += a_P[:, None, None] * gPrb
                chi = gPrb_i

            I_m = amplitudes_patches.pow(2)
            I_c = a_psi_fft.pow(2) if cbed_blur_on else sum_states(psi_fft.abs().pow(2))
            A_c = I_c.sqrt()
            m = detector_mask_GPU
            if i == poisson_start_iteration - 1:
                I_m_sum += (I_m * m).sum()
                I_c_sum += (I_c * m).sum()

            if noise_model == 'amplitude':
                err_u += ((amplitudes_patches - A_c) * m).pow(2).sum()
                err_d += (amplitudes_patches * m).pow(2).sum()
            elif noise_model == 'anscombe':
                err_u += (((I_m + 0.375).sqrt() - (I_c + 0.375).sqrt()) * m).pow(2).sum()
                err_d += ((I_m + 0.375) * m).sum()
            elif noise_model == 'gaussian':
                err_u += ((I_m - I_c) * m).pow(2).sum()
                err_d += (I_m * m).pow(2).sum()
            elif noise_model == 'poisson':
                Ic = I_c.clamp_min(1e-12)
                dev = 2 * (Ic - I_m + torch.where(I_m > 0, I_m * (I_m.clamp_min(1e-12) / Ic).log(), torch.zeros_like(I_m)))
                err_u += (dev * m).sum()
                err_d += m.sum() * Ic.shape[0] 

        if torch.isnan(err_u / err_d):
            print('')
            print('Interrupted')
            interrupted_error_plot(err[:i].cpu().numpy(), show_results=show_results)

            raise ValueError("err is NaN. Try using different values of s_O and s_P")
        
        err[i] = err_u / err_d
        if pc_active:
            pc_shift[i] = update_scan_positions_gn(posset_blocks, pos_g, pos_H, Oy, Ox, dy, dx, s_position_correction)
        if fit_blur:
            update_cbed_blur_gn(blur_par, blur_sum, fit_blur_sigma, fit_blur_gamma, s_cbed_blur, blur_par_max)
            blur_otf, *blur_d_otf = build_cbed_blur_otf(dy, dx, blur_par[0], blur_par[1], device)
        if cbed_blur_on:
            blur_history[i, 0] = blur_par[0].clamp_min(0).sqrt()
            blur_history[i, 1] = blur_par[1]

        posset_GPU = torch.cat(posset_blocks, dim=0)

        if n_object_state > 1:
            object_GPU = object_states_constraint(object_GPU, occupancy_GPU, i + 1, object_state_start_iteration, object_state_init_noise, object_state_coupling)

        if opr_active:
            opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU = opr_finalize(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU, sy, sx, smooth_sigma=opr_smooth_sigma)

        if probe_fit:
            # only the dominant (coherent) probe state is an aberrated aperture, the other mixed states are not
            proben_GPU[0] = fit_probe_with_aberration(proben_GPU[0], wavelength, basis, apeture_mask, device=device)["probe_fit"]

        if probe_support_mask and i > iter_max/4:
            proben_GPU = apply_probe_support_mask(proben_GPU, apeture_mask)
            if opr_active:
                opr_modes_GPU, opr_weights_GPU = orthonormalize_modes(apply_probe_support_mask(opr_modes_GPU, apeture_mask), opr_weights_GPU)

        # Fourier constraints act on the complex object, or on log O = ln A + i*phi (unwrapped phase)
        fft_log = fft_constraint_domain == 'log' and (l2_fft_lambdaTikhonov > 0 or l1_fft_softThreshold > 0 or l0_fft_hardThreshold > 0)
        if fft_log:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)
        fft_GPU = log_object(object_GPU, object_phase_GPU) if fft_log else object_GPU

        if l2_fft_lambdaTikhonov > 0:
            fft_GPU = l2_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l2_fft_lambdaTikhonov).reshape(n_object_state, n_slice, Oy, Ox)

        if l1_fft_softThreshold > 0:
            fft_GPU = l1_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l1_fft_softThreshold).reshape(n_object_state, n_slice, Oy, Ox)

        if l0_fft_hardThreshold > 0:
            fft_GPU = l0_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l0_fft_hardThreshold, keep_dc=fft_log).reshape(n_object_state, n_slice, Oy, Ox)

        if fft_log:
            object_phase_GPU = fft_GPU.imag
            object_GPU = torch.exp(fft_GPU)
        else:
            object_GPU = fft_GPU

        if kz_regularization > 0:
            if adaptive_propagator:
                Wz = build_kz_filter(Oy, Ox, n_slice, kz_regularization * slice_thickness / thickness_param.item(), device)
            object_GPU = kz_constraint(object_GPU, Wz)

        if zblur_std > 0:
            if adaptive_propagator:
                z_kernel = build_zblur_kernel(zblur_std, thickness_param.item(), device, object_GPU.dtype)
            object_GPU = zblur_constraint(object_GPU, z_kernel)

        if object_phase_update:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)

        if rh_positive_phase:
            if object_phase_update:
                object_phase_GPU = object_phase_GPU.clamp_min(0)
                object_GPU = object_GPU.abs() * torch.exp(1j * object_phase_GPU)
            else:
                object_GPU = rh_constraint(object_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, rh_hardThreshold=0).reshape(n_object_state, n_slice, Oy, Ox)
                
        if POA:
            object_GPU = torch.exp(1j * object_phase_GPU) if object_phase_update else POA_constraint(object_GPU)

        if adaptive_propagator:
            with torch.no_grad():

                newton_decrement_history[i] = update_adaptive_propagator_gn(
                    theta_x_map, theta_y_map, thickness_param, prop_tilt_g, prop_tilt_H, prop_tilt_c, prop_thick_sum,
                    s_apc_theta=s_apc_theta if fit_tilt else 0, s_apc_thickness=s_apc_thickness if fit_thickness else 0)

                thickness_history[i] = thickness_param
                tilt_std_history[i] = torch.sqrt(theta_x_map.var(unbiased=False) + theta_y_map.var(unbiased=False))

        time_is = time.time() - time_i0
        speed = 1 / max(time_is, 1e-12)
        process = (i + 1) / iter_max * 100
        aa = "*" * int(process / 10)
        bb = "." * (10 - int(process / 10))
        dur = int(time.time() - start_time)
        time_remain = int((iter_max - i - 1) * time_is)
        dur_h = dur // 3600
        dur_m = (dur - dur_h * 3600) // 60
        dur_s = dur - dur_h * 3600 - dur_m * 60
        time_remain_h = time_remain // 3600
        time_remain_m = (time_remain - time_remain_h * 3600) // 60
        time_remain_s = time_remain - time_remain_h * 3600 - time_remain_m * 60

        print("\rLSQML progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process, aa, bb, speed, dur_h, dur_m, dur_s, time_remain_h, time_remain_m, time_remain_s), end="")

    print('')
    gpu_time = time.time() - start_time

    if FFT_phase_offset:
        object_GPU = FFT_phase0_offset(object_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, FFT_phase_offset).reshape(n_object_state, n_slice, Oy, Ox)
        print_and_log(f'FFT phase offset of {FFT_phase_offset} rad added to the zero frequency of every object slice (final result)')
        if object_phase_update:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)

    msLSQML_Obj = np.array(object_GPU.cpu())
    if n_object_state == 1:
        msLSQML_Obj = msLSQML_Obj[0]
    Obj_phase = None
    if object_phase_update:
        Obj_phase = np.array(object_phase_GPU.cpu())
        if n_object_state == 1:
            Obj_phase = Obj_phase[0]
    msLSQML_Prb = np.array(proben_GPU.cpu())
    # Prb_EW = np.array(psi[0][0].cpu())
    Prb_EW = np.array((occupancy_sqrt_5D * psi).sum(dim=(0, 1)).mean(dim=0).cpu())
    msLSQML_err = np.array(err.cpu())
    Obj_LSQ_step = np.array(Obj_LSQ_step.cpu())
    Prb_LSQ_step = np.array(Prb_LSQ_step.cpu())
    pc_mean_shift = np.array((pc_shift/sy/sx).cpu())
    cbed_comparison = np.stack([amplitudes_patches[0].cpu(), a_psi_fft[0].cpu(), amplitudes_patches[-1].cpu(), a_psi_fft[-1].cpu()])
    posset = np.array(posset_GPU.cpu())

    log_to_file("LSQML progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process, aa, bb, speed, dur_h, dur_m, dur_s, time_remain_h, time_remain_m, time_remain_s))
    print_and_log(f'LSQML process finished in {gpu_time} s')

    if probe_fit:
        print_and_log(f'')
        print_and_log(f'################# probe fitting results ##################')
        probe_fit_results = fit_probe_with_aberration(proben_GPU[0], wavelength, basis, apeture_mask, device=device)
        print_and_log("    Fitted Aberration:")
        for i_aberr, (symbol, name, coeff_m) in enumerate(zip(probe_fit_results["aberration_symbols"],probe_fit_results["aberration_names"],probe_fit_results["coeff_wavefront_m"])):
            print_and_log(f"    {(i_aberr):02d}. {symbol:8s} | {name:28s} = {(coeff_m).item():+.3e} A")

    app_parameters = None
    if adaptive_propagator:
        app_parameters = {
            'theta_x': theta_x_map.cpu().numpy(),
            'theta_y': theta_y_map.cpu().numpy(),
            'slice_thickness': float(thickness_param.cpu()),
            'thickness_history': thickness_history.cpu().numpy(),
            'tilt_std_history': tilt_std_history.cpu().numpy() * 1000,
            'newton_decrement_history': newton_decrement_history.cpu().numpy(),
            's_apc_theta': s_apc_theta,
            's_apc_thickness': s_apc_thickness,
            'apc_start_iteration': apc_start_iteration,
        }
        if s_apc_thickness > 0:
            print_and_log(f'Optimized Slice Thickness: {app_parameters["slice_thickness"]:.6f} Å')
        if s_apc_theta > 0:
            print_and_log(f'Final Tilt Spatial Std: {app_parameters["tilt_std_history"][-1]:.6f} mrad')
            print_and_log(f'Final Tilt x Spatial Mean: {app_parameters["theta_x"].mean():.6f} mrad')
            print_and_log(f'Final Tilt y Spatial Mean: {app_parameters["theta_y"].mean():.6f} mrad')
        # print_and_log(f'Final Newton Decrement: {app_parameters["newton_decrement_history"][-1]:.3e}')

    opr_parameters = collect_opr_parameters(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU, sy, sx, n_opr_mode, s_opr, opr_start_iteration, opr_smooth_sigma)
    blur_parameters = collect_cbed_blur_parameters(blur_par, blur_history if cbed_blur_on else None, cbed_blur_model, s_cbed_blur, cbed_blur_start_iteration)

    return msLSQML_Obj, msLSQML_Prb, Prb_EW, msLSQML_err, Obj_LSQ_step, Prb_LSQ_step, pc_mean_shift, posset, cbed_comparison, app_parameters, opr_parameters, Obj_phase, blur_parameters




@torch.no_grad()
def ePIE_engine(iter_max, s_O, s_P,
                data_4D, Voltage, alpha, aperture_radius,
                posset, proben0, objectn, slice_thickness, k_theta,
                device=None,
                n_block=None,
                position_clustering=False,
                plot_cluster=False,
                noise_model='amplitude',
                poisson_clip='adaptive',
                poisson_start_iteration=0,   # noise_model 'poisson': amplitude updates before this iteration, 0 = off
                detector_mask=None,
                e_f=1e-9,
                alpha_O=0,
                alpha_P=0,
                probe_orthog_constr=False,
                sorting_probe=True,
                probe_fit=False,
                probe_support_mask=False,
                object_all_states=False,
                object_state_occupancy=None,
                object_state_start_iteration=None, # object states are kept identical (single-state model) before this iteration, then separated
                object_state_init_noise=1e-2,      # rad, random phase std. added to the object states beyond the first when they are separated
                object_state_coupling=0,           # 0-1, every iteration pulls the object states towards their occupancy-weighted mean, 0 = off
                s_apc_theta=0,
                s_apc_thickness=0,
                apc_start_iteration=None,
                s_position_correction=0,
                pc_start_iteration=None,
                pc_interval=5,
                subpixel_position=True,
                n_opr_mode=0,
                s_opr=0.5,
                opr_start_iteration=None,
                opr_smooth_sigma=0,
                s_cbed_blur=0,               # step of the effective CBED blur kernel update, 0 = off
                cbed_blur_model='gaussian',  # fitted kernel: 'gaussian', 'lorentzian' or 'voigt' (Gaussian convolved with Lorentzian)
                cbed_blur_sigma=0,           # detector pixels, Gaussian std. of the blur kernel (start value if fitted, else fixed), 0 = none
                cbed_blur_gamma=0,           # detector pixels, Lorentzian width of the blur kernel (start value if fitted, else fixed), 0 = none
                cbed_blur_start_iteration=None,
                POA=False,
                l2_fft_lambdaTikhonov=0,
                l1_fft_softThreshold=0,
                l0_fft_hardThreshold=0,
                kz_regularization=0,
                zblur_std=0,
                rh_positive_phase=False,
                FFT_phase_offset=None,
                object_phase_update=False,   # True: the object phase is updated directly (O = A exp(i phi), chain rule) and kept unwrapped
                fft_constraint_domain='complex',   # 'complex': L2/L1/L0 Fourier constraints on the object, 'log': on log O = ln A + i*phi with the unwrapped phase (needs object_phase_update)
                random_seed=None,            # seed of the random block order and of the object state noise (torch.manual_seed), None = not fixed
                show_results=None,           # display mode of the figures of the engine (position clusters, error at interruption), None = mode of the run
                ):
    """Multislice mixed-state ptychography by the extended ptychographic iterative engine (ePIE / rPIE).

    Block-wise ePIE updates of the object and probe; alpha_O, alpha_P > 0 switch to the regularized rPIE update.
    Inputs and options are the same as LSQML_engine (without the LSQ step epsilons e_g, e_LSQ).
    Returns object, probe, probe exit waves, error history, mean position shift history, corrected posset,
    CBED comparison, adaptive propagator parameters, OPR parameters, the unwrapped object phase (None if
    object_phase_update is off) and the effective CBED blur kernel parameters (None if off).
    """

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    
    if random_seed is not None:
        torch.manual_seed(random_seed)

    sy, sx, dy, dx = data_4D.shape
    n_state = proben0.shape[0]
    if objectn.ndim == 3:
        objectn = objectn[None]
    n_object_state = objectn.shape[0]
    n_slice = objectn.shape[1]
    N_pos = sy * sx

    if n_block is None:
        n_block = sy
    n_block = min(n_block, N_pos)

    adaptive_propagator = s_apc_theta > 0 or s_apc_thickness > 0

    position_correction = s_position_correction > 0

    opr = n_opr_mode > 0

    # if s_position_correction > 0:
    #     subpixel_position = True

    if fft_constraint_domain not in ('complex', 'log'):
        raise ValueError("fft_constraint_domain must be 'complex' or 'log'")
    if fft_constraint_domain == 'log' and not object_phase_update:
        raise ValueError("fft_constraint_domain = 'log' needs object_phase_update = True (the wrapped phase has 2*pi jumps)")
    if cbed_blur_model not in ('gaussian', 'lorentzian', 'voigt'):
        raise ValueError("cbed_blur_model must be 'gaussian', 'lorentzian' or 'voigt'")
    if not (isinstance(poisson_clip, bool) or poisson_clip == 'adaptive' or (isinstance(poisson_clip, (int, float)) and poisson_clip > 0)):
        raise ValueError("poisson_clip must be True, False, 'adaptive' or a positive number (cap of the Poisson update factor)")
    cbed_blur_on = s_cbed_blur > 0 or cbed_blur_sigma > 0 or cbed_blur_gamma > 0
    if cbed_blur_start_iteration is None:
        cbed_blur_start_iteration = 0.25 * iter_max
    cbed_blur_start_iteration = int(np.ceil(cbed_blur_start_iteration))
    poisson_start_iteration = int(np.ceil(poisson_start_iteration)) if noise_model == 'poisson' else 0
    cbed_blur_start_iteration = max(cbed_blur_start_iteration, poisson_start_iteration)

    if pc_start_iteration is None:
        pc_start_iteration = 0.25 * iter_max
    if apc_start_iteration is None:
        apc_start_iteration = 0.25 * iter_max
    if opr_start_iteration is None:
        opr_start_iteration = 0.25 * iter_max

    pc_start_iteration = int(np.ceil(pc_start_iteration))
    opr_start_iteration = int(np.ceil(opr_start_iteration))
    if object_state_start_iteration is None:
        object_state_start_iteration = 0.25 * iter_max
    object_state_start_iteration = int(np.ceil(object_state_start_iteration))

    if object_state_occupancy is None:
        object_state_occupancy = np.ones(n_object_state)
    object_state_occupancy = np.asarray(object_state_occupancy, dtype=np.float32).ravel()
    object_state_occupancy = object_state_occupancy / object_state_occupancy.sum()

    if detector_mask is None:
        detector_mask = np.ones((dy, dx), dtype=np.float32)

    print_and_log(f'Initialized Slice Thickness: {slice_thickness} Å')
    print_and_log('')
    print_and_log(f'############### ePIE Iteration Parameters ################')
    print_and_log(f"Device Using: {device}")
    print_and_log(f'Number of Iterations: {iter_max}')
    print_and_log(f'Step for Updating Object: {s_O}')
    print_and_log(f'Step for Updating Probe: {s_P}')
    print_and_log(f'Noise Model: {noise_model}')
    print_and_log(f'Random Seed: {random_seed}')
    if noise_model == 'poisson':
        print_and_log(f'Poisson Update Clipped: {poisson_clip}')
        if poisson_start_iteration > 0:
            print_and_log(f'Start for Poisson Update: {poisson_start_iteration}th iteration (amplitude update before)')
    print_and_log(f'Epsilon for Recipro Optim: {e_f}')
    print_and_log(f'rPIE-alpha for Object: {alpha_O }')
    print_and_log(f'rPIE-alpha for Probe: {alpha_P}')
    # print_and_log(f'Object Update from All Probe States: {object_all_states}')
    print_and_log(f'')
    print_and_log(f'Probe Constraints:')
    print_and_log(f'    Number of Position Blocks: {n_block}')
    print_and_log(f'    Average Block Size: {N_pos / n_block:.2f} positions')
    print_and_log(f'    Spatial Position Clustering: {position_clustering}')
    print_and_log(f'    Probe Orthog Constraint: {probe_orthog_constr}')
    print_and_log(f'    Probe Support Mask: {probe_support_mask}')
    print_and_log(f'    Sorting Probe by Energy: {sorting_probe}')
    print_and_log(f'')
    print_and_log(f'Object Constraints:')
    print_and_log(f'    Phase Object Approximation (POA): {POA}')
    print_and_log(f'    Object Positive Phase: {rh_positive_phase}')
    print_and_log(f'    Object FFT LambdaTikhonov (L2): {l2_fft_lambdaTikhonov}')
    print_and_log(f'    Object FFT SoftThreshold (L1): {l1_fft_softThreshold}')
    print_and_log(f'    Object FFT HardThreshold (L0): {l0_fft_hardThreshold}')
    print_and_log(f'    Object FFT Constraint Domain: {fft_constraint_domain}')
    print_and_log(f'    Object kz Regularization: {kz_regularization}')
    print_and_log(f'    Object zblur Std: {zblur_std} Å')
    print_and_log(f'    Object FFT phase offset: {FFT_phase_offset}')
    print_and_log(f'    Direct Object Phase Update: {object_phase_update}')
    if n_object_state > 1:
        print_and_log(f'')
        print_and_log(f'Object Mixed States Activited:')
        print_and_log(f'    Object States: {n_object_state}')
        print_and_log(f'    Object State Occupancies: {np.round(object_state_occupancy, 4).tolist()}')
        print_and_log(f'    Start for Separating Object States: {object_state_start_iteration}th iteration')
        print_and_log(f'    Object State Phase Noise at Separation: {object_state_init_noise} rad')
        print_and_log(f'    Object State Coupling: {object_state_coupling}')
    if adaptive_propagator:
        print_and_log(f'')
        print_and_log(f'Adaptive Propagator Activited:')
        print_and_log(f'    Step for Adaptive Propagator Tilt: {s_apc_theta}')
        print_and_log(f'    Step for Adaptive Propagator Thickness: {s_apc_thickness}')
        print_and_log(f'    Start for Adaptive Propagator: {apc_start_iteration}th iteration')
    if position_correction:
        print_and_log(f'')
        print_and_log(f'Scan Position Correction Activited:')
        print_and_log(f'    Step for Position Correction: {s_position_correction}')
        print_and_log(f'    Start for Position Correction: {pc_start_iteration}th iteration')
        print_and_log(f'    Interval for Position Correction: every {pc_interval} iterations')
        print_and_log(f'    Sub-pixel Probe Shift: {subpixel_position}')
    if opr:
        print_and_log(f'')
        print_and_log(f'Orthogonal Probe Relaxation (OPR) Activited:')
        print_and_log(f'    Number of OPR Modes: {n_opr_mode}')
        print_and_log(f'    Step for OPR: {s_opr}')
        print_and_log(f'    Start for OPR: {opr_start_iteration}th iteration')
        print_and_log(f'    Smoothing Sigma of OPR Weights: {opr_smooth_sigma} scan pixels')
    if cbed_blur_on:
        print_and_log(f'')
        print_and_log(f'Effective CBED Blur Activited:')
        print_and_log(f'    Blur Kernel Model: {cbed_blur_model}')
        print_and_log(f'    Initial Gaussian Sigma: {cbed_blur_sigma} pixels')
        print_and_log(f'    Initial Lorentzian Gamma: {cbed_blur_gamma} pixels')
        print_and_log(f'    Step for Blur Kernel Update: {s_cbed_blur}')
        print_and_log(f'    Start for Blur Kernel Update: {cbed_blur_start_iteration}th iteration')

    wavelength = calculate_wavelength(Voltage)
    propagators = np.fft.fftshift(np.exp(-1j*2*np.pi/wavelength*0.5*slice_thickness*k_theta**2))

    data_4D[data_4D < 0] = 0
    data_4D_sqrt_GPU = torch.from_numpy(np.reshape(np.sqrt(data_4D, dtype=np.float32), (N_pos, dy, dx))).to(device)
    if noise_model == 'poisson' and poisson_clip == 'adaptive':
        poisson_cap = poisson_adaptive_cap(data_4D_sqrt_GPU, torch.from_numpy(np.asarray(detector_mask)).to(device))
        print_and_log(f'Adaptive Poisson Cap: {poisson_cap.min().item():.1f} (brightest ring) to {poisson_cap.max().item():.1f} (darkest ring)')
    proben_GPU = torch.from_numpy(proben0.astype(np.complex64)).to(device)
    object_GPU = torch.from_numpy(objectn.astype(np.complex64)).to(device)
    posset_GPU = torch.from_numpy(posset.astype(np.float32)).to(device)
    propagators_GPU = torch.from_numpy(propagators.astype(np.complex64)).to(device)

    occupancy_GPU = torch.from_numpy(object_state_occupancy).to(device)
    occupancy_sqrt = occupancy_GPU.sqrt() if n_object_state > 1 else None
    occupancy_5D = occupancy_GPU.view(-1, 1, 1, 1, 1)
    occupancy_sqrt_5D = occupancy_GPU.sqrt().view(-1, 1, 1, 1, 1)

    opr_modes_GPU = None             # initialized from the dominant probe state at opr_start_iteration
    opr_weights_GPU = None
    opr_scale_GPU = None

    if adaptive_propagator:
        theta_x_map = torch.zeros((sy, sx), dtype=torch.float32, device=device)
        theta_y_map = torch.zeros((sy, sx), dtype=torch.float32, device=device)
        thickness_param = torch.tensor(float(slice_thickness), dtype=torch.float32, device=device)
        k_theta_GPU = torch.as_tensor(k_theta, dtype=torch.float32, device=device)
        thickness_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        tilt_std_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        newton_decrement_history = torch.zeros(iter_max, dtype=torch.float32, device=device)
        prop_tilt_g = torch.zeros((sy * sx, 2), dtype=torch.float32, device=device)
        prop_tilt_H = torch.zeros((sy * sx, 3), dtype=torch.float32, device=device)
        prop_tilt_c = torch.zeros((sy * sx, 2), dtype=torch.float32, device=device)
        prop_thick_sum = torch.zeros(3, dtype=torch.float32, device=device)

    _, _, Oy, Ox = object_GPU.shape
    n_obj_2D = n_object_state * n_slice          # object states x slices, for the slice-wise 2D constraints
    object_phase_GPU = object_GPU.angle() if object_phase_update else None   # unwrapped object phase
    y_ind = torch.arange(dy, device=device, dtype=torch.int32)
    x_ind = torch.arange(dx, device=device, dtype=torch.int32)

    err = torch.zeros(iter_max, device=device)
    pc_shift = torch.zeros(iter_max, device=device)

    pos_g = torch.zeros((N_pos, 2), dtype=torch.float32, device=device)
    pos_H = torch.zeros((N_pos, 3), dtype=torch.float32, device=device)

    if kz_regularization > 0:
        Wz = build_kz_filter(Oy, Ox, n_slice, kz_regularization, device)

    if zblur_std > 0:
        z_kernel = build_zblur_kernel(zblur_std, slice_thickness, device, object_GPU.dtype)

    detector_mask_GPU = torch.from_numpy(detector_mask).to(device=device, dtype=torch.float32)

    # effective CBED blur: A = sqrt(K * sum_states |Psi|^2), K a Gaussian convolved with a Lorentzian, parameters [sigma^2, gamma]
    blur_par = blur_otf = blur_d_otf = None
    if cbed_blur_on:
        fit_blur_sigma = cbed_blur_model in ('gaussian', 'voigt')
        fit_blur_gamma = cbed_blur_model in ('lorentzian', 'voigt')
        blur_par = torch.tensor([float(cbed_blur_sigma)**2, float(cbed_blur_gamma)], dtype=torch.float32, device=device)
        blur_par_max = torch.tensor([(min(dy, dx) / 8)**2, min(dy, dx) / 8], dtype=torch.float32, device=device)
        blur_sum = torch.zeros(5, dtype=torch.float32, device=device)
        blur_history = torch.zeros((iter_max, 2), dtype=torch.float32, device=device)
        blur_otf, *blur_d_otf = build_cbed_blur_otf(dy, dx, blur_par[0], blur_par[1], device)

    if probe_fit or probe_support_mask:
        basis, apeture_mask = build_pupil_phase_basis(dy, dx, alpha, aperture_radius, device)

    if position_clustering:
        spatial_blocks = scan_position_clustering(posset_GPU, n_block, device=device, plot_cluster=plot_cluster, show_results=show_results)


    start_time = time.time()
    print_and_log('')
    print_and_log('###################### ePIE Process ######################')
    print('\rePIE progressing: {:^3.0f}%[{}->{}] ?iter/s ({:0>2}:{:0>2}:{:0>2}<??:??:??)'.format(0, '*' * 0, '.' * 10, 0, 0, 0), end='')


    for i in range(iter_max):
        time_i0 = time.time()
        err_u = 0
        err_d = 0

        fit_tilt = s_apc_theta > 0 and i >= apc_start_iteration
        fit_thickness = s_apc_thickness > 0 and i >= apc_start_iteration
        pc_active = s_position_correction > 0 and i >= pc_start_iteration and (i - pc_start_iteration) % pc_interval == 0
        fit_blur = s_cbed_blur > 0 and i >= cbed_blur_start_iteration
        if fit_blur:
            blur_sum.zero_()

        update_model = 'amplitude' if i < poisson_start_iteration else noise_model
        if i == poisson_start_iteration - 1:
            I_m_sum = I_c_sum = 0
        if i == poisson_start_iteration and i > 0:      # the amplitude updates leave the total intensity too low at low dose
            I_scale = (I_m_sum / I_c_sum).sqrt()
            proben_GPU = proben_GPU * I_scale
            if opr_weights_GPU is not None:
                opr_weights_GPU = opr_weights_GPU * I_scale

        if adaptive_propagator:
            prop_tilt_g.zero_()
            prop_tilt_H.zero_()
            prop_tilt_c.zero_()
            prop_thick_sum.zero_()

        if pc_active:
            pos_g.zero_()
            pos_H.zero_()

        if position_clustering:
            block_order = torch.randperm(n_block).tolist()
            posset_blocks = [spatial_blocks[j] for j in block_order]
        else:
            idx = torch.randperm(posset_GPU.shape[0], device=device)
            posset_shuffled = posset_GPU[idx]
            posset_blocks = list(torch.tensor_split(posset_shuffled, n_block, dim=0))
        if probe_orthog_constr:
            if opr_modes_GPU is not None and n_state > 1:      # OPR running: state 0 carries the OPR variation, orthogonalize states 1.. only
                proben_GPU[1:] = probe_orthogonalization(proben_GPU[1:], n_state - 1, device=device)
            else:
                proben_GPU = probe_orthogonalization(proben_GPU, n_state, device=device)
        if sorting_probe:
            proben_GPU = sort_probe_states(proben_GPU, keep_first=opr_modes_GPU is not None)

        opr_active = opr and i >= opr_start_iteration
        if opr_active and opr_modes_GPU is None:
            opr_modes_GPU, opr_weights_GPU, opr_scale_GPU = initialize_opr_modes(proben_GPU[0], n_opr_mode, N_pos)

        for pos_block in posset_blocks:
            b_size = pos_block.shape[0]
            if b_size == 0:
                continue
            poss_1D = pos_block[:, 4].to(dtype=torch.int32)
            ind_y = (pos_block[:, 2][:, None, None] + y_ind[None, :, None]).to(dtype=torch.int32)
            ind_x = (pos_block[:, 3][:, None, None] + x_ind[None, None, :]).to(dtype=torch.int32)
            indice = ind_y * Ox + ind_x
            # (n_slice, M, 1, B, dy, dx): broadcasts against the waves (M, S, B, dy, dx) of all object / probe state pairs
            Illuminated_patches = object_GPU[:, :, ind_y, ind_x].transpose(0, 1).unsqueeze(2)
            amplitudes_patches = data_4D_sqrt_GPU[poss_1D]
            amplitudes_patches *= detector_mask_GPU

            if adaptive_propagator:
                theta_x_now = theta_x_map.reshape(-1)[poss_1D.long()]
                theta_y_now = theta_y_map.reshape(-1)[poss_1D.long()]
                propagators_block = build_adaptive_propagator(k_theta_GPU, theta_x_now, theta_y_now, thickness_param, wavelength, dy, dx, device)
            else:
                propagators_block = propagators_GPU.unsqueeze(0).expand(b_size, dy, dx)

            ramp = subpixel_ramp(pos_block[:, 2], pos_block[:, 3], dy, dx, device) if subpixel_position else None
            opr_variation = opr_block_variation(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, poss_1D.long(), proben_GPU[0]) if opr_active else None
            Prb_ms = [build_block_probe(proben_GPU, ramp, b_size, occupancy_sqrt, opr_variation)]
            for s in range(n_slice):
                psi = Prb_ms[s] * Illuminated_patches[s]
                if s != n_slice - 1:
                    psifft = fft2(psi, dim=(-2, -1))
                    psifft *= propagators_block
                    Prb_ms.append(ifft2(psifft, dim=(-2, -1)))

            psi_fft = fftshift(fft2(psi, dim=(-2, -1)), dim=(-2, -1))
            if cbed_blur_on:
                I_psi = sum_states(psi_fft.abs().pow(2))
                a_psi_fft, blur_valid = blurred_amplitude(I_psi, blur_otf)       # blurred model amplitude
            else:
                a_psi_fft = sum_states(psi_fft.abs().pow(2)).sqrt()
            if fit_tilt or fit_thickness:
                accumulate_adaptive_propagator(
                    prop_tilt_g, prop_tilt_H, prop_tilt_c, prop_thick_sum,
                    theta_x_map, theta_y_map, thickness_param, poss_1D.long(),
                    Prb_ms, Illuminated_patches, psi_fft, amplitudes_patches,
                    a_psi_fft, propagators_block, k_theta_GPU, wavelength, detector_mask_GPU, dy, dx, device,
                    fit_tilt=fit_tilt, fit_thickness=fit_thickness, blur_otf=blur_otf)

            if pc_active:
                accumulate_position(
                    pos_g, pos_H, poss_1D.long(), Prb_ms, Illuminated_patches, psi_fft, amplitudes_patches,
                    a_psi_fft, propagators_block, detector_mask_GPU, dy, dx, device, blur_otf=blur_otf)


            if update_model == 'amplitude':
                chi_fft_R = amplitudes_patches / (a_psi_fft + e_f) - 1

            elif update_model == 'anscombe':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                chi_fft_R = (I_m + 0.375).sqrt() / ((I_c + 0.375).sqrt() + e_f) - 1

            elif update_model == 'poisson':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                chi_fft_R = 0.5 * (I_m / (I_c + e_f) - 1)
                if poisson_clip is True:      # stable, but biased low where the counts per pixel are << 1 (see NOISE_MODEL_BIAS.md)
                    chi_fft_R = torch.minimum(chi_fft_R, amplitudes_patches / (a_psi_fft + e_f))
                elif poisson_clip == 'adaptive':      # cap of every detector ring from its mean counts (poisson_adaptive_cap)
                    chi_fft_R = torch.minimum(chi_fft_R, poisson_cap)
                elif poisson_clip is not False:      # fixed cap: stable, unbiased for counts per pixel >~ 1/(2*cap)
                    chi_fft_R = chi_fft_R.clamp_max(float(poisson_clip))

            elif update_model == 'gaussian':
                I_m = amplitudes_patches.pow(2)
                I_c = a_psi_fft.pow(2)
                I_ref = I_c.amax(dim=(-2, -1), keepdim=True)
                chi_fft_R = (I_m - I_c) / (2 * I_ref + e_f)

            chi_fft_R *= detector_mask_GPU
            if cbed_blur_on:
                chi_fft_R = chi_fft_R * blur_valid
                if fit_blur:      # kernel fit with the residual and the variance of the noise model in use
                    blur_v = I_ref if noise_model == 'gaussian' else a_psi_fft.pow(2) + (0.375 if noise_model == 'anscombe' else 0)
                    blur_R = 0.5 * (I_m / (I_c + e_f) - 1) * detector_mask_GPU * blur_valid if noise_model == 'poisson' else chi_fft_R   # unclipped: the clip biases the kernel low
                    accumulate_cbed_blur(blur_sum, I_psi, blur_R, blur_v, blur_d_otf, detector_mask_GPU * blur_valid)
                chi_fft_R = cbed_blur(chi_fft_R, blur_otf)      # adjoint of the blur (symmetric kernel)

            chi_fft = psi_fft * chi_fft_R.to(torch.complex64)
            chi = ifft2(ifftshift(chi_fft, dim=(-2, -1)), dim=(-2, -1))


            for sr in range(n_slice - 1, -1, -1):
                if sr != n_slice - 1:
                    chi_fft = fft2(chi, dim=(-2, -1))
                    chi_fft /= propagators_block
                    chi = ifft2(chi_fft, dim=(-2, -1))
                patch_sr = Illuminated_patches[sr]                                   # (M,1,B,dy,dx)
                # object update, all object states at once: (M,B,dy,dx) -> (M,Oy,Ox)
                if object_all_states:
                    P_abs2 = Prb_ms[sr].abs().pow(2).sum(dim=1)
                else:
                    P_abs2 = Prb_ms[sr][:, 0].abs().pow(2)
                P_max = P_abs2.amax(dim=(-2, -1), keepdim=True)
                P_norm = alpha_O * P_abs2 + (1 - alpha_O) * P_max
                if object_all_states:
                    dObj_i = (chi * Prb_ms[sr].conj()).sum(dim=1) / P_norm
                else:
                    dObj_i = chi[:, 0] * Prb_ms[sr][:, 0].conj() / P_norm
                dObj = torch.zeros((n_object_state, Oy * Ox), dtype=torch.complex64, device=device)
                dObj = dObj.index_add_(1, indice.ravel(), dObj_i.reshape(n_object_state, -1)).reshape((n_object_state, Oy, Ox))
                if object_phase_update:
                    object_GPU[:, sr], object_phase_GPU[:, sr] = object_phase_step(object_GPU[:, sr], object_phase_GPU[:, sr], s_O * dObj / b_size)
                else:
                    object_GPU[:, sr] += s_O * dObj / b_size
                gPrb_i = chi * patch_sr.conj()
                if sr == 0:
                    # d(wave_lk)/dP_k = sqrt(w_l) O_l, summed over the object states
                    O_abs2 = (occupancy_5D * patch_sr.abs().pow(2)).sum(dim=(0, 1))   # (B,dy,dx)
                    O_max = O_abs2.amax(dim=(-2, -1), keepdim=True)
                    O_norm = alpha_P * O_abs2 + (1 - alpha_P) * O_max
                    dPrb_i = (occupancy_sqrt_5D * gPrb_i).sum(dim=0) / O_norm.unsqueeze(0)
                    dPrb = subpixel_unshift_sum(dPrb_i, ramp)
                    if opr_active:
                        opr_modes_GPU, opr_weights_GPU, opr_scale_GPU = opr_update(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, poss_1D.long(), subpixel_unshift(dPrb_i[0], ramp), s_opr, proben_GPU[0])
                    proben_GPU += s_P * dPrb / b_size
                chi = gPrb_i

            I_m = amplitudes_patches.pow(2)
            I_c = a_psi_fft.pow(2) if cbed_blur_on else sum_states(psi_fft.abs().pow(2))
            A_c = I_c.sqrt()
            m = detector_mask_GPU
            if i == poisson_start_iteration - 1:
                I_m_sum += (I_m * m).sum()
                I_c_sum += (I_c * m).sum()

            if noise_model == 'amplitude':
                err_u += ((amplitudes_patches - A_c) * m).pow(2).sum()
                err_d += (amplitudes_patches * m).pow(2).sum()
            elif noise_model == 'anscombe':
                err_u += (((I_m + 0.375).sqrt() - (I_c + 0.375).sqrt()) * m).pow(2).sum()
                err_d += ((I_m + 0.375) * m).sum()
            elif noise_model == 'gaussian':
                err_u += ((I_m - I_c) * m).pow(2).sum()
                err_d += (I_m * m).pow(2).sum()
            elif noise_model == 'poisson':
                Ic = I_c.clamp_min(1e-12)
                dev = 2 * (Ic - I_m + torch.where(I_m > 0, I_m * (I_m.clamp_min(1e-12) / Ic).log(), torch.zeros_like(I_m)))
                err_u += (dev * m).sum()
                err_d += m.sum() * Ic.shape[0] 

        if torch.isnan(err_u / err_d):
            print('')
            print('Interrupted')
            interrupted_error_plot(err[:i].cpu().numpy(), show_results=show_results)
            raise ValueError('err is NaN. Try using different values of s_O and s_P')

        err[i] = err_u / err_d
        if pc_active:
            pc_shift[i] = update_scan_positions_gn(posset_blocks, pos_g, pos_H, Oy, Ox, dy, dx, s_position_correction)
        if fit_blur:
            update_cbed_blur_gn(blur_par, blur_sum, fit_blur_sigma, fit_blur_gamma, s_cbed_blur, blur_par_max)
            blur_otf, *blur_d_otf = build_cbed_blur_otf(dy, dx, blur_par[0], blur_par[1], device)
        if cbed_blur_on:
            blur_history[i, 0] = blur_par[0].clamp_min(0).sqrt()
            blur_history[i, 1] = blur_par[1]

        posset_GPU = torch.cat(posset_blocks, dim=0)

        if n_object_state > 1:
            object_GPU = object_states_constraint(object_GPU, occupancy_GPU, i + 1, object_state_start_iteration, object_state_init_noise, object_state_coupling)

        if opr_active:
            opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU = opr_finalize(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU, sy, sx, smooth_sigma=opr_smooth_sigma)
        if probe_fit:
            # only the dominant (coherent) probe state is an aberrated aperture, the other mixed states are not
            proben_GPU[0] = fit_probe_with_aberration(proben_GPU[0], wavelength, basis, apeture_mask, device=device)['probe_fit']
        if probe_support_mask and i > iter_max/4:
            proben_GPU = apply_probe_support_mask(proben_GPU, apeture_mask)
            if opr_active:
                opr_modes_GPU, opr_weights_GPU = orthonormalize_modes(apply_probe_support_mask(opr_modes_GPU, apeture_mask), opr_weights_GPU)
        # Fourier constraints act on the complex object, or on log O = ln A + i*phi (unwrapped phase)
        fft_log = fft_constraint_domain == 'log' and (l2_fft_lambdaTikhonov > 0 or l1_fft_softThreshold > 0 or l0_fft_hardThreshold > 0)
        if fft_log:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)
        fft_GPU = log_object(object_GPU, object_phase_GPU) if fft_log else object_GPU
        if l2_fft_lambdaTikhonov > 0:
            fft_GPU = l2_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l2_fft_lambdaTikhonov).reshape(n_object_state, n_slice, Oy, Ox)
        if l1_fft_softThreshold > 0:
            fft_GPU = l1_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l1_fft_softThreshold).reshape(n_object_state, n_slice, Oy, Ox)
        if l0_fft_hardThreshold > 0:
            fft_GPU = l0_fft_constraint(fft_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, l0_fft_hardThreshold, keep_dc=fft_log).reshape(n_object_state, n_slice, Oy, Ox)
        if fft_log:
            object_phase_GPU = fft_GPU.imag
            object_GPU = torch.exp(fft_GPU)
        else:
            object_GPU = fft_GPU
        if kz_regularization > 0:
            if adaptive_propagator:
                Wz = build_kz_filter(Oy, Ox, n_slice, kz_regularization * slice_thickness / thickness_param.item(), device)
            object_GPU = kz_constraint(object_GPU, Wz)
        if zblur_std > 0:
            if adaptive_propagator:
                z_kernel = build_zblur_kernel(zblur_std, thickness_param.item(), device, object_GPU.dtype)
            object_GPU = zblur_constraint(object_GPU, z_kernel)
        if object_phase_update:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)
        if rh_positive_phase:
            if object_phase_update:
                object_phase_GPU = object_phase_GPU.clamp_min(0)
                object_GPU = object_GPU.abs() * torch.exp(1j * object_phase_GPU)
            else:
                object_GPU = rh_constraint(object_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, rh_hardThreshold=0).reshape(n_object_state, n_slice, Oy, Ox)
        if POA:
            object_GPU = torch.exp(1j * object_phase_GPU) if object_phase_update else POA_constraint(object_GPU)

        if adaptive_propagator:
            with torch.no_grad():
                newton_decrement_history[i] = update_adaptive_propagator_gn(
                    theta_x_map, theta_y_map, thickness_param, prop_tilt_g, prop_tilt_H, prop_tilt_c, prop_thick_sum,
                    s_apc_theta=s_apc_theta if fit_tilt else 0, s_apc_thickness=s_apc_thickness if fit_thickness else 0)

                thickness_history[i] = thickness_param
                tilt_std_history[i] = torch.sqrt(theta_x_map.var(unbiased=False) + theta_y_map.var(unbiased=False))

        time_is = time.time() - time_i0
        speed = 1 / max(time_is, 1e-12)
        process = (i + 1) / iter_max * 100
        aa = "*" * int(process / 10)
        bb = "." * (10 - int(process / 10))
        dur = int(time.time() - start_time)
        time_remain = int((iter_max - i - 1) * time_is)
        dur_h = dur // 3600
        dur_m = (dur - dur_h * 3600) // 60
        dur_s = dur - dur_h * 3600 - dur_m * 60
        time_remain_h = time_remain // 3600
        time_remain_m = (time_remain - time_remain_h * 3600) // 60
        time_remain_s = time_remain - time_remain_h * 3600 - time_remain_m * 60
        print('\rePIE progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})'.format(process, aa, bb, speed, dur_h, dur_m, dur_s, time_remain_h, time_remain_m, time_remain_s), end='')

    print('')
    gpu_time = time.time() - start_time
    if FFT_phase_offset:
        object_GPU = FFT_phase0_offset(object_GPU.reshape(n_obj_2D, Oy, Ox), n_obj_2D, FFT_phase_offset).reshape(n_object_state, n_slice, Oy, Ox)
        print_and_log(f'FFT phase offset of {FFT_phase_offset} rad added to the zero frequency of every object slice (final result)')
        if object_phase_update:
            object_phase_GPU = sync_object_phase(object_GPU, object_phase_GPU)
    ePIE_Obj = np.array(object_GPU.cpu())
    if n_object_state == 1:
        ePIE_Obj = ePIE_Obj[0]
    Obj_phase = None
    if object_phase_update:
        Obj_phase = np.array(object_phase_GPU.cpu())
        if n_object_state == 1:
            Obj_phase = Obj_phase[0]
    ePIE_Prb = np.array(proben_GPU.cpu())
    # Prb_EW = np.array(psi[0][0].cpu())
    Prb_EW = np.array((occupancy_sqrt_5D * psi).sum(dim=(0, 1)).mean(dim=0).cpu())
    ePIE_err = np.array(err.cpu())
    pc_mean_shift = np.array((pc_shift / sy / sx).cpu())
    cbed_comparison = np.stack([amplitudes_patches[0].cpu(), a_psi_fft[0].cpu(), amplitudes_patches[-1].cpu(), a_psi_fft[-1].cpu()])
    posset = np.array(posset_GPU.cpu())

    log_to_file("ePIE progressing: {:^3.0f}%[{}->{}] {:.2f}iter/s ({:0>2}:{:0>2}:{:0>2}<{:0>2}:{:0>2}:{:0>2})".format(process, aa, bb, speed, dur_h, dur_m, dur_s, time_remain_h, time_remain_m, time_remain_s))
    print_and_log(f'ePIE process finished in {gpu_time} s')

    if probe_fit:
        print_and_log('')
        print_and_log('################# probe fitting results ##################')
        probe_fit_results = fit_probe_with_aberration(proben_GPU[0], wavelength, basis, apeture_mask, device=device)
        print_and_log('    Fitted Aberration:')
        for i_aberr, (symbol, name, coeff_m) in enumerate(zip(probe_fit_results['aberration_symbols'], probe_fit_results['aberration_names'], probe_fit_results['coeff_wavefront_m'])):
            print_and_log(f'    {i_aberr:02d}. {symbol:8s} | {name:28s} = {coeff_m.item():+.3e} A')

    app_parameters = None
    if adaptive_propagator:
        app_parameters = {
            'theta_x': theta_x_map.cpu().numpy(),
            'theta_y': theta_y_map.cpu().numpy(),
            'slice_thickness': float(thickness_param.cpu()),
            'thickness_history': thickness_history.cpu().numpy(),
            'tilt_std_history': tilt_std_history.cpu().numpy() * 1000,
            'newton_decrement_history': newton_decrement_history.cpu().numpy(),
            's_apc_theta': s_apc_theta,
            's_apc_thickness': s_apc_thickness,
            'apc_start_iteration': apc_start_iteration,
        }
        if s_apc_thickness > 0:
            print_and_log(f'Optimized Slice Thickness: {app_parameters["slice_thickness"]:.6f} Å')
        if s_apc_theta > 0:
            print_and_log(f'Final Tilt Spatial Std: {app_parameters["tilt_std_history"][-1]:.6f} mrad')
            print_and_log(f'Final Tilt x Spatial Mean: {app_parameters["theta_x"].mean():.6f} mrad')
            print_and_log(f'Final Tilt y Spatial Mean: {app_parameters["theta_y"].mean():.6f} mrad')
        # print_and_log(f'Final Newton Decrement: {app_parameters["newton_decrement_history"][-1]:.3e}')

    opr_parameters = collect_opr_parameters(opr_modes_GPU, opr_weights_GPU, opr_scale_GPU, proben_GPU, sy, sx, n_opr_mode, s_opr, opr_start_iteration, opr_smooth_sigma)
    blur_parameters = collect_cbed_blur_parameters(blur_par, blur_history if cbed_blur_on else None, cbed_blur_model, s_cbed_blur, cbed_blur_start_iteration)

    return ePIE_Obj, ePIE_Prb, Prb_EW, ePIE_err, pc_mean_shift, posset, cbed_comparison, app_parameters, opr_parameters, Obj_phase, blur_parameters




def calculate_iterPtycho_CBED(objectn, proben, posset, pos_ids, Voltage, slice_thickness, k_theta,
                              object_state_occupancy=None,
                              subpixel_position=True,
                              app_parameters=None,
                              opr_parameters=None,
                              blur_parameters=None,
                              device=None,
                              chunk=64,
                              ):
    """CBED intensities (n, dy, dx) calculated from a finished reconstruction at the scan positions pos_ids.

    Same forward model as LSQML_engine / ePIE_engine: mixed-state probe (with the OPR variation of the dominant state
    when opr_parameters is given), sub-pixel shift, multislice propagation (with the local tilts and the optimized slice
    thickness when app_parameters is given), mixed-state object, incoherent sum over all states, effective CBED blur kernel
when blur_parameters is given.
    objectn: (n_slice, Oy, Ox) or (n_object_state, n_slice, Oy, Ox); proben: (n_state, dy, dx) as returned by the engine;
    posset: the (corrected) positions returned by the engine; pos_ids: scan position indices iy*sx + ix.
    """
    if device is None:
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    objectn = np.asarray(objectn)
    if objectn.ndim == 3:
        objectn = objectn[None]
    n_object_state, n_slice, Oy, Ox = objectn.shape
    n_state, dy, dx = proben.shape
    pos_ids = np.asarray(pos_ids, dtype=np.int64)

    row_of = np.empty(int(posset[:, 4].max()) + 1, dtype=np.int64)
    row_of[posset[:, 4].astype(np.int64)] = np.arange(posset.shape[0])
    pos_sel = torch.from_numpy(posset[row_of[pos_ids]].astype(np.float32)).to(device)

    object_GPU = torch.from_numpy(objectn.astype(np.complex64)).to(device)
    proben_GPU = torch.from_numpy(np.asarray(proben).astype(np.complex64)).to(device)
    occupancy_sqrt = None
    if n_object_state > 1:
        occ = np.ones(n_object_state) if object_state_occupancy is None else np.asarray(object_state_occupancy, dtype=np.float64)
        occupancy_sqrt = torch.from_numpy(np.sqrt(occ / occ.sum()).astype(np.float32)).to(device)

    wavelength = calculate_wavelength(Voltage)
    k_theta_GPU = torch.as_tensor(k_theta, dtype=torch.float32, device=device)
    if app_parameters is not None:
        thickness = torch.tensor(float(app_parameters['slice_thickness']), dtype=torch.float32, device=device)
        theta_x_all = torch.as_tensor(app_parameters['theta_x'], dtype=torch.float32, device=device).reshape(-1)
        theta_y_all = torch.as_tensor(app_parameters['theta_y'], dtype=torch.float32, device=device).reshape(-1)
    else:
        propagator = torch.from_numpy(np.fft.fftshift(np.exp(-1j*2*np.pi/wavelength*0.5*slice_thickness*k_theta**2)).astype(np.complex64)).to(device)

    if opr_parameters is not None:
        K = opr_parameters['opr_modes'].shape[0]
        opr_modes = torch.from_numpy(opr_parameters['opr_modes'].astype(np.complex64)).to(device)
        opr_weights = torch.from_numpy(opr_parameters['opr_weights'].reshape(-1, K).astype(np.complex64)).to(device)
        opr_scale = torch.from_numpy(opr_parameters['opr_scale'].reshape(-1).astype(np.float32)).to(device)

    blur_otf = None
    if blur_parameters is not None:
        blur_otf = build_cbed_blur_otf(dy, dx, torch.tensor(blur_parameters['sigma']**2, device=device), torch.tensor(blur_parameters['gamma'], device=device), device)[0]

    y_ind = torch.arange(dy, device=device, dtype=torch.int32)
    x_ind = torch.arange(dx, device=device, dtype=torch.int32)
    out = []
    with torch.no_grad():
        for c0 in range(0, len(pos_ids), chunk):
            pos_block = pos_sel[c0:c0+chunk]
            ids = torch.from_numpy(pos_ids[c0:c0+chunk]).to(device)
            b_size = pos_block.shape[0]
            ind_y = (pos_block[:, 2][:, None, None] + y_ind[None, :, None]).to(dtype=torch.int32)
            ind_x = (pos_block[:, 3][:, None, None] + x_ind[None, None, :]).to(dtype=torch.int32)
            patches = object_GPU[:, :, ind_y, ind_x].transpose(0, 1).unsqueeze(2)
            if app_parameters is not None:
                propagators_block = build_adaptive_propagator(k_theta_GPU, theta_x_all[ids], theta_y_all[ids], thickness, wavelength, dy, dx, device)
            else:
                propagators_block = propagator.unsqueeze(0).expand(b_size, dy, dx)
            ramp = subpixel_ramp(pos_block[:, 2], pos_block[:, 3], dy, dx, device) if subpixel_position else None
            opr_variation = opr_block_variation(opr_modes, opr_weights, opr_scale, ids, proben_GPU[0]) if opr_parameters is not None else None
            psi = build_block_probe(proben_GPU, ramp, b_size, occupancy_sqrt, opr_variation)
            for s in range(n_slice):
                psi = psi * patches[s]
                if s != n_slice - 1:
                    psi = ifft2(fft2(psi, dim=(-2, -1)) * propagators_block, dim=(-2, -1))
            psi_fft = fftshift(fft2(psi, dim=(-2, -1)), dim=(-2, -1))
            I_c = sum_states(psi_fft.abs().pow(2))
            if blur_otf is not None:
                I_c = cbed_blur(I_c, blur_otf).clamp_min(0)
            out.append(I_c.cpu().numpy())
    return np.concatenate(out, axis=0)