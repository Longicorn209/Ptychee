"""
Author: Zeyu Wang
Date: November 2026
Description: "PtyChee run scripts"
"""

from .utils import *
from .findRotate import *
from .iterPtycho import *
from .analPtycho import *
from .iCoM import *
from .acBF import *
from .vSTEM import *
from .dimReduction import *
from .output import *
from .report import ptychee_run, compare_reports, report_section, report_metrics, report_full





@ptychee_run('findRotateFromCurl')
def run_findRotateFromCurl(file, data_4D,
        inner_radius = 0,                        # inner radius for the annular ROI on CBED
        outer_radius = 1,                        # outer radius for the annular ROI on CBED
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """Find the scan rotation angle and flip from the curl of the CoM field.

    Identifies the BF disk, computes the CoM inside the annular ROI (inner_radius, outer_radius in units of the BF disk
    radius), evaluates the mean |curl| for test angles from -89 to 89 degrees with and without flip and plots the curves.
    The best angle and flip are written to the log.
    """
    print_and_log('')
    print_and_log(f'find best rotate angle and flip')
    print_and_log(f'File: {file}')

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)

    g_origin = calcualte_CoM_origin(data_4D, 
                aperture_radius, 
                center_dx, 
                center_dy,
                inner_radius = inner_radius, 
                outer_radius = outer_radius, 
    )

    test_angle_range, mean_curl, mean_curl_flip = curl_curve(
        g_origin, 
        test_angle_range = np.arange(-89.0, 90.0, 1.0), 
    )

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    curl_curve_plot(test_angle_range, mean_curl, mean_curl_flip, save_results=save_results)




@ptychee_run('iCoM')
def run_iCoM(file, data_4D, scan_rotation_angle, scan_flip, 
        inner_radius = 0,                        # inner radius for the annular ROI on CBED
        outer_radius = 10,                       # outer radius for the annular ROI on CBED
        mode = 'iter',                           # 'anal' or 'iter' or 'jacobi'
        n_iter = 500,                            # maximum iteration number for 'iter' (conjugate gradients) or 'jacobi' iCoM
        lr = 5e-2,                               # not used any more ('iter' iCoM uses conjugate gradients), kept for compatibility
        epsilon_iCoM = 1e-3,                     # epsilon for 'anal' iCoM
        HPF_pixel = 0,                           # radius for the low pass filter on 'anal' iCoM
        dCoM_from = 'iCoM',                      # calculating dCoM from 'CoM' or 'iCoM'
        plot_circle = False,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """CoM, iCoM and dCoM imaging of a 4D-STEM dataset.

    The CoM is computed inside the annular ROI, rotated into the scan frame and integrated with mode 'iter'
    (least squares, conjugate gradients), 'jacobi' or 'anal' (Fourier integration); dCoM is computed from 'CoM' or
    'iCoM'. Results are plotted and saved. Returns CoM, iCoM, dCoM.
    """
    print_and_log('')
    print_and_log(f'iCoM')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)
    g = calcualte_CoM_origin(data_4D, aperture_radius, center_dx, center_dy, inner_radius, outer_radius)
    
    CoM = calculate_CoM(g, scan_rotation_angle, scan_flip)
    if mode == 'iter':
        iCoM, loss = iter_iCoM(CoM, lr = lr, n_iter = n_iter)
    elif mode == 'jacobi':
        iCoM, loss = jacobi_iCoM(CoM, n_iter = n_iter) 
    elif mode == 'anal':
        iCoM = anal_iCOM(CoM, epsilon_iCoM = epsilon_iCoM, HPF_pixel = HPF_pixel)
        loss = None

    if dCoM_from == 'CoM':
        dCoM = calculate_dCoM_from_CoM(CoM)
    elif dCoM_from == 'iCoM':
        dCoM = calculate_dCoM_from_iCoM(iCoM)

    g_cir = None
    if plot_circle:
        xx, yy = np.meshgrid(np.arange(128)-64,np.arange(128)-64)
        rr = np.sqrt(xx**2+yy**2)
        XX = -xx * (rr < 64)
        YY = -yy * (rr < 64)
        g_cir = XX + 1j*YY

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    CoM_plot(CoM, g_circle=g_cir, save_results = save_results)
    iCoM_plot(iCoM, loss, save_results = save_results)
    dCoM_plot(dCoM, save_results = save_results)

    return CoM, iCoM, dCoM




@ptychee_run('LSQML')
def run_LSQML(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
        defocus,
        n_state,                                 # probe states number
        n_slice,                                 # object slices number
        slice_thickness,                         # Å, object slice thickness in Å
        iter_max,                                # maximum iteration number
        s_O,                                     # step size for updating Object Function
        s_P,                                     # step size for updating Probe Function
        n_block = None,                          # block number: The CBEDs are divided into n_block blocks for batch computing, must be divisible by the number of scanning positions
        position_clustering = False,             # cluster spatially adjacent scan positions; otherwise, positions are randomly assigned 
        plot_cluster = False,                    # plot position clustering
        BF_threshold = 0.5,                      # for calclulating aperture radius
        forced_aperture_radius = None,           # pixels, force the aperture radius to the given value, set to None if not needed
        noise_model='amplitude',                 # 'amplitude', 'poisson', 'gaussian' or 'anscombe'
        poisson_clip = 'adaptive',               # cap of the Poisson update: 'adaptive' = per detector ring from its mean counts, number C = fixed cap, True = sqrt(I_m/I_c) (biased low at low dose), False = none; if err is NaN use smaller steps
        poisson_start_iteration = 0,             # 'poisson': amplitude updates before this iteration, then the probe is scaled to the counts and Poisson starts, 0 = off
        detector_mask=None,                      # 2D NumPy mask matching the CBED size; 1 = included, 0 = excluded from the calculation      
        e_f = 1e-9,                              # epsilon for reciprocal space updating
        e_g = 1e-1,                              # epsilin for real space updating
        e_LSQ = 5e-1,                            # eplison for LSQ step calculation

        probe_orthog_constr = False,             # orthogonal constraint for mix-state probes
        sorting_probe = True,                    # then the probes are sorted by their energies
        probe_fit = False,                       # fit the pupil phase of the dominant probe state with aberration polynomials (up to 5th order)
        probe_support_mask = False,              # enable probe aperture support constraint or not
        object_all_states = False,               # object update uses all probe states (incoherent sum) instead of state 0 only

        n_object_state = 1,                      # object states number (mixed-state object), 1 = single state
        object_state_occupancy = None,           # occupancies of the object states, None = uniform; a list is normalized to sum 1
        object_state_init_noise = 1e-2,          # rad, random phase std. added to the object states beyond the first to break their symmetry
        object_state_start_iteration = None,     # object states are kept identical (single-state model) before this iteration, then separated
        object_state_coupling = 0,               # 0-1, every iteration pulls the object states towards their occupancy-weighted mean, 0 = off

        s_apc_theta = 0,                         # step of adaptive propagator tilt update, 0 = off
        s_apc_thickness = 0,                     # step of adaptive propagator slice thickness update, 0 = off
        apc_start_iteration = None,              # adaptive propagator update start from this iteration

        s_position_correction = 0,               # step of position correction
        pc_start_iteration = None,               # position correction start from this iteration
        pc_interval = 5,                         # after pc_start_iteration the scan positions are updated once every pc_interval iterations
        subpixel_position = True,                # shift the probe by the sub-pixel part of the scan position; keep True for position correction

        n_opr_mode = 0,                          # number of orthogonal probe relaxation (OPR) modes of the dominant probe state, 0 = off
        s_opr = 0.5,                             # step of OPR update
        opr_start_iteration = None,              # OPR start from this iteration
        opr_smooth_sigma = 0,                    # scan pixels, Gaussian smoothing of the OPR weights over the scan, 0 = off

        s_cbed_blur = 0,                         # step of the effective CBED blur kernel fit, 0 = off
        cbed_blur_model = 'gaussian',            # fitted blur kernel: 'gaussian', 'lorentzian' or 'voigt' (Gaussian convolved with Lorentzian)
        cbed_blur_sigma = 0,                     # detector pixels, Gaussian std. of the blur kernel (start value if fitted, else fixed)
        cbed_blur_gamma = 0,                     # detector pixels, Lorentzian width of the blur kernel (start value if fitted, else fixed)
        cbed_blur_start_iteration = None,        # blur kernel fit start from this iteration

        Obj_pad = 10,                            # pad zero to the object function in x and y dimensions
        POA = False,                             # phase object approximation constraint 
        l2_fft_lambdaTikhonov = 0,               # Tikhonov constraint on object (l2 constraint on object FFT)
        l1_fft_softThreshold = 0,                # soft threshold for sparse constraint on object FFT
        l0_fft_hardThreshold = 0,                # hard threshold for sparse constraint on object FFT
        kz_regularization = 0,                   # kz constraint for the 'missing cone problem'
        zblur_std = 0,                           # Å, z direction Gaussian blur standard deviation in Å
        rh_positive_phase = False,               # rh constraint: If True, all negative values in the phase result are clipped
        FFT_phase_offset = None,                 # rad, phase offset added once to the zero frequency of every slice of the final object (to remove the donut shape), None = off
        object_phase_update = False,             # update the object phase directly (chain rule on O = A exp(i phi)), the phase is not wrapped into +-pi
        fft_constraint_domain = 'complex',       # 'complex': L2/L1/L0 FFT constraints act on the complex object O, 'log': on log O = ln|O| + i*phase with the unwrapped phase (needs object_phase_update = True)

        resume_dir = None,                       # continue from the object, probe and corrected positions in this result directory, e.g. 'results/20261223_120000'; results are saved there again
        random_seed = None,                      # seed of the random block order and of the object state noise, for repeatable runs, None = not fixed
        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"

        plot_and_save_err = True,
        plot_and_save_LSQ_step = False,
        plot_and_save_CBED_comparison = False,
        plot_and_save_object = True,
        plot_and_save_probe = True,
        show_probe_comparison = False, 
        show_proben_Phase = False, 
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        report_cbed_grid = 0,                    # optional CBED picker of a 'full' report: measured vs calculated CBED on a report_cbed_grid x report_cbed_grid grid of scan positions (e.g. 12, adds ~10-20 MB), 0 = off
        max_grid_slices = 16,                    # the object figures with one panel per slice are only made up to this number of slices (all slices are in the report)
):
    """Full LSQML iterative ptychography workflow.

    Identifies the BF disk and calibration, initializes the scan positions, the (mixed-state) probe and the
    (mixed-state) multislice object, runs LSQML_engine with the given options and saves / plots all results.
    The comments in the signature describe every option. Returns the reconstructed object and probe.
    """
    print_and_log('')
    print_and_log(f'LSQML')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    print_and_log(f'defocus: {defocus} Å')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')
    
    data_shape = data_4D.shape

    paCBED, aperture_radius, *_ = PACBED_identify(data_4D, BF_threshold, forced_aperture_radius = forced_aperture_radius)
    reciprocalSpace_pixel_size = calculate_recipro_pixeSize(Voltage, alpha, aperture_radius)
    ptycho_move = calculate_iterPtycho_move(reciprocalSpace_pixel_size, scan_step, data_shape)
    posset = initialize_iterPtycho_patch_position(data_shape, scan_rotation_angle, scan_flip, ptycho_move, Obj_pad = Obj_pad)

    proben0, k_theta = initialize_iterPtycho_probe_mixstates(paCBED, reciprocalSpace_pixel_size, Voltage, defocus, n_state)
    objectn = inialize_iterPtycho_object_multislice(data_shape, posset, n_slice, Obj_pad = Obj_pad)
    objectn, object_state_occupancy = initialize_iterPtycho_object_mixstates(objectn, n_object_state, occupancy = object_state_occupancy, init_noise = object_state_init_noise)
    posset_start = posset
    if resume_dir is not None:
        posset_start, proben0, objectn, states_loaded = load_iterPtycho_results(resume_dir, posset, proben0, objectn, scan_rotation_angle, scan_flip)
        if states_loaded and object_state_start_iteration is None:
            object_state_start_iteration = 0      # the object states are already separated

    LSQML_results = LSQML_engine(iter_max, s_O, s_P,
                data_4D, Voltage, alpha, aperture_radius,
                posset_start, proben0, objectn, slice_thickness, k_theta,
                device = device,
                n_block = n_block,
                position_clustering = position_clustering,
                plot_cluster = plot_cluster,
                noise_model = noise_model,
                poisson_clip = poisson_clip,
                poisson_start_iteration = poisson_start_iteration,
                detector_mask = detector_mask,
                e_f = e_f,
                e_g = e_g,
                e_LSQ = e_LSQ,
                probe_orthog_constr = probe_orthog_constr,
                sorting_probe = sorting_probe,
                probe_fit = probe_fit,
                probe_support_mask = probe_support_mask,
                object_all_states = object_all_states,
                object_state_occupancy = object_state_occupancy,
                object_state_start_iteration = object_state_start_iteration,
                object_state_init_noise = object_state_init_noise,
                object_state_coupling = object_state_coupling,
                s_apc_theta = s_apc_theta,
                s_apc_thickness = s_apc_thickness,
                apc_start_iteration = apc_start_iteration,
                s_position_correction = s_position_correction,
                pc_start_iteration = pc_start_iteration,
                pc_interval=pc_interval,
                subpixel_position = subpixel_position,
                n_opr_mode = n_opr_mode,
                s_opr = s_opr,
                opr_start_iteration = opr_start_iteration,
                opr_smooth_sigma = opr_smooth_sigma,
                s_cbed_blur = s_cbed_blur,
                cbed_blur_model = cbed_blur_model,
                cbed_blur_sigma = cbed_blur_sigma,
                cbed_blur_gamma = cbed_blur_gamma,
                cbed_blur_start_iteration = cbed_blur_start_iteration,
                POA = POA,
                l2_fft_lambdaTikhonov = l2_fft_lambdaTikhonov,
                l1_fft_softThreshold = l1_fft_softThreshold,
                l0_fft_hardThreshold = l0_fft_hardThreshold,
                kz_regularization = kz_regularization,
                zblur_std = zblur_std,
                rh_positive_phase = rh_positive_phase,
                FFT_phase_offset = FFT_phase_offset,
                object_phase_update = object_phase_update,
                fft_constraint_domain = fft_constraint_domain,
                random_seed = random_seed,
    )
    LSQML_Obj, LSQML_Prb, Prb_EW, LSQML_err, Obj_LSQ_step, Prb_LSQ_step, pc_mean_shift, posset_pc, cbed_comparison, app_parameters, opr_parameters, LSQML_Obj_phase, blur_parameters = LSQML_results

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    report_metrics(final_error=float(LSQML_err[-1]), iterations=iter_max, aperture_radius_px=aperture_radius, object_pixel_size_A=scan_step/ptycho_move,
                   object_shape=list(LSQML_Obj.shape), probe_states=n_state, slices=n_slice)
    report_section('Convergence')
    if plot_and_save_err:
        iter_error_plot(LSQML_err, save_results=save_results, resumed=resume_dir is not None)
    if plot_and_save_LSQ_step:
        iterPtycho_LSQ_step_plot(Obj_LSQ_step, Prb_LSQ_step, save_results=save_results)
    if plot_and_save_CBED_comparison:
        iterPtycho_CBED_comparison_plot(cbed_comparison, save_results=save_results)
    report_section('Object')
    if plot_and_save_object:
        if s_apc_thickness:
            slice_thickness = app_parameters["slice_thickness"]
        if n_object_state > 1:
            iterPtycho_objStates_plot(LSQML_Obj, object_state_occupancy, scan_rotation_angle, scan_flip, ptycho_move, data_shape, save_results=save_results, phase_unwrapped=LSQML_Obj_phase)
            iterPtycho_objFunc_plot(np.tensordot(object_state_occupancy, LSQML_Obj, axes=1), scan_rotation_angle, scan_flip, ptycho_move, data_shape, slice_thickness, save_results=save_results, max_grid_slices=max_grid_slices, pixel_size=scan_step/ptycho_move,
                                    phase_unwrapped=None if LSQML_Obj_phase is None else np.tensordot(object_state_occupancy, LSQML_Obj_phase, axes=1))
        else:
            iterPtycho_objFunc_plot(LSQML_Obj, scan_rotation_angle, scan_flip, ptycho_move, data_shape, slice_thickness, save_results=save_results, max_grid_slices=max_grid_slices, pixel_size=scan_step/ptycho_move, phase_unwrapped=LSQML_Obj_phase)
    report_section('Probe')
    if plot_and_save_probe:
        iterPtycho_proben_plot(LSQML_Prb, proben0, Prb_EW, scan_rotation_angle, scan_flip, data_shape, show_probe_comparison=show_probe_comparison, show_proben_Phase=show_proben_Phase, save_results=save_results)
    if n_opr_mode and opr_parameters is not None:
        opr_plot(opr_parameters, scan_rotation_angle, scan_flip, data_shape, save_results=save_results)
    if s_position_correction:
        report_section('Position correction')
        position_correction_plot(scan_rotation_angle, scan_flip, pc_mean_shift, posset_pc, posset, save_results=save_results, data_shape=data_shape, pixel_size=scan_step/ptycho_move)
    if s_apc_theta or s_apc_thickness:
        report_section('Adaptive propagator')
        adaptive_propagator_plot(app_parameters, save_results=save_results)
    if s_apc_theta:
        tilt_map_plot(app_parameters, save_results=save_results)
    if report_full() and report_cbed_grid:
        report_section('Measured vs calculated CBED')
        sy, sx = data_shape[:2]
        iy, ix = np.meshgrid(np.unique(np.linspace(0, sy - 1, report_cbed_grid).round().astype(int)), np.unique(np.linspace(0, sx - 1, report_cbed_grid).round().astype(int)), indexing='ij')
        iy, ix = iy.ravel(), ix.ravel()
        cbed_calculated = calculate_iterPtycho_CBED(LSQML_Obj, LSQML_Prb, posset_pc, iy * sx + ix, Voltage, slice_thickness, k_theta,
                                                  object_state_occupancy = object_state_occupancy,
                                                  subpixel_position = subpixel_position,
                                                  app_parameters = app_parameters,
                                                  opr_parameters = opr_parameters if n_opr_mode else None,
                                                  blur_parameters = blur_parameters,
                                                  device = device)
        cbed_measured = np.maximum(data_4D[iy, ix], 0) * (1 if detector_mask is None else detector_mask)
        CBED_picker_report(data_4D.sum(axis=(2, 3)), iy, ix, cbed_measured, cbed_calculated * (1 if detector_mask is None else detector_mask))

    return LSQML_Obj, LSQML_Prb




@ptychee_run('ePIE')
def run_ePIE(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
        defocus,
        n_state,                                 # probe states number
        n_slice,                                 # object slices number
        slice_thickness,                         # Å, object slice thickness in Å
        iter_max,                                # maximum iteration number
        s_O,                                     # step size for updating Object Function
        s_P,                                     # step size for updating Probe Function
        n_block = None,                          # block number: The CBEDs are divided into n_block blocks for batch computing, must be divisible by the number of scanning positions
        position_clustering = False,             # cluster spatially adjacent scan positions; otherwise, positions are randomly assigned 
        plot_cluster = False,                    # plot position clustering
        BF_threshold = 0.5,                      # for calclulating aperture radius
        forced_aperture_radius = None,           # pixels, force the aperture radius to the given value, set to None if not needed
        noise_model='amplitude',                 # 'amplitude', 'poisson', 'gaussian' or 'anscombe'
        poisson_clip = 'adaptive',               # cap of the Poisson update: 'adaptive' = per detector ring from its mean counts, number C = fixed cap, True = sqrt(I_m/I_c) (biased low at low dose), False = none; if err is NaN use smaller steps
        poisson_start_iteration = 0,             # 'poisson': amplitude updates before this iteration, then the probe is scaled to the counts and Poisson starts, 0 = off
        detector_mask=None,                      # 2D NumPy mask matching the CBED size; 1 = included, 0 = excluded from the calculation
        e_f = 1e-9,                              # epsilon for reciprocal space updating
        alpha_O = 0,                             # Alpha for rPIE Object; default is 0, which corresponds to ePIE
        alpha_P = 0,                             # Alpha for rPIE Probe; default is 0, which corresponds to ePIE
        
        probe_orthog_constr = False,             # orthogonal constraint for mix-state probes
        sorting_probe = True,                    # then the probes are sorted by their energies
        probe_fit = False,                       # fit the pupil phase of the dominant probe state with aberration polynomials (up to 5th order)
        probe_support_mask = False,              # enable probe aperture support constraint or not
        object_all_states = False,               # object update uses all probe states (incoherent sum) instead of state 0 only

        n_object_state = 1,                      # object states number (mixed-state object), 1 = single state
        object_state_occupancy = None,           # occupancies of the object states, None = uniform; a list is normalized to sum 1
        object_state_init_noise = 1e-2,          # rad, random phase std. added to the object states beyond the first to break their symmetry
        object_state_start_iteration = None,     # object states are kept identical (single-state model) before this iteration, then separated
        object_state_coupling = 0,               # 0-1, every iteration pulls the object states towards their occupancy-weighted mean, 0 = off

        s_apc_theta = 0,                         # step of adaptive propagator tilt update, 0 = off
        s_apc_thickness = 0,                     # step of adaptive propagator slice thickness update, 0 = off
        apc_start_iteration = None,              # adaptive propagator update start from this iteration

        s_position_correction = 0,               # step of position correction
        pc_start_iteration = None,               # position correction start from this iteration
        pc_interval = 5,                         # after pc_start_iteration the scan positions are updated once every pc_interval iterations
        subpixel_position = True,                # shift the probe by the sub-pixel part of the scan position; keep True for position correction

        n_opr_mode = 0,                          # number of orthogonal probe relaxation (OPR) modes of the dominant probe state, 0 = off
        s_opr = 0.5,                             # step of OPR update
        opr_start_iteration = None,              # OPR start from this iteration
        opr_smooth_sigma = 0,                    # scan pixels, Gaussian smoothing of the OPR weights over the scan, 0 = off

        s_cbed_blur = 0,                         # step of the effective CBED blur kernel fit, 0 = off
        cbed_blur_model = 'gaussian',            # fitted blur kernel: 'gaussian', 'lorentzian' or 'voigt' (Gaussian convolved with Lorentzian)
        cbed_blur_sigma = 0,                     # detector pixels, Gaussian std. of the blur kernel (start value if fitted, else fixed)
        cbed_blur_gamma = 0,                     # detector pixels, Lorentzian width of the blur kernel (start value if fitted, else fixed)
        cbed_blur_start_iteration = None,        # blur kernel fit start from this iteration

        Obj_pad = 10,                            # pad zero to the object function in x and y dimensions
        POA = False,                             # phase object approximation constraint 
        l2_fft_lambdaTikhonov = 0,               # Tikhonov constraint on object (l2 constraint on object FFT)
        l1_fft_softThreshold = 0,                # soft threshold for sparse constraint on object FFT
        l0_fft_hardThreshold = 0,                # hard threshold for sparse constraint on object FFT
        kz_regularization = 0,                   # kz constraint for the 'missing cone problem'
        zblur_std = 0,                           # Å, z direction Gaussian blur standard deviation in Å
        rh_positive_phase = False,               # rh constraint: If True, all negative values in the phase result are clipped
        FFT_phase_offset = None,                 # rad, phase offset added once to the zero frequency of every slice of the final object (to remove the donut shape), None = off
        object_phase_update = False,             # update the object phase directly (chain rule on O = A exp(i phi)), the phase is not wrapped into +-pi
        fft_constraint_domain = 'complex',       # 'complex': L2/L1/L0 FFT constraints act on the complex object O, 'log': on log O = ln|O| + i*phase with the unwrapped phase (needs object_phase_update = True)

        resume_dir = None,                       # continue from the object, probe and corrected positions in this result directory, e.g. 'results/20261223_120000'; results are saved there again
        random_seed = None,                      # seed of the random block order and of the object state noise, for repeatable runs, None = not fixed
        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"

        plot_and_save_err = True,
        plot_and_save_CBED_comparison = False,
        plot_and_save_object = True,
        plot_and_save_probe = True,
        show_probe_comparison = False, 
        show_proben_Phase = False, 
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        report_cbed_grid = 0,                    # optional CBED picker of a 'full' report: measured vs calculated CBED on a report_cbed_grid x report_cbed_grid grid of scan positions (e.g. 12, adds ~10-20 MB), 0 = off
        max_grid_slices = 16,                    # the object figures with one panel per slice are only made up to this number of slices (all slices are in the report)
):
    """Full ePIE / rPIE iterative ptychography workflow.

    Same steps as run_LSQML with ePIE_engine (alpha_O, alpha_P > 0 give rPIE).
    The comments in the signature describe every option. Returns the reconstructed object and probe.
    """
    print_and_log('')
    print_and_log(f'ePIE')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    print_and_log(f'defocus: {defocus} Å')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')
    
    data_shape = data_4D.shape

    paCBED, aperture_radius, *_ = PACBED_identify(data_4D, BF_threshold, forced_aperture_radius = forced_aperture_radius)
    reciprocalSpace_pixel_size = calculate_recipro_pixeSize(Voltage, alpha, aperture_radius)
    ptycho_move = calculate_iterPtycho_move(reciprocalSpace_pixel_size, scan_step, data_shape)
    posset = initialize_iterPtycho_patch_position(data_shape, scan_rotation_angle, scan_flip, ptycho_move, Obj_pad = Obj_pad)

    proben0, k_theta = initialize_iterPtycho_probe_mixstates(paCBED, reciprocalSpace_pixel_size, Voltage, defocus, n_state)
    objectn = inialize_iterPtycho_object_multislice(data_shape, posset, n_slice, Obj_pad = Obj_pad)
    objectn, object_state_occupancy = initialize_iterPtycho_object_mixstates(objectn, n_object_state, occupancy = object_state_occupancy, init_noise = object_state_init_noise)
    posset_start = posset
    if resume_dir is not None:
        posset_start, proben0, objectn, states_loaded = load_iterPtycho_results(resume_dir, posset, proben0, objectn, scan_rotation_angle, scan_flip)
        if states_loaded and object_state_start_iteration is None:
            object_state_start_iteration = 0      # the object states are already separated

    ePIE_results = ePIE_engine(iter_max, s_O, s_P,
                data_4D, Voltage, alpha, aperture_radius, 
                posset_start, proben0, objectn, slice_thickness, k_theta,
                device = device,
                n_block = n_block, 
                position_clustering = position_clustering, 
                plot_cluster = plot_cluster,
                noise_model = noise_model,
                poisson_clip = poisson_clip,
                poisson_start_iteration = poisson_start_iteration,
                detector_mask = detector_mask,
                e_f = e_f,
                alpha_O=alpha_O,
                alpha_P=alpha_P,
                probe_orthog_constr = probe_orthog_constr,
                sorting_probe = sorting_probe,
                probe_fit = probe_fit,
                probe_support_mask = probe_support_mask,
                object_all_states = object_all_states,
                object_state_occupancy = object_state_occupancy,
                object_state_start_iteration = object_state_start_iteration,
                object_state_init_noise = object_state_init_noise,
                object_state_coupling = object_state_coupling,
                s_apc_theta = s_apc_theta,
                s_apc_thickness = s_apc_thickness,
                apc_start_iteration = apc_start_iteration,
                s_position_correction = s_position_correction,
                pc_start_iteration = pc_start_iteration,
                pc_interval=pc_interval,
                subpixel_position = subpixel_position,
                n_opr_mode = n_opr_mode,
                s_opr = s_opr,
                opr_start_iteration = opr_start_iteration,
                opr_smooth_sigma = opr_smooth_sigma,
                s_cbed_blur = s_cbed_blur,
                cbed_blur_model = cbed_blur_model,
                cbed_blur_sigma = cbed_blur_sigma,
                cbed_blur_gamma = cbed_blur_gamma,
                cbed_blur_start_iteration = cbed_blur_start_iteration,
                POA = POA,
                l2_fft_lambdaTikhonov = l2_fft_lambdaTikhonov,
                l1_fft_softThreshold = l1_fft_softThreshold,
                l0_fft_hardThreshold = l0_fft_hardThreshold,
                kz_regularization = kz_regularization,
                zblur_std = zblur_std,
                rh_positive_phase = rh_positive_phase,
                FFT_phase_offset = FFT_phase_offset,
                object_phase_update = object_phase_update,
                fft_constraint_domain = fft_constraint_domain,
                random_seed = random_seed,
    )
    ePIE_Obj, ePIE_Prb, Prb_EW, ePIE_err, pc_mean_shift, posset_pc, cbed_comparison, app_parameters, opr_parameters, ePIE_Obj_phase, blur_parameters = ePIE_results

    print(Prb_EW.shape)

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    report_metrics(final_error=float(ePIE_err[-1]), iterations=iter_max, aperture_radius_px=aperture_radius, object_pixel_size_A=scan_step/ptycho_move,
                   object_shape=list(ePIE_Obj.shape), probe_states=n_state, slices=n_slice)
    report_section('Convergence')
    if plot_and_save_err:
        iter_error_plot(ePIE_err, save_results=save_results, resumed=resume_dir is not None)
    if plot_and_save_CBED_comparison:
        iterPtycho_CBED_comparison_plot(cbed_comparison, save_results=save_results)
    report_section('Object')
    if plot_and_save_object:
        if s_apc_thickness:
            slice_thickness = app_parameters["slice_thickness"]
        if n_object_state > 1:
            iterPtycho_objStates_plot(ePIE_Obj, object_state_occupancy, scan_rotation_angle, scan_flip, ptycho_move, data_shape, save_results=save_results, phase_unwrapped=ePIE_Obj_phase)
            iterPtycho_objFunc_plot(np.tensordot(object_state_occupancy, ePIE_Obj, axes=1), scan_rotation_angle, scan_flip, ptycho_move, data_shape, slice_thickness, save_results=save_results, max_grid_slices=max_grid_slices, pixel_size=scan_step/ptycho_move,
                                    phase_unwrapped=None if ePIE_Obj_phase is None else np.tensordot(object_state_occupancy, ePIE_Obj_phase, axes=1))
        else:
            iterPtycho_objFunc_plot(ePIE_Obj, scan_rotation_angle, scan_flip, ptycho_move, data_shape, slice_thickness, save_results=save_results, max_grid_slices=max_grid_slices, pixel_size=scan_step/ptycho_move, phase_unwrapped=ePIE_Obj_phase)
    report_section('Probe')
    if plot_and_save_probe:
        iterPtycho_proben_plot(ePIE_Prb, proben0, Prb_EW, scan_rotation_angle, scan_flip, data_shape, show_probe_comparison=show_probe_comparison, show_proben_Phase=show_proben_Phase, save_results=save_results)
    if n_opr_mode and opr_parameters is not None:
        opr_plot(opr_parameters, scan_rotation_angle, scan_flip, data_shape, save_results=save_results)
    if s_position_correction:
        report_section('Position correction')
        position_correction_plot(scan_rotation_angle, scan_flip, pc_mean_shift, posset_pc, posset, save_results=save_results, data_shape=data_shape, pixel_size=scan_step/ptycho_move)
    if s_apc_theta or s_apc_thickness:
        report_section('Adaptive propagator')
        adaptive_propagator_plot(app_parameters, save_results=save_results)
    if s_apc_theta:
        tilt_map_plot(app_parameters, save_results=save_results)
    if report_full() and report_cbed_grid:
        report_section('Measured vs calculated CBED')
        sy, sx = data_shape[:2]
        iy, ix = np.meshgrid(np.unique(np.linspace(0, sy - 1, report_cbed_grid).round().astype(int)), np.unique(np.linspace(0, sx - 1, report_cbed_grid).round().astype(int)), indexing='ij')
        iy, ix = iy.ravel(), ix.ravel()
        cbed_calculated = calculate_iterPtycho_CBED(ePIE_Obj, ePIE_Prb, posset_pc, iy * sx + ix, Voltage, slice_thickness, k_theta,
                                                  object_state_occupancy = object_state_occupancy,
                                                  subpixel_position = subpixel_position,
                                                  app_parameters = app_parameters,
                                                  opr_parameters = opr_parameters if n_opr_mode else None,
                                                  blur_parameters = blur_parameters,
                                                  device = device)
        cbed_measured = np.maximum(data_4D[iy, ix], 0) * (1 if detector_mask is None else detector_mask)
        CBED_picker_report(data_4D.sum(axis=(2, 3)), iy, ix, cbed_measured, cbed_calculated * (1 if detector_mask is None else detector_mask))

    return ePIE_Obj, ePIE_Prb




@ptychee_run('WDD')
def run_WDD(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip, 
        defocus,                                 # Å, a number: one reconstruction | a list / array: defocus section series (the FFT along p is done only once)
        epsilon_WDD = 0.1,                       # epsilon for calculating WDD
        plot_FFT = False,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        max_grid_slices = 16,                    # a defocus series is drawn as one figure panel per defocus only up to this number (all are in the report)
):
    """WDD ptychography workflow: calibration, WDD_engine and plots.

    defocus: Å, a number gives one reconstruction, a list/array a defocus series. Returns the complex object
    (sy, sx), or (n_defocus, sy, sx) for a series.
    """
    defocus_list = np.atleast_1d(np.asarray(defocus, dtype=float)).ravel()
    is_series = len(defocus_list) > 1

    print_and_log('')
    print_and_log(f'WDD')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    if is_series:
        print_and_log(f'defocus: {defocus_list.tolist()} Å')
    else:
        print_and_log(f'defocus: {float(defocus_list[0])} Å')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')
    
    data_shape = data_4D.shape

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)
    pPrime_pixel_size_dy, pPrime_pixel_size_dx = calculate_pPrime_calibration(scan_step, data_shape)
    reciprocalSpace_pixel_size = calculate_recipro_pixeSize(Voltage, alpha, aperture_radius)

    obj_fft, obj = WDD_engine(data_4D, 
               pPrime_pixel_size_dy, 
               pPrime_pixel_size_dx, 
               center_dy, 
               center_dx, 
               scan_rotation_angle, 
               scan_flip, 
               aperture_radius, 
               reciprocalSpace_pixel_size, 
               Voltage, 
               defocus_list if is_series else float(defocus_list[0]),
               epsilon_WDD = epsilon_WDD,
               )
    
    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    if is_series:
        WDD_series_plot(obj_fft, obj, defocus_list, plot_FFT = plot_FFT, save_results=save_results, max_grid_slices=max_grid_slices)
        return obj

    WDD_plot(obj_fft, obj, plot_FFT=plot_FFT, save_results=save_results)
    return obj




@ptychee_run('SSB')
def run_SSB(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
        plot_FFT = False,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """SSB ptychography workflow: calibration, SSB_engine and plots. Returns the complex object (sy, sx)."""
    print_and_log('')
    print_and_log(f'SSB')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')
    
    data_shape = data_4D.shape

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)
    pPrime_pixel_size_dy, pPrime_pixel_size_dx = calculate_pPrime_calibration(scan_step, data_shape)
    reciprocalSpace_pixel_size = calculate_recipro_pixeSize(Voltage, alpha, aperture_radius)

    obj_fft, obj = SSB_engine(data_4D, 
               pPrime_pixel_size_dy, 
               pPrime_pixel_size_dx, 
               center_dy, 
               center_dx, 
               scan_rotation_angle, 
               scan_flip, 
               aperture_radius, 
               reciprocalSpace_pixel_size, 
               )
    
    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    SSB_plot(obj_fft, obj, plot_FFT=plot_FFT, save_results=save_results)

    return obj




@ptychee_run('LINV3D')
def run_LINV3D(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
        defocus,                                 # Å, z coordinate of the first (top) reconstructed slice; z = 0 is the focal plane, overfocus > 0
        thickness,                               # Å, depth range t' to be reconstructed, should appreciably exceed the specimen thickness
        n_slice = None,                          # slice number, None: Nyquist sampling N_z = ceil(t' * lambda * k0^2)
        ctf_mode = 'thick',                      # 'thick': CTF averaged over the slab of every slice; 'thin': delta planes
        noise_normalization = True,              # normalize by the noise transfer function (applied before the truncated solution)
        rcond = 1e-6,                            # relative singular value cutoff of the least-squares solution (truncated SVD)
        qz_margin = 0,                           # keep q_z beyond the information limit by this many q_z steps
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        max_grid_slices = 16,                    # the slices are drawn as one figure panel per slice only up to this number (all slices are in the report)
):
    """3D LINV workflow: calibration, LINV3D_engine and plots. Returns the slices (n_slice, sy, sx) and their depths z_list (Å)."""
    print_and_log('')
    print_and_log(f'3D LINV')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    print_and_log(f'defocus: {defocus} Å')
    print_and_log(f'thickness: {thickness} Å')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')
    
    data_shape = data_4D.shape

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)
    pPrime_pixel_size_dy, pPrime_pixel_size_dx = calculate_pPrime_calibration(scan_step, data_shape)
    reciprocalSpace_pixel_size = calculate_recipro_pixeSize(Voltage, alpha, aperture_radius)

    obj_fft, obj, z_list = LINV3D_engine(data_4D, 
               pPrime_pixel_size_dy, 
               pPrime_pixel_size_dx, 
               center_dy, 
               center_dx, 
               scan_rotation_angle, 
               scan_flip, 
               aperture_radius, 
               reciprocalSpace_pixel_size, 
               Voltage, 
               defocus,
               thickness,
               n_slice = n_slice,
               ctf_mode = ctf_mode,
               noise_normalization = noise_normalization,
               rcond = rcond,
               qz_margin = qz_margin,
               )
    
    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    LINV3D_plot(obj_fft, obj, z_list, save_results=save_results, max_grid_slices=max_grid_slices)

    return obj, z_list




@ptychee_run('acBF')
def run_acBF(file, data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
        defocus = None,                          # aberrations=None: the defocus used | aberrations='fit': initial guess for the fit | aberrations=dict: not needed
        inner_radius = 0,                        # inner radius for the annular ROI on CBED
        outer_radius = 1,                        # outer radius for the annular ROI on CBED
        BF_padding = 30,
        ctf_correction = 'pre',                  # None: tcBF | 'pre': per-pixel correction before summation (acBF) | 'post': global filter after summation
        ctf_method = 'wiener',                   # only used when ctf_correction='post': 'wiener' / 'phase_flip'
        ctf_eps = 0.05,                          # only used when ctf_correction='post' and ctf_method='wiener'
        contrast_reverse = False,
        aberrations = None,                      # None: defocus only | 'fit': fit the aberrations from the shift map (fit results are plotted) | dict: coefficients returned by fit_aberrations
        defocus_override = None,                 # Å, replace the defocus term (fitted or given) by this value; a list / array reconstructs a defocus section series (the fit is done only once)
        fit_options = None,                      # dict of keyword arguments of fit_aberrations, e.g. dict(fit_order=2, qmax=0.4), only used when aberrations='fit'
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        max_grid_slices = 16,                    # a defocus series is drawn as one figure panel per defocus only up to this number (all are in the report)
):
    """Tilt-corrected / aberration-corrected bright-field (tcBF / acBF) workflow.

    aberrations=None uses defocus only, 'fit' fits the aberrations from the BF shift map once (plotted), a dict gives
    the coefficients. ctf_correction: None (tcBF), 'pre' (per-pixel correction before summation) or 'post' (global
    filter). A list/array defocus_override reconstructs a defocus series.
    Returns the aligned BF image, or (series, defocus_list) for a series.
    """
    print_and_log('')
    print_and_log(f'acBF')
    print_and_log(f'File: {file}')
    print_and_log('')
    print_and_log(f'################ Experimental Information ################')
    print_and_log(f'Voltage: {Voltage} kV')
    print_and_log(f'Alpha: {alpha} rad')
    print_and_log(f'scan step: {scan_step} Å/pixel')
    if aberrations is None:
        print_and_log(f'aberrations: defocus only, defocus = {defocus} Å')
    elif isinstance(aberrations, str):
        print_and_log(f'aberrations: fitted from the shift map, initial defocus = {defocus} Å, fit_options = {fit_options}')
    else:
        print_and_log(f'aberrations: given coefficients')
    if defocus_override is not None:
        print_and_log(f'defocus override: {defocus_override} Å')
    print_and_log(f'scan rotation angle: {scan_rotation_angle} degrees')
    print_and_log(f'scan flip x: {scan_flip}')

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)

    if isinstance(aberrations, str) and aberrations == 'fit':
        # fit only once, the fitted aberrations are reused for every defocus
        aberrations, fit_info = fit_aberrations(data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
                    aperture_radius,
                    center_dx,
                    center_dy,
                    defocus = defocus,
                    return_info = True,
                    **(fit_options or {}),
                    )

        print_and_log('')
        print_and_log(f'################### Saving and Ploting ###################')
        aberration_fit_plot(fit_info, save_results=save_results)

    defocus_list = None if defocus_override is None else np.asarray(defocus_override, dtype=float).ravel()

    if defocus_list is None or len(defocus_list) == 1:
        Aligned_BF = acBF(data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
                    aperture_radius,
                    center_dx,
                    center_dy,
                    defocus = defocus,
                    inner_radius = inner_radius,
                    outer_radius = outer_radius,
                    BF_padding = BF_padding,
                    ctf_correction = ctf_correction,
                    ctf_method = ctf_method,
                    ctf_eps = ctf_eps,
                    contrast_reverse = contrast_reverse,
                    aberrations = aberrations,
                    defocus_override = None if defocus_list is None else float(defocus_list[0]),
                    )

        print_and_log('')
        print_and_log(f'################### Saving and Ploting ###################')
        aligned_BF_plot(Aligned_BF, name='acBF', save_results=save_results)

        return Aligned_BF

    Aligned_BF_series = []
    for i, defocus_i in enumerate(defocus_list):
        print_and_log('')
        print_and_log(f'defocus section {i+1}/{len(defocus_list)}: {defocus_i} Å')

        Aligned_BF_series.append(acBF(data_4D, Voltage, alpha, scan_step, scan_rotation_angle, scan_flip,
                    aperture_radius,
                    center_dx,
                    center_dy,
                    defocus = defocus,
                    inner_radius = inner_radius,
                    outer_radius = outer_radius,
                    BF_padding = BF_padding,
                    ctf_correction = ctf_correction,
                    ctf_method = ctf_method,
                    ctf_eps = ctf_eps,
                    contrast_reverse = contrast_reverse,
                    aberrations = aberrations,
                    defocus_override = defocus_i,
                    ))
    Aligned_BF_series = np.stack(Aligned_BF_series)

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    aligned_BF_series_plot(Aligned_BF_series, defocus_list, name='acBF', save_results=save_results, max_grid_slices=max_grid_slices)

    return Aligned_BF_series, defocus_list




@ptychee_run('vSTEM')
def run_vSTEM(file, data_4D,
        radius_list = [ [0, 1],
                        [0, 0.5],
                        [0.5, 1],
                        [1, 2],
                        [1, 3],
                        [2, 3],
                       ],                        # list of inner of outer radiuses for the annular ROIs on CBED
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
        report_virtual_detector = False,         # optional interactive virtual detector (free inner / outer radius) in a 'full' report, adds the ring images (several MB)
):
    """Virtual STEM workflow: identifies the BF disk, computes and plots one image per (inner, outer) radius pair of radius_list.

    Returns the images (len(radius_list), sy, sx).
    """
    print_and_log('')
    print_and_log(f'vSTEM')
    print_and_log(f'File: {file}')
    

    *_ , aperture_radius, center_dx, center_dy = PACBED_identify(data_4D, BF_threshold=0.5)

    vSTEM_siries, rings, ring_edges = vSTEM(data_4D,
        center_dy,
        center_dx,
        aperture_radius,
        radius_list = radius_list,
        return_rings = True,
    )

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    report_metrics(aperture_radius_px=aperture_radius, center_dy=center_dy, center_dx=center_dx)
    vSTEM_plot(vSTEM_siries, radius_list, save_results=save_results)
    if report_full() and report_virtual_detector:
        virtual_detector_report(rings, ring_edges, data_4D.mean(axis=(0, 1)), center_dy, center_dx, aperture_radius)

    return vSTEM_siries




@ptychee_run('NMF')
def run_NMF(file, data_4D, 
        n_components, 
        iter_max = 1000,                         # maximum iteration number
        tol = 1e-7,                              # convergence tolerance
        n_block = None,                          # minimum block number for saving memory, default is 1
        alpha_W = 0.0,                           # regularization strength for W
        alpha_H = 0.0,                           # regularization strength for H
        l1_ratio = 0.0,                          # L1/L2 regularization balance (0: L2, 1: L1)
        n_inner = 3,                             # HALS coordinate sweeps per pass over the data (accelerated HALS)

        use_log_scale = False,                   # apply logarithmic scaling to the input data or not

        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"

        show_W = True,
        show_H = True,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """NMF workflow: fast_hals_NMF of the dataset and plots of the components. Returns W (K, sy, sx) and H (K, dy, dx)."""
    print_and_log('')
    print_and_log(f'NMF')
    print_and_log(f'File: {file}')

    PACBED_identify(data_4D, BF_threshold=0.5)
    print_and_log(f'Log Scale: {use_log_scale}')

    if use_log_scale:
        data_4D = np.log(np.maximum(data_4D, 0) + 1)
    

    print(data_4D.max())
    print(data_4D.min())
        
    if n_block is None:
        n_block = 1

    W, H, err_list = fast_hals_NMF(data_4D, n_components, 
        iter_max = iter_max,
        tol = tol, 
        n_block = n_block, 
        alpha_W = alpha_W , 
        alpha_H = alpha_H, 
        l1_ratio = l1_ratio, 
        device = device,
        n_inner = n_inner,
    )

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    iter_error_plot(err_list, save_results=save_results)
    dimReduction_plot(W, H, show_W=show_W, show_H=show_H, save_results=save_results)

    return W, H




@ptychee_run('PCA')
def run_PCA(file, data_4D, 
        n_components,
        n_block = None,                          # minimum block number for saving memory, default is 1
        n_oversamples = 10,                      # extra random vectors of the randomized SVD
        n_power_iter = 2,                        # power iterations of the randomized SVD

        use_log_scale = False,                   # apply logarithmic scaling to the input data or not

        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"
        show_W = True, 
        show_H = True,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """PCA workflow: randomized PCA of the dataset and plots of the components and eigenvalues. Returns W (K, sy, sx) and H (K, dy, dx)."""
    print_and_log('')
    print_and_log(f'PCA')
    print_and_log(f'File: {file}')

    PACBED_identify(data_4D, BF_threshold=0.5)
    print_and_log(f'Log Scale: {use_log_scale}')

    if use_log_scale:
        data_4D = np.log(np.maximum(data_4D, 0) + 1)
        
    if n_block is None:
        n_block = 1

    W, H, Lambda = PCA(data_4D, n_components, 
        n_block = n_block, 
        device = device,
        n_oversamples = n_oversamples,
        n_power_iter = n_power_iter,
    )

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    dimReduction_plot(W, H, Lambda=Lambda, show_W=show_W, show_H=show_H, save_results=save_results)

    return W, H


@ptychee_run('ICA')
def run_ICA(file, data_4D, 
        n_components, 
        iter_max = 1000,                         # maximum iteration number
        tol = 1e-7,                              # convergence tolerance
        n_block = None,                          # minimum block number for saving memory, default is 1
        n_oversamples = 10,                      # extra random vectors of the randomized SVD (whitening)
        n_power_iter = 2,                        # power iterations of the randomized SVD (whitening)

        use_log_scale = False,                   # apply logarithmic scaling to the input data or not

        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"

        show_W = True, 
        show_H = True,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """ICA workflow: FastICA of the dataset and plots of the components. Returns W (K, sy, sx) and H (K, dy, dx)."""
    print_and_log('')
    print_and_log(f'ICA')
    print_and_log(f'File: {file}')

    PACBED_identify(data_4D, BF_threshold=0.5)
    print_and_log(f'Log Scale: {use_log_scale}')

    if use_log_scale:
        data_4D = np.log(np.maximum(data_4D, 0) + 1)
        
    if n_block is None:
        n_block = 1

    W, H = fast_ICA(data_4D, n_components, 
        iter_max = iter_max,
        tol = tol, 
        n_block = n_block, 
        device = device,
        n_oversamples = n_oversamples,
        n_power_iter = n_power_iter,
    )

    print_and_log('')
    print_and_log(f'################### Saving and Ploting ###################')
    dimReduction_plot(W, H, show_W=show_W, show_H=show_H, save_results=save_results)

    return W, H




@ptychee_run('INMF')
def run_INMF(file, data_4D, 
        n_components, 
        iter_max = 1000,                         # maximum iteration number
        tol = 1e-7,                              # convergence tolerance
        n_block = None,                          # minimum block number for saving memory, default is 1
        alpha_W = 0.0,                           # regularization strength for W
        alpha_H = 0.0,                           # regularization strength for H
        l1_ratio = 0.0,                          # L1/L2 regularization balance (0: L2, 1: L1)
        n_inner = 3,                             # HALS coordinate sweeps per pass over the data (accelerated HALS)

        independent_target = 'W',                # 'W': spatial maps independent, 'H': detector patterns independent, 'none': plain NMF
        independent_components = None,           # number of independent components, default is n_components
        independent_iter_max = 1000,             # maximum iterations of the rotation search
        independent_lr = 1.0,                    # initial step size of the rotation search (adapted automatically)
        independent_beta = 1.0,                  # weight of the nonnegativity term of the non-independent side
        independent_neg_tol = 0.0,               # negatives above -neg_tol * rms are not penalized (noise robustness)
        independent_polish_iter = 20,            # HALS iterations after the rotation, 0 = only clamp
        independent_tol = 1e-8,                  # convergence tolerance of the rotation search

        use_log_scale = False,                   # apply logarithmic scaling to the input data or not

        device = None,                           # specify the GPU device, or 'mps' for Apple, or use "cpu"

        show_W = True, 
        show_H = True,
        save_results = True,
        show_results = 'end',                    # 'end': show all figures at the end of the run, 'none': only save, 'nonblock': show at once, 'block': show and wait (old behaviour)
        report = 'full',                         # HTML report report_<method>.html in the run directory: 'full' (interactive data embedded), 'light' (images only), None = off
        report_max_mb = 200,                     # MB, size budget of the embedded data of a 'full' report, larger items are stored as images
):
    """Independent NMF workflow: NMF followed by a nonnegative independent rotation of the components
    (fast_hals_NMF_independent), and plots. Returns W (K, sy, sx) and H (K, dy, dx).
    """
    print_and_log('')
    print_and_log('INMF')
    print_and_log(f'File: {file}')
    print_and_log(f'NMF Components: {n_components}')
    print_and_log(f'Independent Components: {independent_components if independent_components is not None else n_components}')
    print_and_log(f'Independent Target: {independent_target}')

    PACBED_identify(data_4D, BF_threshold=0.5)
    print_and_log(f'Log Scale: {use_log_scale}')

    if use_log_scale:
        data_4D = np.log(np.maximum(data_4D, 0) + 1)

    if n_block is None:
        n_block = 1

    if independent_components is None:
        independent_components = n_components

    W, H, err_list = fast_hals_NMF_independent(
        data_4D = data_4D,
        n_components = n_components,
        iter_max = iter_max,
        tol = tol,
        n_block = n_block,
        alpha_W = alpha_W,
        alpha_H = alpha_H,
        l1_ratio = l1_ratio,
        device = device,
        independent_target = independent_target,
        independent_components = independent_components,
        independent_iter_max = independent_iter_max,
        independent_lr = independent_lr,
        independent_beta = independent_beta,
        independent_neg_tol = independent_neg_tol,
        independent_polish_iter = independent_polish_iter,
        independent_tol = independent_tol,
        n_inner = n_inner,
    )

    print_and_log('')
    print_and_log('################### Saving and Ploting ###################')
    iter_error_plot(err_list, save_results=save_results)
    dimReduction_plot(W, H, show_W=show_W, show_H=show_H, save_results=save_results)

    return W, H
