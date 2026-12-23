"""
Author: Zeyu Wang
Date: November 2026
Description: "results plotting and saving"
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import hsv_to_rgb
from mpl_toolkits.axes_grid1 import make_axes_locatable
import tifffile

from .utils import get_subplot_grid, RGB_Complex_Plot, print_and_log, get_log_dir, Power_Spectrum_Log, rotate
from .report import show_figure, show_pending, resolve_show, report_full, report_stack, report_curves, report_cbed_picker, report_virtual_detector, report_position_map, report_vector_map

# Display of the figures (show_results of every function below):
#   None      : mode of the running run_* function ('block' when called on its own)
#   'end'     : figures are shown together at the end of the run
#   'none'    : figures are only saved (and put into the report), then closed
#   'nonblock': figures are shown at once, the program continues
#   'block'   : figures are shown at once, the program waits until they are closed (original behaviour)
# When a run_* function writes a report, the figures and the interactive images / curves are added to it.




def curl_curve_plot(test_angle_range, mean_curl, mean_curl_flip, save_results=True, show_results=None):
    """Plot the mean |curl| of the rotated CoM field against the test rotation angle, without and with flip.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("curl curve saving")

    plt.figure()
    plt.plot(test_angle_range, mean_curl, label='still')
    plt.plot(test_angle_range, mean_curl_flip, label='flip x')
    plt.title('Curl along Rotate Angle')
    plt.legend()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "Curl_Curve.png")
        plt.savefig(outfile, dpi=300)

    report_curves('curl_curve', 'Mean |curl| along the rotation angle', [('still', test_angle_range, mean_curl), ('flip x', test_angle_range, mean_curl_flip)],
                  xlabel='rotation angle (degrees)', ylabel='mean |curl|')
    show_figure(None, show_results, title=False)



def iter_error_plot(err, save_results=True, show_results=None, resumed=False):
    """Plot the error of the iterative reconstruction against the iteration number.
    save_results: save the figures and data into the run directory.
    resumed: continued run (resume_dir), err is appended to convergence_curve.txt of the run directory. The iteration
    numbers at which the runs were continued are kept in the header of this file and marked in the figure.
    """

    resume_points = []
    err_file = os.path.join(get_log_dir(), "convergence_curve.txt")
    if resumed and os.path.exists(err_file):
        with open(err_file) as f:
            header = f.readline()
        if header.startswith('# resumed after iterations:'):
            resume_points = [int(v) for v in header.split(':')[1].split()]
        err_before = np.loadtxt(err_file, ndmin=1)
        resume_points.append(len(err_before))
        err = np.concatenate([err_before, err])

    plt.figure(figsize=(6,4))
    plt.semilogy(range(len(err[1:])), err[1:])
    for k, n in enumerate(resume_points):
        plt.axvline(n - 1.5, color='red', linestyle='--', linewidth=1, label='resumed' if k == 0 else None)
    if resume_points:
        plt.legend()

    plt.xlabel("Iteration")
    plt.ylabel("Error")
    plt.title("Convergence Curve")

    plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    _LOG_DIR = print_and_log("Error saving")

    if save_results:
        #np.save(os.path.join(_LOG_DIR, "convergence_curve.npy"), err)
        np.savetxt(os.path.join(_LOG_DIR, "convergence_curve.txt"), err,
                   header='resumed after iterations: ' + ' '.join(map(str, resume_points)) if resume_points else '')
        outfile = os.path.join(_LOG_DIR, "convergence_curve.png")
        plt.savefig(outfile, dpi=300)

    report_curves('error', 'Convergence curve', [('error', np.arange(len(err[1:])), err[1:])], xlabel='Iteration', ylabel='Error', logy=True,
                  vlines=[(n - 1.5, f'resume {k+1}') for k, n in enumerate(resume_points)])
    show_figure(None, show_results, title=False)


def iterPtycho_LSQ_step_plot(Obj_LSQ_step, Prb_LSQ_step, save_results=True, show_results=None):
    """Plot the LSQML object and probe step lengths against the iteration number.
    save_results: save the figures and data into the run directory.
    """

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(Obj_LSQ_step)
    axes[0].set_title('object LSQ step')
    axes[0].legend(['1st slice step', '2nd slice step', '3rd slice step', '...th Slice step'])

    axes[1].plot(Prb_LSQ_step)
    axes[1].set_title('probe LSQ step')
    axes[1].legend(['1st Prb step', '2nd Prb step', '3rd Prb step', '...th Prb step'])

    plt.tight_layout()

    _LOG_DIR = print_and_log("LSQ step saving")
    if save_results:
        #np.save(os.path.join(_LOG_DIR, "Object_LSQ_step.npy"), Obj_LSQ_step)
        #np.save(os.path.join(_LOG_DIR, "Probe_LSQ_step.npy"), Prb_LSQ_step)
        #np.savetxt(os.path.join(_LOG_DIR, "Object_LSQ_step.txt"), Obj_LSQ_step)
        #np.savetxt(os.path.join(_LOG_DIR, "Probe_LSQ_step.txt"), Prb_LSQ_step)
        outfile = os.path.join(_LOG_DIR, "LSQ_step.png")
        fig.savefig(outfile, dpi=300)

    Obj_LSQ_step = np.asarray(Obj_LSQ_step).reshape(len(Obj_LSQ_step), -1)
    Prb_LSQ_step = np.asarray(Prb_LSQ_step).reshape(len(Prb_LSQ_step), -1)
    it_axis = np.arange(len(Obj_LSQ_step))
    report_curves('obj_lsq_step', 'Object LSQ step', [(f'slice {k+1}', it_axis, Obj_LSQ_step[:, k]) for k in range(Obj_LSQ_step.shape[1])], xlabel='Iteration', ylabel='step')
    report_curves('prb_lsq_step', 'Probe LSQ step', [(f'probe state {k+1}', it_axis, Prb_LSQ_step[:, k]) for k in range(Prb_LSQ_step.shape[1])], xlabel='Iteration', ylabel='step')
    show_figure(fig, show_results, title=False)





def iterPtycho_CBED_comparison_plot(cbed_comparison, save_results=True, show_results=None):
    """Compare measured and reconstructed CBEDs and their residual at selected scan positions.
    save_results: save the figures and data into the run directory.
    """

    fig, axes = plt.subplots(2, 3, figsize=(12, 9))

    residual_0 = cbed_comparison[0] - cbed_comparison[1]
    residual_1 = cbed_comparison[2] - cbed_comparison[3]

    vmin_exp = cbed_comparison[[0, 2]].min()
    vmax_exp = cbed_comparison[[0, 2]].max()

    vmin_recon = cbed_comparison[[1, 3]].min()
    vmax_recon = cbed_comparison[[1, 3]].max()

    vmax_residual = max(np.abs(residual_0).max(), np.abs(residual_1).max())

    ims = [
        [
            axes[0, 0].imshow(cbed_comparison[0], vmin=vmin_exp, vmax=vmax_exp, aspect='equal'),
            axes[0, 1].imshow(cbed_comparison[1], vmin=vmin_recon, vmax=vmax_recon, aspect='equal'),
            axes[0, 2].imshow(residual_0, cmap='RdBu_r', vmin=-vmax_residual, vmax=vmax_residual, aspect='equal')
        ],
        [
            axes[1, 0].imshow(cbed_comparison[2], vmin=vmin_exp, vmax=vmax_exp, aspect='equal'),
            axes[1, 1].imshow(cbed_comparison[3], vmin=vmin_recon, vmax=vmax_recon, aspect='equal'),
            axes[1, 2].imshow(residual_1, cmap='RdBu_r', vmin=-vmax_residual, vmax=vmax_residual, aspect='equal')
        ]
    ]

    col_labels = ['CBED exp.', 'CBED recon.', 'Residual']
    row_labels = ['Position 1', 'Position 2']

    for i in range(2):
        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(False)

    for j in range(3):
        axes[0, j].set_title(col_labels[j], fontsize=15, fontweight='medium', pad=10)

    for i in range(2):
        axes[i, 0].text(-0.055, 0.5, row_labels[i], transform=axes[i, 0].transAxes, ha='right', va='center', rotation=90, fontsize=13)

    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.11, top=0.91, wspace=0.04, hspace=0.04)

    # Colorbars
    fig.canvas.draw()

    for j, im in enumerate([ims[0][0], ims[0][1], ims[0][2]]):
        pos = axes[1, j].get_position()
        cbar_ax = fig.add_axes([pos.x0, pos.y0 - 0.035, pos.width, 0.022])
        cbar = fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
        cbar.ax.tick_params(labelsize=11, length=3, width=0.8, pad=3)
        cbar.outline.set_linewidth(0.8)

    _LOG_DIR = print_and_log("CBED Comparison saving")
    if save_results:
        outfile = os.path.join(_LOG_DIR, "CBED_Comparison.png")
        fig.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title='CBED comparison (amplitudes of two positions of the last block, last iteration)')



def iterPtycho_proben_plot(proben, proben0, Prb_EW, scan_rotation_angle, scan_flip, data_shape,
                           show_probe_comparison = False,
                           show_proben_Amp = True,
                           show_proben_Phase = False,
                           save_results = True,
                           show_results = None,
                           ):
    """Save (Probe_Complex.npy) and plot the reconstructed probe states.

    The probes are rotated into the scan frame. Shows the amplitude and/or phase of every state with its energy fraction, the probe exit waves, and optionally the
    comparison with the initial probe proben0.
    save_results: save the figures and data into the run directory.
    """

    *_, dy, dx = data_shape
    n_state = proben.shape[0]
    probe_shown_rows, probe_shown_cols = get_subplot_grid(n_state)

    _LOG_DIR = print_and_log("Probe saving")
    if save_results:
        np.save(os.path.join(_LOG_DIR, "Probe_Complex.npy"), proben)

    if scan_flip:
        proben = np.flip(proben, axis=2)
        Prb_EW = np.flip(Prb_EW, axis=1)
        scan_rotation_angle *= -1
    proben = rotate(proben, angle=scan_rotation_angle, axes=(1,2))
    Prb_EW = rotate(Prb_EW, angle=scan_rotation_angle, axes=(0,1))
    dy_r, dx_r = proben[0].shape
    proben_shown = proben[:, int(dy_r/2)-int(dy/2):int(dy_r/2)+int(dy/2),int(dx_r/2)-int(dx/2):int(dx_r/2)+int(dx/2)]
    Prb_EW = Prb_EW[int(dy_r/2)-int(dy/2):int(dy_r/2)+int(dy/2),int(dx_r/2)-int(dx/2):int(dx_r/2)+int(dx/2)]

    energy_n = np.sum(np.abs(proben_shown)**2, axis=(1,2))
    energy_total = np.sum(energy_n)

    proben_phase = np.angle(proben_shown)
    Pmin, Pmax = proben_phase.min(), proben_phase.max()
    P_norm = plt.Normalize(vmin=Pmin, vmax=Pmax)

    proben_abs = np.abs(proben_shown)
    Amin, Amax = proben_abs.min(), proben_abs.max()
    A_norm = plt.Normalize(vmin=Amin, vmax=Amax)

    phase_hues = np.linspace(0, 1, 256)[:, None]
    s = np.ones_like(phase_hues)
    v = np.ones_like(phase_hues)
    hsv = np.dstack([phase_hues, s, v])
    rgb = hsv_to_rgb(hsv)
    P_cmap = plt.cm.colors.ListedColormap(rgb[:, 0, :])

    state_labels = [f'state {i+1} ({energy_n[i]/energy_total*100:.1f}%)' for i in range(n_state)]
    report_stack('probe_amp', 'Probe amplitude (scan frame)', proben_abs, labels=state_labels, cmap='gray', link='probe', per_slice=True)
    report_stack('probe_phase', 'Probe phase (scan frame)', proben_phase, labels=state_labels, unit='rad', cmap='hsv', link='probe', per_slice=True)
    report_stack('probe_exit_wave', 'Probe exit wave (amplitude | phase)', np.stack([np.abs(Prb_EW), np.angle(Prb_EW)]), labels=['amplitude', 'phase (rad)'], cmap='gray', link='probe', per_slice=True)


    if show_probe_comparison:
        fig, axes = plt.subplots(1, 3, figsize=(10, 4))

        plt.sca(axes[0])
        RGB_Complex_Plot(proben0[0])
        axes[0].set_title('Initial Probe')
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        plt.sca(axes[1])
        RGB_Complex_Plot(proben_shown.sum(axis=0))
        axes[1].set_title('Final Probe')
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        plt.sca(axes[2])
        RGB_Complex_Plot(Prb_EW)
        axes[2].set_title('Exit Probe')
        axes[2].set_xticks([])
        axes[2].set_yticks([])

        fig.subplots_adjust(wspace=0.1, hspace=0.2, left=0.1, right=0.85, top=0.9, bottom=0.06)
        cbar_ax = fig.add_axes([0.88, 0.183, 0.02, 0.60]) # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap=P_cmap, norm=P_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Probe_Comparison.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title='Probe comparison: initial | final | exit probe (hue = phase, brightness = amplitude)')


    fig, axes = plt.subplots(
                probe_shown_rows,
                probe_shown_cols,
                figsize=(probe_shown_cols*4.7, probe_shown_rows*4),
                )
    axes = np.array([axes]).flatten()

    for i, ax in enumerate(axes[:n_state]):
        plt.sca(ax)
        RGB_Complex_Plot(proben_shown[i])
        ax.set_xticks([])
        ax.set_yticks([])
        energy_pp = energy_n[i] / energy_total * 100
        ax.set_title(f'Energy: {energy_pp:.0f}%', fontsize=10)

    for ax in axes[n_state:]:
        ax.axis("off")

    fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
    cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94]) # [left, bottom, width, height]

    sm = plt.cm.ScalarMappable(cmap=P_cmap, norm=P_norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

    if save_results:
        outfile = os.path.join(_LOG_DIR, "Probe_Complex.png")
        plt.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title='Probe states (hue = phase, brightness = amplitude)')


    if show_proben_Amp:
        fig, axes = plt.subplots(
                    probe_shown_rows,
                    probe_shown_cols,
                    figsize=(probe_shown_cols*4.7, probe_shown_rows*4),
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_state:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=A_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Amplitude")

        for i in range(n_state):
            energy_pp = energy_n[i]/np.sum(energy_n)*100
            axes[i].imshow(proben_abs[i], cmap='gray', vmin=Amin, vmax=Amax)
            axes[i].set_title(f'Amp. of {i+1}th probe\nEnergy: {energy_pp:.0f}%', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        #outfile = os.path.join(_LOG_DIR, "Probe_Amp.png")
        #plt.savefig(outfile, dpi=300)
        show_figure(fig, show_results, title=False)


    if show_proben_Phase:
        fig, axes = plt.subplots(
                    probe_shown_rows,
                    probe_shown_cols,
                    figsize=(probe_shown_cols*4.7, probe_shown_rows*4),
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_state:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap=P_cmap, norm=P_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

        for i in range(n_state):
            energy_pp = energy_n[i]/np.sum(energy_n)*100
            axes[i].imshow(proben_phase[i], cmap=P_cmap, vmin=Pmin, vmax=Pmax)
            axes[i].set_title(f'Phase of {i+1}th probe\nEnergy: {energy_pp:.0f}%', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        #outfile = os.path.join(_LOG_DIR, "Probe_Phase.png")
        #plt.savefig(outfile, dpi=300)
        show_figure(fig, show_results, title=False)




def iterPtycho_objFunc_plot(objectn, scan_rotation_angle, scan_flip, ptycho_move, data_shape, slice_thickness,
                            crop_to_FOV = True,
                            show_Amp_objectn  = False,
                            show_Phase_objectn = True,
                            show_Phase_sum_PS = True,
                            save_results = True,
                            show_results = None,
                            max_grid_slices = 16,
                            pixel_size = None,
                            phase_unwrapped = None,
                            ):
    """Save and plot the reconstructed multislice object.

    Saves Object_Complex.npy and TIFFs of the phase and amplitude (cropped to the scanned field of view with
    crop_to_FOV, rotated to the scan frame), plots the slices and the projected phase with its power spectrum.
    save_results: save the figures and data into the run directory.
    max_grid_slices: the figures with one panel per slice are only made up to this number of slices (they become very
    large and slow for more slices); the report always holds all slices in its slice viewer.
    pixel_size: Å, real-space pixel size of the object (for the report read-out and profiles), None = pixels.
    phase_unwrapped: unwrapped object phase (same shape as objectn, from object_phase_update), used for all phase
    figures and files instead of angle(objectn) and saved as Object_Phase.npy; None = angle(objectn).
    """

    sy, sx, *_ = data_shape
    n_slice = objectn.shape[0]
    object_shown_rows, object_shown_cols = get_subplot_grid(n_slice)

    _LOG_DIR = print_and_log("Object saving")
    if save_results:
        np.save(os.path.join(_LOG_DIR, "Object_Complex.npy"), objectn)
        if phase_unwrapped is not None:
            np.save(os.path.join(_LOG_DIR, "Object_Phase.npy"), phase_unwrapped)

    phase_shown = phase_unwrapped
    if crop_to_FOV:
        if scan_flip:
            objectn = np.flip(objectn, axis=2)
            phase_shown = None if phase_shown is None else np.flip(phase_shown, axis=2)
            scan_rotation_angle *= -1
        objectn = rotate(objectn, angle=scan_rotation_angle, axes=(1,2))
        sy_r, sx_r = objectn[0].shape
        fov = (slice(None), slice(int(sy_r/2)-int(sy*ptycho_move/2), int(sy_r/2)+int(sy*ptycho_move/2)), slice(int(sx_r/2)-int(sx*ptycho_move/2), int(sx_r/2)+int(sx*ptycho_move/2)))
        objectn_shown = objectn[fov]
        if phase_shown is not None:
            phase_shown = rotate(phase_shown, angle=scan_rotation_angle, axes=(1,2))[fov]
    else:
        objectn_shown = objectn

    objectn_phase = np.angle(objectn_shown) if phase_shown is None else phase_shown.astype(np.float32)

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_Phase.tif"), objectn_phase, photometric='minisblack')
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_Amplitude.tif"), np.abs(objectn_shown), photometric='minisblack')


    objectn_abs = np.abs(objectn_shown)
    Amin, Amax = objectn_abs.min(), objectn_abs.max()
    A_norm = plt.Normalize(vmin=Amin, vmax=Amax)

    Pmin, Pmax = objectn_phase.min(), objectn_phase.max()
    P_norm = plt.Normalize(vmin=Pmin, vmax=Pmax)

    depth = [f'{round((i+1)*slice_thickness)} Å' for i in range(n_slice)]
    report_stack('object_phase', f'Object phase, {n_slice} slices', objectn_phase, labels=depth, unit='rad', cmap='gray', link='object',
                 sections=True, zspacing=slice_thickness, pixel_size=pixel_size)
    report_stack('object_amp', f'Object amplitude, {n_slice} slices', objectn_abs, labels=depth, cmap='gray', link='object',
                 sections=True, zspacing=slice_thickness, pixel_size=pixel_size)
    if n_slice > 1:
        z_axis = (np.arange(n_slice) + 1) * slice_thickness
        report_curves('object_depth', 'Object along depth (per slice)', [('phase std (rad)', z_axis, objectn_phase.reshape(n_slice, -1).std(axis=1)),
                                                                        ('mean phase (rad)', z_axis, objectn_phase.reshape(n_slice, -1).mean(axis=1)),
                                                                        ('amplitude std', z_axis, objectn_abs.reshape(n_slice, -1).std(axis=1))],
                      xlabel='depth (Å)', ylabel='value', markers=True)

    grid_ok = n_slice <= max_grid_slices
    if not grid_ok and (show_Amp_objectn or show_Phase_objectn):
        print_and_log(f'{n_slice} slices > max_grid_slices = {max_grid_slices}: the slice grid figures are skipped (all slices are in the report)')

    if show_Amp_objectn and grid_ok:
        fig, axes = plt.subplots(
                    object_shown_rows,
                    object_shown_cols,
                    figsize=(object_shown_cols*4.7, object_shown_rows*4),
                    constrained_layout=False
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_slice:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=A_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Amplitude")

        for i in range(n_slice):
            axes[i].imshow(objectn_abs[i], cmap='gray', vmin=Amin, vmax=Amax)
            axes[i].set_title(f'Amplitude {round((i+1)*slice_thickness)} Å slice', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Object_Amplitude.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=False)


    if show_Phase_objectn and grid_ok:
        fig, axes = plt.subplots(
                    object_shown_rows,
                    object_shown_cols,
                    figsize=(object_shown_cols*4.7, object_shown_rows*4),
                    constrained_layout=False
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_slice:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=P_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

        for i in range(n_slice):
            axes[i].imshow(objectn_phase[i], cmap='gray', vmin=Pmin, vmax=Pmax)
            axes[i].set_title(f'Phase {round((i+1)*slice_thickness)} Å slice', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Object_Phase.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=False)


    # print('Object Function Summed')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(np.sum(np.abs(objectn_shown), axis=0), cmap='gray')
    axes[0].set_title('Summed Amplitude Obj')
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    axes[1].imshow(np.sum(objectn_phase, axis=0), cmap='gray')
    axes[1].set_title('Summed Phase Obj')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    plt.tight_layout()

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_Phase_Sum.tif"), np.sum(objectn_phase, axis=0))
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_Amplitude_Sum.tif"), np.sum(np.abs(objectn_shown), axis=0))
        outfile = os.path.join(_LOG_DIR, "Object_Summed.png")
        plt.savefig(outfile, dpi=300)

    report_stack('object_sum', 'Summed object (projected phase | summed amplitude)', np.stack([np.sum(objectn_phase, axis=0), np.sum(objectn_abs, axis=0)]),
                 labels=['summed phase (rad)', 'summed amplitude'], cmap='gray', link='object', pixel_size=pixel_size, per_slice=True)
    show_figure(fig, show_results, title=False)


    if show_Phase_sum_PS:
        #obj_fft = np.fft.fftshift(np.fft.fft2())
        obj_PS = Power_Spectrum_Log(np.sum(objectn_phase, axis=0))
        plt.figure()
        plt.imshow(obj_PS, cmap='gray')
        plt.title('PS of sumed object phase (log)')
        plt.xticks([])
        plt.yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Power_Spectrum_of_Sumed_Object_Phase(log).png")
            plt.savefig(outfile, dpi=300)

        report_stack('object_sum_ps', 'Power spectrum of the summed object phase (log)', obj_PS, cmap='gray')
        show_figure(None, show_results, title=False)




def iterPtycho_objStates_plot(objectn_states, occupancy, scan_rotation_angle, scan_flip, ptycho_move, data_shape,
                              crop_to_FOV = True,
                              save_results = True,
                              show_results = None,
                              phase_unwrapped = None,
                              ):
    """Mixed-state object (n_object_state, n_slice, Oy, Ox): summed phase of every object state and the
    occupancy-weighted standard deviation of the summed phase over the states.
    phase_unwrapped: unwrapped phase of the states (from object_phase_update), used instead of angle(objectn_states)
    and saved as Object_States_Phase.npy; None = angle(objectn_states)."""

    sy, sx, *_ = data_shape
    n_object_state = objectn_states.shape[0]

    _LOG_DIR = print_and_log("Object States saving")
    if save_results:
        np.save(os.path.join(_LOG_DIR, "Object_States_Complex.npy"), objectn_states)
        np.savetxt(os.path.join(_LOG_DIR, "Object_States_Occupancy.txt"), occupancy)
        if phase_unwrapped is not None:
            np.save(os.path.join(_LOG_DIR, "Object_States_Phase.npy"), phase_unwrapped)

    phase_sum = np.sum(np.angle(objectn_states) if phase_unwrapped is None else phase_unwrapped, axis=1)
    if crop_to_FOV:
        if scan_flip:
            phase_sum = np.flip(phase_sum, axis=2)
            scan_rotation_angle *= -1
        phase_sum = rotate(phase_sum, angle=scan_rotation_angle, axes=(1,2))
        sy_r, sx_r = phase_sum[0].shape
        phase_sum = phase_sum[:, int(sy_r/2)-int(sy*ptycho_move/2):int(sy_r/2)+int(sy*ptycho_move/2),int(sx_r/2)-int(sx*ptycho_move/2):int(sx_r/2)+int(sx*ptycho_move/2)]

    phase_mean = np.tensordot(occupancy, phase_sum, axes=1)
    phase_std = np.sqrt(np.maximum(np.tensordot(occupancy, (phase_sum - phase_mean)**2, axes=1), 0))

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_States_Phase_Sum.tif"), phase_sum.astype(np.float32), photometric='minisblack')
        tifffile.imwrite(os.path.join(_LOG_DIR, "Object_States_Phase_Sum_Std.tif"), phase_std.astype(np.float32))

    n_panel = n_object_state + 1
    rows, cols = get_subplot_grid(n_panel)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4.7, rows*4))
    axes = np.array([axes]).flatten()

    Pmin, Pmax = phase_sum.min(), phase_sum.max()
    for i in range(n_object_state):
        im = axes[i].imshow(phase_sum[i], cmap='gray', vmin=Pmin, vmax=Pmax)
        axes[i].set_title(f'Summed Phase of {i+1}th object state\nOccupancy: {occupancy[i]*100:.0f}%', fontsize=10)
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        divider = make_axes_locatable(axes[i])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        plt.colorbar(im, cax=cax, label='Phase [rad]')

    im = axes[n_object_state].imshow(phase_std, cmap='magma')
    axes[n_object_state].set_title('Std. of summed phase over object states', fontsize=10)
    axes[n_object_state].set_xticks([])
    axes[n_object_state].set_yticks([])
    divider = make_axes_locatable(axes[n_object_state])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    plt.colorbar(im, cax=cax, label='Phase [rad]')

    for ax in axes[n_panel:]:
        ax.axis("off")

    plt.tight_layout()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "Object_States_Phase_Sum.png")
        plt.savefig(outfile, dpi=300)

    report_stack('object_states', 'Summed phase of every object state', phase_sum, labels=[f'state {i+1} (occupancy {occupancy[i]*100:.0f}%)' for i in range(n_object_state)],
                 unit='rad', cmap='gray', link='object_states')
    report_stack('object_states_std', 'Std. of the summed phase over the object states', phase_std, unit='rad', cmap='magma', link='object_states')
    show_figure(fig, show_results, title=False)




def position_correction_plot(scan_rotation_angle, scan_flip, pc_mean_shift, posset_pc, posset, save_results=True, show_results=None,
                             data_shape=None, pixel_size=None):
    """Plot the mean scan position shift per iteration and the original and corrected scan positions (in the scan frame).
    save_results: save the figures and data into the run directory.
    data_shape: (sy, sx, ...) of the dataset, gives the maps of the position shifts over the scan in the report.
    pixel_size: Å, object pixel size; the shifts in the report are then given in Å (otherwise in object pixels).
    """

    _LOG_DIR = print_and_log("PC saving")

    updated = np.flatnonzero(pc_mean_shift)

    plt.figure(figsize=(6,4))
    plt.plot(updated, pc_mean_shift[updated], marker='o', markersize=3)

    plt.xlabel("Iteration")
    plt.ylabel("pixels")
    plt.title("scanning position mean shift")

    plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "pc_mean_shift.png")
        plt.savefig(outfile, dpi=300)

    report_curves('pc_mean_shift', 'Scan position mean shift', [('mean shift', updated, pc_mean_shift[updated])], xlabel='Iteration', ylabel='pixels', markers=True)
    show_figure(None, show_results, title=False)

    theta_r = np.pi * scan_rotation_angle / 180

    if scan_flip:
        theta_r *= -1

    R_ccw_array = np.array([
        [np.cos(theta_r), np.sin(theta_r)],
        [-np.sin(theta_r), np.cos(theta_r)]
    ])

    R_inv = R_ccw_array.T

    def inverse_transform(posset):
        """Object-pixel positions of posset transformed back to the scan frame (inverse flip and rotation)."""

        positions = posset[:, 2:4].copy()

        # Inverse flip
        if scan_flip:
            positions[:, 1] = np.max(positions[:, 1]) - positions[:, 1]

        # Inverse rotation
        positions = np.dot(R_inv, positions.T).T

        return positions

    # same position order (column 4 = scan position index iy*sx + ix) in both sets
    posset = posset[np.argsort(posset[:, 4], kind='stable')]
    posset_pc = posset_pc[np.argsort(posset_pc[:, 4], kind='stable')]

    # corrections as vectors in the scan frame (flip and rotation only; the flip offset of inverse_transform is a
    # translation of the whole set and would shift the corrected set by the change of its maximum)
    shift = (posset_pc[:, 2:4] - posset[:, 2:4]).astype(np.float64)
    if scan_flip:
        shift[:, 1] *= -1
    shift = np.dot(R_inv, shift.T).T

    pos_original = inverse_transform(posset)
    pos_corrected = pos_original + shift

    if save_results:
        np.savetxt(os.path.join(_LOG_DIR, "scan_position_shift.txt"),
                   np.column_stack([posset[:, 4], pos_original, shift]),
                   header='position_index  y  x  shift_y  shift_x   (object pixels, scan frame)')

    sy_sx = data_shape[:2] if data_shape is not None else (1, posset.shape[0])
    idx = posset[:, 4].astype(np.int64)
    scale = pixel_size if pixel_size else 1.0
    report_position_map('Scan position correction (interactive)', pos_original[:, 0] * scale, pos_original[:, 1] * scale,
                        shift[:, 0] * scale, shift[:, 1] * scale, idx // sy_sx[1], idx % sy_sx[1], sy_sx[0], sy_sx[1],
                        unit='Å' if pixel_size else 'px')

    plt.figure(figsize=(6,4))

    plt.scatter(pos_original[:, 1], -pos_original[:, 0], color='red', label='original')
    plt.scatter(pos_corrected[:, 1], -pos_corrected[:, 0], color='black', label='corrected')

    plt.legend()
    plt.axis('equal')

    plt.xticks([])
    plt.yticks([])

    plt.tight_layout()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "Scan Position Comparison.png")
        plt.savefig(outfile, dpi=300)

    show_figure(None, show_results, title=False if report_full() else 'Scan positions: original (red) and corrected (black)')




def adaptive_propagator_plot(app_parameters, save_results=True, show_results=None):
    """Plot the history of the adaptive propagator: slice thickness, spatial std of the tilt and Newton decrement.
    save_results: save the figures and data into the run directory.
    """

    thickness = app_parameters['thickness_history']
    tilt_std = app_parameters['tilt_std_history']
    newton = app_parameters['newton_decrement_history']
    apc_start = app_parameters['apc_start_iteration']

    iteration = np.arange(len(newton))
    window = 20                                 # iterations over which the relative change of the tilt spatial std is evaluated

    panels = []
    if app_parameters['s_apc_thickness'] > 0:
        panels.append('thickness')
    if app_parameters['s_apc_theta'] > 0:
        panels.append('tilt')
    # panels.append('newton')

    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 3.2 * len(panels)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, panel in zip(axes, panels):

        if panel == 'thickness':
            ax.plot(iteration, thickness)
            ax.set_ylabel('Slice Thickness (Å)')
            ax.set_title('Slice Thickness Optimization')
            report_curves('apc_thickness', 'Slice thickness optimization', [('slice thickness', iteration, thickness)], xlabel='Iteration', ylabel='Å',
                          vlines=[(apc_start, 'start')])

        if panel == 'tilt':
            ax.plot(iteration, tilt_std, label='spatial std')
            ax.set_ylabel('Tilt Spatial Std (mrad)')
            ax.set_title('Propagator Tilt Standard Deviation')
            report_curves('apc_tilt_std', 'Propagator tilt spatial standard deviation', [('tilt spatial std', iteration, tilt_std)], xlabel='Iteration', ylabel='mrad',
                          vlines=[(apc_start, 'start')])

            rel_change = np.full(len(tilt_std), np.nan)
            if len(tilt_std) > window:
                rel_change[window:] = np.abs(tilt_std[window:] - tilt_std[:-window]) / np.maximum(tilt_std[window:], 1e-12)
            rel_change[(iteration < apc_start + window) | (tilt_std <= 0)] = np.nan

            # ax_r = ax.twinx()
            # ax_r.semilogy(iteration, rel_change, color='tab:orange', linestyle='--', label=f'relative change / {window} it')
            # ax_r.set_ylabel(f'Relative Change / {window} it')

            # handles = ax.get_lines() + ax_r.get_lines()
            # ax.legend(handles, [h.get_label() for h in handles], loc='upper left')

        if panel == 'newton':
            valid = (iteration >= apc_start) & (newton > 0)
            ax.semilogy(iteration[valid], newton[valid])
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Newton Decrement')
            ax.set_title('Relative Newton Decrement (predicted misfit decrease of a full step)')

        ax.axvline(apc_start, color='gray', linestyle=':')
        ax.grid(alpha=0.3)

    axes[-1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()

    _LOG_DIR = print_and_log("Adaptive Propagator saving")

    if save_results:
        np.savetxt(os.path.join(_LOG_DIR, "adaptive_propagator_history.txt"), np.stack([iteration, thickness, tilt_std, newton], axis=1),
                   header='iteration  slice_thickness(A)  tilt_spatial_std(mrad)  newton_decrement')
        outfile = os.path.join(_LOG_DIR, "adaptive_propagator_history.png")
        fig.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title=False)



def tilt_map_plot(app_parameters, save_results=True, show_results=None):
    """Save (Tilt_Map.npy) and plot the maps of the local tilts theta_x and theta_y (mrad) over the scan.
    save_results: save the figures and data into the run directory.
    """

    theta_x = app_parameters['theta_x'] * 1000
    theta_y = app_parameters['theta_y'] * 1000

    mean_x = theta_x.mean()
    mean_y = theta_y.mean()

    # tilt_maps = [theta_x - mean_x, theta_y - mean_y]
    # titles = [f'tilt x - mean ({mean_x:.3f} mrad)', f'tilt y - mean ({mean_y:.3f} mrad)']
    tilt_maps = [theta_x, theta_y]
    titles = [f'tilt x (mean: {mean_x:.3f} mrad)', f'tilt y (mean: {mean_y:.3f} mrad)']

    vmax = max(np.abs(tilt_maps[0]).max(), np.abs(tilt_maps[1]).max(), 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, tilt_map, title in zip(axes[:2], tilt_maps, titles):
        im = ax.imshow(tilt_map, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.05)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_label('mrad')

    # vector map: arrows = (tilt x, tilt y), background = tilt magnitude
    ax = axes[2]
    magnitude = np.sqrt(theta_x**2 + theta_y**2)
    im = ax.imshow(magnitude, cmap='viridis')
    sy, sx = theta_x.shape
    stride = max(1, int(np.ceil(max(sy, sx) / 25)))
    yy, xx = np.mgrid[0:sy:stride, 0:sx:stride]
    ax.quiver(xx, yy, theta_x[::stride, ::stride], -theta_y[::stride, ::stride],
              color='white', angles='uv', pivot='mid')
    ax.set_title(f'tilt vector')
    ax.set_xticks([])
    ax.set_yticks([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.05)
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label('|tilt| (mrad)')

    plt.tight_layout()

    _LOG_DIR = print_and_log("Tilt Map saving")

    if save_results:
        np.save(os.path.join(_LOG_DIR, "Tilt_Map.npy"), np.stack([theta_x, theta_y]))
        outfile = os.path.join(_LOG_DIR, "Tilt_Map.png")
        fig.savefig(outfile, dpi=300)

    if report_full():
        report_vector_map('Local tilts of the propagator (interactive, scan grid)', theta_x, theta_y, unit='mrad', names=('tilt x', 'tilt y'))
    else:
        report_stack('tilt_map', 'Local tilt maps (scan grid)', np.stack([theta_x, theta_y]), labels=[titles[0], titles[1]], unit='mrad', cmap='RdBu_r', symmetric=True)
    show_figure(fig, show_results, title=False if report_full() else 'Tilt maps and tilt vectors')



def opr_plot(opr_parameters, scan_rotation_angle, scan_flip, data_shape, save_results=True, show_results=None):
    """Orthogonal probe relaxation: mean probe + OPR modes, and the maps of the OPR weights over the scan.

    Dominant probe state at scan position (iy,ix): (1 + opr_scale[iy,ix]) * mean_probe + sum_k opr_weights[iy,ix,k] * opr_modes[k].
    """
    *_, dy, dx = data_shape
    modes = opr_parameters['opr_modes']
    weights = opr_parameters['opr_weights']
    scale = opr_parameters['opr_scale']
    mean_probe = opr_parameters['mean_probe']
    relative_variation = opr_parameters['opr_relative_variation']
    n_opr_mode = modes.shape[0]

    _LOG_DIR = print_and_log("OPR saving")
    if save_results:
        np.save(os.path.join(_LOG_DIR, "OPR_Modes_Complex.npy"), modes)
        np.save(os.path.join(_LOG_DIR, "OPR_Weights_Complex.npy"), weights)
        np.save(os.path.join(_LOG_DIR, "OPR_Scale.npy"), scale)
        np.save(os.path.join(_LOG_DIR, "OPR_Mean_Probe_Complex.npy"), mean_probe)
        np.savetxt(os.path.join(_LOG_DIR, "OPR_Relative_Variation.txt"), relative_variation)

    # probes in the same orientation as iterPtycho_proben_plot
    probes = np.concatenate([mean_probe[None], modes], axis=0)
    if scan_flip:
        probes = np.flip(probes, axis=2)
        scan_rotation_angle *= -1
    probes = rotate(probes, angle=scan_rotation_angle, axes=(1,2))
    dy_r, dx_r = probes[0].shape
    probes = probes[:, int(dy_r/2)-int(dy/2):int(dy_r/2)+int(dy/2),int(dx_r/2)-int(dx/2):int(dx_r/2)+int(dx/2)]

    n_panel = n_opr_mode + 1
    rows, cols = get_subplot_grid(n_panel)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4.7, rows*4))
    axes = np.array([axes]).flatten()
    for i in range(n_panel):
        plt.sca(axes[i])
        RGB_Complex_Plot(probes[i])
        if i == 0:
            axes[i].set_title('Mean probe (dominant state)', fontsize=10)
        else:
            axes[i].set_title(f'OPR mode {i}\nrelative variation: {relative_variation[i-1]*100:.2f}%', fontsize=10)
    for ax in axes[n_panel:]:
        ax.axis("off")
    plt.tight_layout()
    if save_results:
        outfile = os.path.join(_LOG_DIR, "OPR_Modes.png")
        plt.savefig(outfile, dpi=300)
    mode_labels = ['mean probe'] + [f'OPR mode {k+1} ({relative_variation[k]*100:.2f}%)' for k in range(n_opr_mode)]
    report_stack('opr_modes_amp', 'OPR: mean probe and modes, amplitude', np.abs(probes), labels=mode_labels, cmap='gray', link='opr', per_slice=True)
    report_stack('opr_modes_phase', 'OPR: mean probe and modes, phase', np.angle(probes), labels=mode_labels, unit='rad', cmap='hsv', link='opr', per_slice=True)
    show_figure(fig, show_results, title='OPR: mean probe and modes (hue = phase, brightness = amplitude)')

    maps = [scale] + [np.abs(weights[:, :, k]) for k in range(n_opr_mode)]
    titles = ['OPR scale (intensity variation)'] + [f'|weight| of OPR mode {k+1}' for k in range(n_opr_mode)]
    rows, cols = get_subplot_grid(n_opr_mode + 1)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*4.7, rows*4))
    axes = np.array([axes]).flatten()
    for k in range(n_opr_mode + 1):
        im = axes[k].imshow(maps[k], cmap='RdBu_r' if k == 0 else 'viridis')
        axes[k].set_title(titles[k], fontsize=10)
        axes[k].set_xticks([])
        axes[k].set_yticks([])
        divider = make_axes_locatable(axes[k])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        plt.colorbar(im, cax=cax)
    for ax in axes[n_opr_mode + 1:]:
        ax.axis("off")
    plt.tight_layout()
    if save_results:
        outfile = os.path.join(_LOG_DIR, "OPR_Weights.png")
        plt.savefig(outfile, dpi=300)
    report_stack('opr_scale', 'OPR scale (probe intensity variation over the scan)', scale, cmap='RdBu_r', symmetric=True)
    report_stack('opr_weights', 'OPR weights |c_k| over the scan', np.stack(maps[1:]), labels=titles[1:], cmap='viridis', per_slice=True)
    show_figure(fig, show_results, title=False)




def CoM_plot(g_CoM, g_circle=None, save_results=True, show_results=None):
    """Plot the CoM vector field as a colour wheel image (hue = direction, brightness = magnitude); g_circle optionally shows a reference circular field.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("CoM saving")
    #np.save(os.path.join(_LOG_DIR, "CoM_Complex.npy"), g_CoM)

    P_norm = plt.Normalize(vmin=0, vmax=360)

    phase_hues = np.linspace(0, 1, 256)[:, None]
    s = np.ones_like(phase_hues)
    v = np.ones_like(phase_hues)
    hsv = np.dstack([phase_hues, s, v])
    rgb = hsv_to_rgb(hsv)
    P_cmap = plt.cm.colors.ListedColormap(rgb[:, 0, :]).reversed()


    fig, ax = plt.subplots(1, 1)

    plt.sca(ax)
    RGB_Complex_Plot(g_CoM)
    plt.title('CoM Complex')
    ax.set_xticks([])
    ax.set_yticks([])

    divider = make_axes_locatable(ax)
    cbar_ax = divider.append_axes("right", size="5%", pad=0.2)

    sm = plt.cm.ScalarMappable(cmap=P_cmap, norm=P_norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="Orientation [degree]")

    if save_results:
        outfile = os.path.join(_LOG_DIR, "CoM_Complex.png")
        plt.savefig(outfile, dpi=300)

    report_stack('com_xy', 'CoM components (scan frame)', np.stack([np.real(g_CoM), np.imag(g_CoM)]), labels=['CoM x', 'CoM y'], cmap='RdBu_r', symmetric=True, link='com')
    report_stack('com_abs', 'CoM magnitude', np.abs(g_CoM), cmap='viridis', link='com')
    show_figure(fig, show_results, title='CoM (hue = direction, brightness = magnitude)')


    if g_circle is not None:
        plt.figure()
        RGB_Complex_Plot(g_circle)
        plt.xticks([])
        plt.yticks([])
        outfile = os.path.join(_LOG_DIR, "Circle_Complex.png")
        plt.savefig(outfile, dpi=300, bbox_inches='tight', pad_inches=0)
        plt.close()



def iCoM_plot(iCoM, loss=None, save_results=True, show_results=None):
    """Save (iCoM.tif) and plot the iCoM image, its power spectrum and, when given, the convergence of the misfit.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("iCoM saving")
    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "iCoM.tif"), iCoM.astype(dtype=np.float32))

    if loss is not None:
        plt.figure(figsize=(6,4))
        plt.semilogy(range(len(loss[1:])), loss[1:])

        plt.xlabel("Iteration")
        plt.ylabel("Error")
        plt.title("Convergence Curve")

        plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

        plt.tight_layout()

        if save_results:
            #np.save(os.path.join(_LOG_DIR, "convergence_curve.npy"), loss)
            outfile = os.path.join(_LOG_DIR, "convergence_curve.png")
            plt.savefig(outfile, dpi=300)

        report_curves('icom_loss', 'iCoM convergence (least-squares misfit)', [('misfit', np.arange(len(loss[1:])), loss[1:])], xlabel='Iteration', ylabel='misfit', logy=True)
        show_figure(None, show_results, title=False)


    #iCoM_fft_shown = FFT_Log(iCoM)
    iCoM_PS = Power_Spectrum_Log(iCoM)
    plt.figure()
    plt.imshow(iCoM_PS, cmap='gray')
    plt.title('iCoM Power Spectrum (log)')
    plt.xticks([])
    plt.yticks([])
    plt.clim([0,np.max(iCoM_PS)])
    plt.colorbar()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "iCoM_Power_Spectrum(log).png")
        plt.savefig(outfile, dpi=300)

    show_figure(None, show_results, title=False)


    plt.figure()
    plt.imshow(iCoM, cmap='gray')
    plt.title('iCoM')
    plt.xticks([])
    plt.yticks([])
    plt.colorbar()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "iCoM.png")
        plt.savefig(outfile, dpi=300)

    report_stack('icom', 'iCoM', iCoM, cmap='gray', link='com')
    report_stack('icom_ps', 'iCoM power spectrum (log)', iCoM_PS, cmap='gray')
    show_figure(None, show_results, title=False)



def dCoM_plot(dCoM, save_results=True, show_results=None):
    """Save (dCoM.tif) and plot the dCoM image.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("dCoM saving")
    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "dCoM.tif"), dCoM.astype(dtype=np.float32))

    plt.figure()
    plt.imshow(dCoM, cmap='gray')
    plt.title('dCoM')
    plt.xticks([])
    plt.yticks([])
    plt.colorbar()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "dCoM.png")
        plt.savefig(outfile, dpi=300)

    report_stack('dcom', 'dCoM', dCoM, cmap='gray')
    show_figure(None, show_results, title=False)



def WDD_plot(obj_fft, obj, plot_FFT=False, save_results=True, show_results=None):
    """Save (WDD_phase.tif, WDD_Obj_Complex.npy) and plot the phase and amplitude of the WDD object; plot_FFT also shows obj_fft.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("WDD saving")
    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "WDD_phase.tif"), np.angle(obj).astype(dtype=np.float32))
        np.save(os.path.join(_LOG_DIR, "WDD_Obj_Complex.npy"), obj)

    if plot_FFT:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        im1 = axes[0].imshow(np.log(np.abs(obj_fft)+1e-5), cmap='gray')
        axes[0].set_title('Amplitude Obj_FFT (log)')
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        divider1 = make_axes_locatable(axes[0])
        cax1 = divider1.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im1, cax=cax1)

        im2 = axes[1].imshow(np.angle(obj_fft), cmap='gray')
        axes[1].set_title('Phase Obj_FFT')
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        divider2 = make_axes_locatable(axes[1])
        cax2 = divider2.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im2, cax=cax2)

        plt.tight_layout()

        if save_results:
            outfile = os.path.join(_LOG_DIR, "WDD_Object_FFT.png")
            plt.savefig(outfile, dpi=300)

        report_stack('wdd_fft', 'WDD object spectrum (log amplitude | phase)', np.stack([np.log(np.abs(obj_fft)+1e-5), np.angle(obj_fft)]),
                     labels=['log amplitude', 'phase (rad)'], cmap='gray', per_slice=True)
        show_figure(fig, show_results, title=False)


    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im1 = axes[0].imshow(np.abs(obj), cmap='gray')
    axes[0].set_title('Amplitude Obj')
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im1, cax=cax1)

    im2 = axes[1].imshow(np.angle(obj), cmap='gray')
    axes[1].set_title('Phase Obj')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im2, cax=cax2)

    plt.tight_layout()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "WDD_Object.png")
        plt.savefig(outfile, dpi=300)

    report_stack('wdd_phase', 'WDD object phase', np.angle(obj), unit='rad', cmap='gray', link='wdd')
    report_stack('wdd_amp', 'WDD object amplitude', np.abs(obj), cmap='gray', link='wdd')
    report_stack('wdd_phase_ps', 'Power spectrum of the WDD object phase (log)', Power_Spectrum_Log(np.angle(obj)), cmap='gray')
    show_figure(fig, show_results, title=False)



def WDD_series_plot(obj_fft, obj_series, defocus_list, plot_FFT=False, save_results=True, show_results=None, max_grid_slices=16):
    """Save and plot a WDD defocus series (phase and amplitude for every defocus in defocus_list); plot_FFT also shows the spectra.
    save_results: save the figures and data into the run directory.
    max_grid_slices: the grid figure (one panel per defocus) is only made up to this number of defocus values.
    """

    _LOG_DIR = print_and_log("WDD defocus series saving")

    n_slice, sy, sx = obj_series.shape

    obj_phase = np.angle(obj_series).astype(dtype=np.float32)
    obj_abs = np.abs(obj_series).astype(dtype=np.float32)

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "WDD_phase_series.tif"), obj_phase, photometric='minisblack')
        tifffile.imwrite(os.path.join(_LOG_DIR, "WDD_amplitude_series.tif"), obj_abs, photometric='minisblack')
        np.save(os.path.join(_LOG_DIR, "WDD_Obj_Complex_series.npy"), obj_series)
        # np.savetxt(os.path.join(_LOG_DIR, "WDD_series_defocus_list.txt"), defocus_list)

    labels = [f'defocus {d:g} Å' for d in defocus_list]
    report_stack('wdd_series_phase', 'WDD defocus series, phase', obj_phase, labels=labels, unit='rad', cmap='gray', link='wdd_series')
    report_stack('wdd_series_amp', 'WDD defocus series, amplitude', obj_abs, labels=labels, cmap='gray', link='wdd_series')

    if plot_FFT:
        obj_fft = obj_fft[n_slice//2]

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        im1 = axes[0].imshow(np.log(np.abs(obj_fft)+1e-5), cmap='gray')
        axes[0].set_title('Amplitude Obj_FFT (log)')
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        divider1 = make_axes_locatable(axes[0])
        cax1 = divider1.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im1, cax=cax1)

        im2 = axes[1].imshow(np.angle(obj_fft), cmap='gray')
        axes[1].set_title('Phase Obj_FFT')
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        divider2 = make_axes_locatable(axes[1])
        cax2 = divider2.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im2, cax=cax2)

        plt.tight_layout()

        if save_results:
            outfile = os.path.join(_LOG_DIR, f"WDD_Object_FFT_at_df{defocus_list[n_slice//2]}.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=f'WDD object spectrum at defocus {defocus_list[n_slice//2]:g} Å')


    if n_slice > max_grid_slices:
        print_and_log(f'{n_slice} defocus values > max_grid_slices = {max_grid_slices}: the grid figure is skipped (all are in the report)')
        return

    object_shown_rows, object_shown_cols = get_subplot_grid(n_slice)

    Pmin, Pmax = obj_phase.min(), obj_phase.max()
    P_norm = plt.Normalize(vmin=Pmin, vmax=Pmax)

    fig, axes = plt.subplots(
                object_shown_rows,
                object_shown_cols,
                figsize=(object_shown_cols*4.7, object_shown_rows*4),
                constrained_layout=False
                )
    axes = np.array([axes]).flatten()

    for ax in axes[n_slice:]:
        ax.axis("off")

    fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
    cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

    sm = plt.cm.ScalarMappable(cmap='gray', norm=P_norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

    for i in range(n_slice):
        axes[i].imshow(obj_phase[i], cmap='gray', vmin=Pmin, vmax=Pmax)
        axes[i].set_title(f'Defocus {defocus_list[i]:g} Å', fontsize=10)
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    if save_results:
        outfile = os.path.join(_LOG_DIR, "WDD_series.png")
        plt.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title=False)



def SSB_plot(obj_fft, obj, plot_FFT=False, save_results=True, show_results=None):
    """Save (SSB_real.tif) and plot the SSB object (real part, which carries the phase information); plot_FFT also shows obj_fft.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("SSB saving")
    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "SSB_real.tif"), np.real(obj).astype(dtype=np.float32))


    if plot_FFT:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))

        im1 = axes[0].imshow(np.log(np.abs(obj_fft)+1e-5), cmap='gray')
        axes[0].set_title('Amplitude Obj_FFT (log)')
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        divider1 = make_axes_locatable(axes[0])
        cax1 = divider1.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im1, cax=cax1)

        im2 = axes[1].imshow(np.angle(obj_fft), cmap='gray')
        axes[1].set_title('Phase Obj_FFT')
        axes[1].set_xticks([])
        axes[1].set_yticks([])

        divider2 = make_axes_locatable(axes[1])
        cax2 = divider2.append_axes("right", size="5%", pad=0.2)
        fig.colorbar(im2, cax=cax2)

        plt.tight_layout()

        if save_results:
            outfile = os.path.join(_LOG_DIR, "SSB_Object_FFT.png")
            plt.savefig(outfile, dpi=300)

        report_stack('ssb_fft', 'SSB object spectrum (log amplitude | phase)', np.stack([np.log(np.abs(obj_fft)+1e-5), np.angle(obj_fft)]),
                     labels=['log amplitude', 'phase (rad)'], cmap='gray', per_slice=True)
        show_figure(fig, show_results, title=False)


    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im1 = axes[0].imshow(np.real(obj), cmap='gray')
    axes[0].set_title('Real Obj')
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im1, cax=cax1)

    im2 = axes[1].imshow(np.imag(obj), cmap='gray')
    axes[1].set_title('Imaginary Obj')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im2, cax=cax2)

    plt.tight_layout()

    if save_results:
        outfile = os.path.join(_LOG_DIR, "SSB_Object.png")
        plt.savefig(outfile, dpi=300)

    report_stack('ssb', 'SSB object (real part carries the phase information | imaginary part)', np.stack([np.real(obj), np.imag(obj)]),
                 labels=['real', 'imaginary'], cmap='gray', per_slice=True)
    report_stack('ssb_ps', 'Power spectrum of the SSB real part (log)', Power_Spectrum_Log(np.real(obj)), cmap='gray')
    show_figure(fig, show_results, title=False)



def LINV3D_plot(obj_fft, obj, z_list, save_results=True, show_results=None, max_grid_slices=16):
    """Save and plot the 3D LINV slices (real part) at depths z_list and their sum.
    save_results: save the figures and data into the run directory.
    max_grid_slices: the grid figure (one panel per slice) is only made up to this number of slices.
    """

    _LOG_DIR = print_and_log("3D LINV saving")

    n_slice, sy, sx = obj.shape
    dz = z_list[1] - z_list[0] if n_slice > 1 else 1.0

    obj_real = np.real(obj).astype(dtype=np.float32)

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "LINV3D_real.tif"), obj_real, photometric='minisblack')
        # np.savetxt(os.path.join(_LOG_DIR, "LINV3D_z_list.txt"), z_list)
        np.save(os.path.join(_LOG_DIR, "LINV3D_Obj_Fourier_Complex.npy"), obj_fft)

    report_stack('linv3d', f'3D LINV slices (real part), {n_slice} slices', obj_real, labels=[f'z = {z:.1f} Å' for z in z_list], cmap='gray',
                 link='linv3d', sections=True, zspacing=dz)


    if n_slice <= max_grid_slices:
        object_shown_rows, object_shown_cols = get_subplot_grid(n_slice)

        Pmin, Pmax = obj_real.min(), obj_real.max()
        P_norm = plt.Normalize(vmin=Pmin, vmax=Pmax)

        fig, axes = plt.subplots(
                    object_shown_rows,
                    object_shown_cols,
                    figsize=(object_shown_cols*4.7, object_shown_rows*4),
                    constrained_layout=False
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_slice:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=P_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="Phase [rad]")

        for i in range(n_slice):
            axes[i].imshow(obj_real[i], cmap='gray', vmin=Pmin, vmax=Pmax)
            axes[i].set_title(f'Phase {round(z_list[i])} Å slice', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "LINV3D_real.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=False)
    else:
        print_and_log(f'{n_slice} slices > max_grid_slices = {max_grid_slices}: the slice grid figure is skipped (all slices are in the report)')


    obj_real_sum = np.sum(obj_real, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im0 = axes[0].imshow(obj_real_sum, cmap='gray')
    axes[0].set_title('Summed Obj Real')
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im0, cax=cax1)

    summed_fft = np.log(np.sqrt(np.sum(np.abs(obj_fft)**2, axis=0))+1e-5)
    im1 = axes[1].imshow(summed_fft, cmap='gray')
    axes[1].set_title('Summed Obj FFT')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im1, cax=cax2)

    plt.tight_layout()

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, "LINV3D_real_Sum.tif"), obj_real_sum.astype(dtype=np.float32))
        outfile = os.path.join(_LOG_DIR, "LINV3D_Summed.png")
        plt.savefig(outfile, dpi=300)

    report_stack('linv3d_sum', '3D LINV summed (real part)', obj_real_sum, cmap='gray', link='linv3d')
    report_stack('linv3d_sum_fft', '3D LINV summed spectrum (log)', summed_fft, cmap='gray')
    show_figure(fig, show_results, title=False)




def aligned_BF_plot(Aligned_BF, name='acBF', save_results=True, cmap='gray', show_results=None):
    """Save ({name}.tif) and show an aligned bright-field (tcBF / acBF) image with colormap cmap.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log(f"{name} saving")
    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, f"{name}.tif"), Aligned_BF.astype(np.float32))

    PS = Power_Spectrum_Log(Aligned_BF)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im1 = axes[0].imshow(Aligned_BF, cmap=cmap)
    axes[0].set_title(name)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cax1 = make_axes_locatable(axes[0]).append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im1, cax=cax1)

    im2 = axes[1].imshow(PS, cmap=cmap)
    axes[1].set_title(f'{name} Power Spectrum (log)')
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cax2 = make_axes_locatable(axes[1]).append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im2, cax=cax2)

    plt.tight_layout()

    if save_results:
        plt.savefig(os.path.join(_LOG_DIR, f"{name}.png"), dpi=300)

    report_stack(name, name, Aligned_BF, cmap=cmap if cmap in ('gray', 'viridis', 'magma', 'inferno') else 'gray')
    report_stack(f'{name}_ps', f'{name} power spectrum (log)', PS, cmap='gray')
    show_figure(fig, show_results, title=False)




def aberration_fit_plot(info, save_results=True, show_results=None):
    """Plot the result of the acBF aberration fit: measured and fitted BF image shifts on the detector, residuals and
    the fit history. Saves the shift maps (Aberration_Fit_Shift_Map.npy).
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("Aberration fit saving")

    dy, dx = info['dy'], info['dx']
    jj, ii = info['jj'], info['ii']
    coeffs = info['coeffs']
    history = info['history']
    alpha_mrad = info['alpha'] * 1000

    def to_detector_map(values):
        """Place per-BF-pixel values onto a (dy, dx) detector map, NaN outside the fitted pixels."""
        detector_map = np.full((dy, dx), np.nan)
        detector_map[jj, ii] = values
        return detector_map

    shift_measured = info['shift_measured']
    shift_fit = info['shift_fit']
    axis_names = ['x', 'y']

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    shift_maps = []
    for k in range(2):
        maps = [to_detector_map(shift_measured[:, k]),
                to_detector_map(shift_fit[:, k]),
                to_detector_map(shift_measured[:, k] - shift_fit[:, k])]
        shift_maps.append(maps)

        vmax = max(np.nanmax(np.abs(maps[0])), np.nanmax(np.abs(maps[1])), 1e-12)
        vmax_residual = max(np.nanmax(np.abs(maps[2])), 1e-12)
        titles = [f'{axis_names[k]} shift measured', f'{axis_names[k]} shift fitted', f'{axis_names[k]} shift residual']

        for j in range(3):
            v = vmax_residual if j == 2 else vmax
            im = axes[k, j].imshow(maps[j], cmap='RdBu_r', vmin=-v, vmax=v)
            axes[k, j].set_title(titles[j])
            axes[k, j].set_xticks([])
            axes[k, j].set_yticks([])

            divider = make_axes_locatable(axes[k, j])
            cax = divider.append_axes('right', size='5%', pad=0.05)
            cbar = plt.colorbar(im, cax=cax)
            cbar.set_label('pixels')

    plt.tight_layout()

    if save_results:
        np.save(os.path.join(_LOG_DIR, "Aberration_Fit_Shift_Map.npy"),
                np.stack([shift_maps[0][0], shift_maps[1][0], shift_maps[0][1], shift_maps[1][1]]))    # measured x, measured y, fitted x, fitted y
        outfile = os.path.join(_LOG_DIR, "Aberration_Fit_Shift_Map.png")
        fig.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title='Aberration fit: BF image shifts on the detector (measured | fitted | residual)')


    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    chi_maps = [info['chi'], info['chi_wo_defocus']]
    chi_titles = [f'aberration function (rad), aperture {alpha_mrad:.1f} mrad', 'aberration function without defocus (rad)']

    for j in range(2):
        vmax = max(np.nanmax(np.abs(chi_maps[j])), 1e-12)
        im = axes[0, j].imshow(chi_maps[j], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        axes[0, j].set_title(chi_titles[j])
        axes[0, j].set_xticks([])
        axes[0, j].set_yticks([])

        divider = make_axes_locatable(axes[0, j])
        cax = divider.append_axes('right', size='5%', pad=0.05)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_label('rad')

    im = axes[1, 0].imshow(to_detector_map(info['rho']), cmap='gray', vmin=0, vmax=1)
    axes[1, 0].set_title('correlation of the virtual images')
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])

    divider = make_axes_locatable(axes[1, 0])
    cax = divider.append_axes('right', size='5%', pad=0.05)
    plt.colorbar(im, cax=cax)

    axes[1, 1].semilogy(history['iteration'], history['rms_shift_update'], marker='o', markersize=3, label='rms shift update')
    axes[1, 1].semilogy(history['iteration'], history['rms_fit_residual'], marker='o', markersize=3, label='rms fit residual')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('pixels')
    axes[1, 1].set_title('Fit Convergence')
    axes[1, 1].xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()

    if save_results:
        with open(os.path.join(_LOG_DIR, "Aberration_Coefficients.txt"), 'w') as f:
            f.write('# name  coefficient (A), defocus > 0: crossover after the sample\n')
            for name, value in coeffs.items():
                f.write(f'{name} {value:.8g}\n')
        outfile = os.path.join(_LOG_DIR, "Aberration_Fit_Summary.png")
        fig.savefig(outfile, dpi=300)

    report_stack('aberration_chi', 'Fitted aberration function', np.stack(chi_maps), labels=['with defocus', 'without defocus'], unit='rad', cmap='RdBu_r', symmetric=True, per_slice=True)
    show_figure(fig, show_results, title='Aberration fit summary')




def aligned_BF_series_plot(Aligned_BF_series, defocus_list, name='acBF', save_results=True, cmap='gray', show_results=None, max_grid_slices=16):
    """Save ({name}_series.tif) and plot an aligned bright-field defocus series.
    save_results: save the figures and data into the run directory.
    max_grid_slices: the grid figure (one panel per defocus) is only made up to this number of defocus values.
    """

    _LOG_DIR = print_and_log(f"{name} defocus series saving")

    n_slice, sy, sx = Aligned_BF_series.shape
    series = Aligned_BF_series.astype(dtype=np.float32)

    if save_results:
        tifffile.imwrite(os.path.join(_LOG_DIR, f"{name}_series.tif"), series, photometric='minisblack')
        # np.savetxt(os.path.join(_LOG_DIR, f"{name}_series_defocus_list.txt"), defocus_list)

    report_stack(f'{name}_series', f'{name} defocus series', series, labels=[f'defocus {d:g} Å' for d in defocus_list], cmap='gray')

    if n_slice > max_grid_slices:
        print_and_log(f'{n_slice} defocus values > max_grid_slices = {max_grid_slices}: the grid figure is skipped (all are in the report)')
        return

    series_shown_rows, series_shown_cols = get_subplot_grid(n_slice)

    Imin, Imax = series.min(), series.max()
    I_norm = plt.Normalize(vmin=Imin, vmax=Imax)

    fig, axes = plt.subplots(
                series_shown_rows,
                series_shown_cols,
                figsize=(series_shown_cols*4.7, series_shown_rows*4),
                constrained_layout=False
                )
    axes = np.array([axes]).flatten()

    for ax in axes[n_slice:]:
        ax.axis("off")

    fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
    cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=I_norm)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, label="Intensity [a.u.]")

    for i in range(n_slice):
        axes[i].imshow(series[i], cmap=cmap, vmin=Imin, vmax=Imax)
        axes[i].set_title(f'Defocus {defocus_list[i]:g} Å', fontsize=10)
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    if save_results:
        outfile = os.path.join(_LOG_DIR, f"{name}_series.png")
        plt.savefig(outfile, dpi=300)

    show_figure(fig, show_results, title=False)




def vSTEM_plot(vSTEM_siries, radius_list, save_results=True, show_results=None):
    """Save (one TIFF per detector) and plot the virtual STEM images of radius_list.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("vSTEM saving")

    n_pic = len(radius_list)

    shown_rows, shown_cols = get_subplot_grid(n_pic)


    fig, axes = plt.subplots(
                shown_rows,
                shown_cols,
                figsize=(shown_cols*4, shown_rows*4),
                )
    axes = np.array([axes]).flatten()

    for i in range(n_pic):
        axes[i].imshow(vSTEM_siries[i], cmap='gray')
        axes[i].set_title(f'vSTEM ({radius_list[i][0]} - {radius_list[i][1]}) Alpha')
        axes[i].set_xticks([])
        axes[i].set_yticks([])

        if save_results:
            tifffile.imwrite(os.path.join(_LOG_DIR, f"vSTEM_{radius_list[i][0]}-{radius_list[i][1]}_Alpha.tif"), vSTEM_siries[i].astype(dtype=np.float32))

    if save_results:
        outfile = os.path.join(_LOG_DIR, "vSTEM.png")
        plt.savefig(outfile, dpi=300)

    labels = [f'({r[0]} - {r[1]}) α' for r in radius_list]
    report_stack('vstem', 'vSTEM images', np.asarray(vSTEM_siries), labels=labels, cmap='gray', link='vstem', per_slice=True)
    show_figure(fig, show_results, title=False)


    fig, axes = plt.subplots(
                shown_rows,
                shown_cols,
                figsize=(shown_cols*4, shown_rows*4),
                )
    axes = np.array([axes]).flatten()

    for i in range(n_pic):
        axes[i].imshow(Power_Spectrum_Log(vSTEM_siries[i]), cmap='gray')
        axes[i].set_title(f'vSTEM PS (log) of ({radius_list[i][0]} - {radius_list[i][1]}) Alpha')
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    if save_results:
        outfile = os.path.join(_LOG_DIR, "vSTEM_Power_Spectrum.png")
        plt.savefig(outfile, dpi=300)

    report_stack('vstem_ps', 'vSTEM power spectra (log)', np.stack([Power_Spectrum_Log(im) for im in vSTEM_siries]), labels=labels, cmap='gray', per_slice=True)
    show_figure(fig, show_results, title=False)



def dimReduction_plot(W, H,
                    Lambda = None,
                    show_W = True,
                    show_H = True,
                    save_results = True,
                    show_results = None,
                    ):
    """Save (W.tif, H.tif) and plot the components of a dimension reduction.

    W: (K, sy, sx) real-space maps, H: (K, dy, dx) diffraction patterns, Lambda: PCA eigenvalues (scree plot) or None.
    show_W, show_H select the panels.
    save_results: save the figures and data into the run directory.
    """

    _LOG_DIR = print_and_log("Dimensional Reduction results saving")

    n_comp, sy, sx = W.shape
    n_comp, dy, dx = H.shape


    if Lambda is not None:
        Lambda = np.diag(Lambda) if np.ndim(Lambda) == 2 else np.asarray(Lambda).ravel()
        Lambda = np.maximum(Lambda, 0)
        explained_ratio = Lambda / max(Lambda.sum(), 1e-12)
        cumulative_ratio = np.cumsum(explained_ratio)
        components = np.arange(1, len(Lambda) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        axes[0].plot(components, Lambda, 'o-', color='black', markersize=3)
        axes[0].set(xlabel='Principal Component', ylabel='Eigenvalue', title='PCA Scree Plot')
        axes[0].margins(x=0.05, y=0.1)
        axes[0].grid(True, linestyle='--', alpha=0.3)

        axes[1].plot(components, cumulative_ratio * 100, color='black')
        axes[1].set(xlabel='Number of Principal Components', ylabel='Cumulative Explained Variance (%)', title='Cumulative Explained Variance', ylim=(-5, 105))
        axes[1].margins(x=0.05)

        for threshold in [90, 95, 99]:
            axes[1].axhline(threshold, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

        for threshold in [0.90, 0.95, 0.99]:
            idx = np.searchsorted(cumulative_ratio, threshold)
            if idx < len(Lambda):
                axes[1].axvline(idx + 1, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)

        for ax in axes:
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(True, linestyle='--', alpha=0.3)

        fig.tight_layout()

        if save_results:
            plt.savefig(os.path.join(_LOG_DIR, "PCA Eigenvalues.png"), dpi=300, bbox_inches='tight', pad_inches=0.15)

        report_curves('pca_scree', 'PCA scree plot', [('eigenvalue', components, Lambda)], xlabel='principal component', ylabel='eigenvalue', logy=True, markers=True)
        report_curves('pca_cumulative', 'Cumulative explained variance', [('cumulative explained variance (%)', components, cumulative_ratio * 100)],
                      xlabel='number of principal components', ylabel='%', markers=True)
        show_figure(fig, show_results, title=False)


    if save_results:
        # np.save(os.path.join(_LOG_DIR, "W.npy"), W)
        # np.save(os.path.join(_LOG_DIR, "H.npy"), H)
        tifffile.imwrite(os.path.join(_LOG_DIR, "W.tif"), W, photometric='minisblack')
        tifffile.imwrite(os.path.join(_LOG_DIR, "H.tif"), H, photometric='minisblack')

    labels = [f'component {i+1}' for i in range(n_comp)]
    report_stack('dr_W', 'Component weights W (real space)', W, labels=labels, cmap='gray', link='dr_components', per_slice=True)
    report_stack('dr_H', 'Components H (diffraction space)', H, labels=labels, cmap='gray', link='dr_components', per_slice=True)

    n_shown_max = 30
    if n_comp > n_shown_max:
        n_comp = n_shown_max
        W = W[:n_shown_max]
        H = H[:n_shown_max]

    comp_shown_rows, comp_shown_cols = get_subplot_grid(n_comp)

    Wmin, Wmax = W.min(), W.max()
    W_norm = plt.Normalize(vmin=Wmin, vmax=Wmax)

    Hmin, Hmax = H.min(), H.max()
    H_norm = plt.Normalize(vmin=Hmin, vmax=Hmax)

    if show_W:
        fig, axes = plt.subplots(
                    comp_shown_rows,
                    comp_shown_cols,
                    figsize=(comp_shown_cols*4.7, comp_shown_rows*4),
                    constrained_layout=False
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_comp:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=W_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="W")

        for i in range(n_comp):
            axes[i].imshow(W[i], cmap='gray', vmin=Wmin, vmax=Wmax)
            axes[i].set_title(f'Weight of {(i+1)}th Component', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Dimensional Reduction Weights.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=False)

    if show_H:
        fig, axes = plt.subplots(
                    comp_shown_rows,
                    comp_shown_cols,
                    figsize=(comp_shown_cols*4.7, comp_shown_rows*4),
                    constrained_layout=False
                    )
        axes = np.array([axes]).flatten()

        for ax in axes[n_comp:]:
            ax.axis("off")

        fig.subplots_adjust(wspace=0.2, hspace=0.2, left=0.03, right=0.85, top=0.97, bottom=0.03)
        cbar_ax = fig.add_axes([0.88, 0.03, 0.02, 0.94])  # [left, bottom, width, height]

        sm = plt.cm.ScalarMappable(cmap='gray', norm=H_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax, label="W")

        for i in range(n_comp):
            axes[i].imshow(H[i], cmap='gray', vmin=Hmin, vmax=Hmax)
            axes[i].set_title(f'{(i+1)}th Component', fontsize=10)
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        if save_results:
            outfile = os.path.join(_LOG_DIR, "Dimensional Reduction Components.png")
            plt.savefig(outfile, dpi=300)

        show_figure(fig, show_results, title=False)




# ---------------------------------------------------------------- plots of the initialization / engines (moved here from iterPtycho.py)

def initial_probe_plot(probe0, show_results=None):
    """Plot the amplitude and phase of the initial probe (initialize_iterPtycho_probe with show_probe0=True)."""

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    im1 = axes[0].imshow(np.abs(probe0), cmap='gray')
    axes[0].set_title('Amplitude Prb0')
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    divider1 = make_axes_locatable(axes[0])
    cax1 = divider1.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im1, cax=cax1)

    im2 = axes[1].imshow(np.angle(probe0), cmap='jet')
    axes[1].set_title('Phase Prb0')
    axes[1].set_xticks([])
    axes[1].set_yticks([])

    divider2 = make_axes_locatable(axes[1])
    cax2 = divider2.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(im2, cax=cax2)

    plt.tight_layout()
    show_figure(fig, show_results, title='Initial probe (amplitude | phase)')



def initial_probe_mixstates_plot(proben, show_results=None):
    """Plot the initial mixed-state probe: complex image, amplitude and phase of every state with its energy fraction
    (initialize_iterPtycho_probe_mixstates with show_probe_mixstates=True)."""

    n_state = proben.shape[0]
    probe_shown_rows, probe_shown_cols = get_subplot_grid(n_state)

    energy_n = np.sum(np.abs(proben)**2, axis=(1,2))
    plt.figure()
    for i in range(n_state):
        print('  energy of '+str(i+1)+'th probe mode after: '+str(energy_n[i]))
        energy_pp = energy_n[i]/np.sum(energy_n)*100
        plt.subplot(probe_shown_rows, probe_shown_cols, i+1)
        RGB_Complex_Plot(proben[i])
        plt.title('energy proportion: {:^3.0f}%'.format(energy_pp))
    show_figure(None, show_results, title='Initial probe states (hue = phase, brightness = amplitude)')

    plt.figure()
    for i in range(n_state):
        energy_pp = energy_n[i]/np.sum(energy_n)*100
        plt.subplot(probe_shown_rows, probe_shown_cols, i+1)
        plt.imshow(np.abs(proben[i]), cmap='gray')
        plt.title('Amplitude of '+str(i+1)+'th probe\nenergy proportion: {:^3.0f}%'.format(energy_pp))
        plt.xticks([])
        plt.yticks([])
        plt.colorbar()
    show_figure(None, show_results, title='Initial probe states, amplitude')

    plt.figure()
    for i in range(n_state):
        energy_pp = energy_n[i]/np.sum(energy_n)*100
        plt.subplot(probe_shown_rows, probe_shown_cols, i+1)
        plt.imshow(np.angle(proben[i]), cmap='jet')
        plt.title('Phase of '+str(i+1)+'th probe\nenergy proportion: {:^3.0f}%'.format(energy_pp))
        plt.xticks([])
        plt.yticks([])
        plt.colorbar()
    show_figure(None, show_results, title='Initial probe states, phase')



def position_cluster_plot(spatial_blocks, n_block, show_results=None):
    """Plot the scan positions coloured by their block (scan_position_clustering with plot_cluster=True)."""

    print('real n_block: '+str(len(spatial_blocks)))
    plt.figure(figsize=(8, 8))
    for cluster_id, block in enumerate(spatial_blocks):
        block_cpu = block[:, 2:4].cpu().numpy()
        plt.scatter(block_cpu[:, 1], block_cpu[:, 0], s=3, label=f'Cluster {cluster_id}')
    plt.gca().invert_yaxis()
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title(f'Spatial Clustering: {n_block} Blocks')
    plt.tight_layout()
    show_figure(None, show_results)



def interrupted_error_plot(err, show_results=None):
    """Plot the error curve up to the iteration where the reconstruction stopped (error became NaN).

    In 'end' mode the waiting figures are shown at once, because the run stops with an error right after this plot.
    """

    plt.figure(figsize=(6,4))
    plt.semilogy(range(len(err)), err, color='red')
    plt.xlabel("Iteration")
    plt.ylabel("Error")
    plt.title("Convergence Curve at Interruption", color='red')
    plt.tight_layout()
    report_curves('error_interrupted', 'Convergence curve at interruption (error became NaN)', [('error', np.arange(len(err)), err)], xlabel='Iteration', ylabel='Error', logy=True)
    mode = resolve_show(show_results)
    show_figure(None, mode, title=False)
    if mode == 'end':
        show_pending()



def CBED_picker_report(background, pick_iy, pick_ix, measured, calculated):
    """Report only: interactive comparison of measured and calculated CBEDs at the positions (pick_iy, pick_ix) of the scan grid."""
    report_cbed_picker('CBED picker: measured vs calculated CBED', background, pick_iy, pick_ix, measured, calculated)



def virtual_detector_report(rings, edges, paCBED, center_dy, center_dx, aperture_radius):
    """Report only: interactive virtual annular detector from the ring images of vSTEM."""
    report_virtual_detector('Interactive virtual detector', rings, edges, paCBED, center_dy, center_dx, aperture_radius)
