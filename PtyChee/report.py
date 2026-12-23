"""
Author: Zeyu Wang
Date: December 2026
Description: "figure display modes and interactive HTML reports"
"""

import os
import io
import json
import time
import base64
import html
import inspect
import functools
import traceback
from datetime import datetime

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from .utils import print_and_log, get_log_dir, set_log_dir
from ._report_js import REPORT_CSS, REPORT_JS


_SHOW_MODES = ('end', 'none', 'nonblock', 'block')
_RUN_SHOW = None            # show mode of the running run_* function, None outside of a run
_PENDING = []               # figures waiting to be shown at the end of the run ('end' mode)
_REPORT = None              # report of the running run_* function, None = no report
_LUT_NAMES = ('gray', 'viridis', 'magma', 'inferno', 'twilight', 'RdBu_r', 'jet', 'hsv')



# ---------------------------------------------------------------- display modes

def resolve_show(show_results=None):
    """Display mode of a figure: show_results itself, or the mode of the running run_* when None ('block' outside a run).

    'end'     : figures are kept and shown together at the end of the run (one blocking window session).
    'none'    : figures are only saved (and put into the report), then closed.
    'nonblock': every figure is shown at once and the program continues.
    'block'   : every figure is shown at once and the program waits until it is closed (the original behaviour).
    """
    if show_results is None:
        show_results = _RUN_SHOW if _RUN_SHOW is not None else 'block'
    if show_results not in _SHOW_MODES:
        raise ValueError(f"show_results must be one of {_SHOW_MODES}")
    return show_results



def show_figure(fig=None, show_results=None, title=None):
    """Show / keep / close a finished figure according to the display mode, and add it to the active report.

    fig: the figure (default: current figure). title: caption in the report (default: from the figure titles);
    title=False keeps the figure out of the report (used when the report shows the same data interactively).
    """
    fig = plt.gcf() if fig is None else fig
    mode = resolve_show(show_results)
    if _REPORT is not None and title is not False:
        _REPORT.add_figure(fig, title)
    if mode == 'block':
        plt.show()
    elif mode == 'nonblock':
        plt.show(block=False)
        plt.pause(0.05)
    elif mode == 'end':
        matplotlib.rcParams['figure.max_open_warning'] = 0          # all figures of the run stay open until the end
        _PENDING.append(fig)
    else:
        plt.close(fig)



def show_pending():
    """Show all figures kept in 'end' mode in one blocking window session, then close them."""
    global _PENDING
    figs = [f for f in _PENDING if plt.fignum_exists(f.number)]
    _PENDING = []
    if figs:
        if matplotlib.get_backend().lower() not in ('agg', 'pdf', 'ps', 'svg', 'pgf', 'cairo', 'template'):    # non-interactive backends cannot show
            plt.show()
        for f in figs:
            plt.close(f)



# ---------------------------------------------------------------- data encoding

def _finite_float(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _encode_slices(stack):
    """(n, h, w) real stack -> base64 uint16 (little-endian) with an offset and a step per slice, 65535 = NaN."""
    stack = np.asarray(stack, dtype=np.float64)
    n = stack.shape[0]
    q = np.empty(stack.shape, dtype='<u2')
    lo_list, sc_list = [], []
    for k in range(n):
        a = stack[k]
        finite = np.isfinite(a)
        if finite.any():
            lo, hi = float(a[finite].min()), float(a[finite].max())
        else:
            lo, hi = 0.0, 0.0
        sc = (hi - lo) / 65534 if hi > lo else 1.0
        q[k] = np.where(finite, np.clip(np.round((np.where(finite, a, lo) - lo) / sc), 0, 65534), 65535)
        lo_list.append(lo)
        sc_list.append(sc)
    return {'b64': base64.b64encode(q.tobytes()).decode('ascii'), 'lo': lo_list, 'sc': sc_list}


def _window(stack, symmetric=False, transform='linear', p=(0.1, 99.9)):
    """Default display window: percentiles of the (transformed) values of the whole stack."""
    a = np.asarray(stack, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return [0.0, 1.0]
    if a.size > 2_000_000:
        a = a[np.linspace(0, a.size - 1, 2_000_000).astype(np.int64)]
    if transform == 'log':
        pos = a[a > 0]
        eps = pos.max() * 1e-6 if pos.size else 1e-12
        a = np.log10(np.maximum(a, eps))
    elif transform == 'sqrt':
        a = np.sqrt(np.maximum(a, 0))
    lo, hi = np.percentile(a, p)
    if symmetric:
        m = max(abs(lo), abs(hi), 1e-30)
        lo, hi = -m, m
    if hi <= lo:
        hi = lo + 1e-12
    return [float(lo), float(hi)]


def _luts():
    out = {}
    for name in _LUT_NAMES:
        rgb = (plt.get_cmap(name)(np.linspace(0, 1, 256))[:, :3] * 255).round().astype(int)
        out[name] = rgb.ravel().tolist()
    return out


def _fmt_value(v):
    if isinstance(v, np.ndarray):
        return f'array{v.shape} {v.dtype}'
    if isinstance(v, (list, tuple)) and len(v) > 12:
        return f'{type(v).__name__} of {len(v)} items: ' + repr(list(v[:6]))[:-1] + ', ...]'
    s = repr(v)
    return s if len(s) <= 300 else s[:300] + ' ...'



# ---------------------------------------------------------------- report

class _Report:
    """Collects the figures, interactive images, curves and key results of one run_* call and writes the HTML."""

    def __init__(self, method, file, params, defaults, mode, max_mb):
        self.method = method
        self.file = file
        self.params = params
        self.defaults = defaults
        self.mode = mode
        self.budget = max_mb * 2**20
        self.used = 0
        self.items = []
        self.metrics = []
        self.keys = set()
        self.t0 = time.time()
        self.start_text = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.dir = get_log_dir()
        stem = f'report_{method}'
        k = 1
        while os.path.exists(os.path.join(self.dir, stem + '.html')):
            k += 1
            stem = f'report_{method}_{k}'
        self.stem = stem
        self.files_rel = f'report_files/{stem}'
        self.files_dir = os.path.join(self.dir, 'report_files', stem)
        log_path = os.path.join(self.dir, 'log.txt')
        self.log_offset = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        self.n_files = 0

    # -- helpers
    def _key(self, key):
        base = key
        k = 1
        while key in self.keys:
            k += 1
            key = f'{base}_{k}'
        self.keys.add(key)
        return key

    def _file(self, ext):
        os.makedirs(self.files_dir, exist_ok=True)
        self.n_files += 1
        name = f'{self.n_files:03d}.{ext}'
        return os.path.join(self.files_dir, name), f'{self.files_rel}/{name}'

    def _can_embed(self, nbytes):
        if self.mode != 'full':
            return False
        if self.used + nbytes > self.budget:
            print_and_log(f'report: size limit report_max_mb reached, this item is stored as PNG files (no values)')
            return False
        self.used += nbytes
        return True

    # -- items
    def add_figure(self, fig, title=None):
        if title is None:
            title = fig._suptitle.get_text() if fig._suptitle is not None else ''
            if not title:
                title = ' | '.join(t for t in (ax.get_title() for ax in fig.axes) if t)[:120] or f'Figure {len(self.items) + 1}'
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150)
        png = buf.getvalue()
        if self._can_embed(len(png) * 4 // 3):
            src = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
        else:
            path, src = self._file('png')
            with open(path, 'wb') as f:
                f.write(png)
        self.items.append({'type': 'figure', 'title': str(title), 'src': src})

    def add_stack(self, key, title, stack, labels=None, unit='', cmap='gray', link=None, link_display=False,
                  sections=False, zspacing=None, pixel_size=None, pixel_unit='Å', symmetric=False, transform='linear', note=None, per_slice=False):
        stack = np.asarray(stack)
        if stack.ndim == 2:
            stack = stack[None]
        stack = np.real(stack).astype(np.float64)
        n, h, w = stack.shape
        win = _window(stack, symmetric, transform)
        wins = [_window(stack[k], symmetric, transform) for k in range(n)] if per_slice else None
        item = {'type': 'stack', 'key': self._key(key), 'title': title, 'n': n, 'h': h, 'w': w,
                'labels': [str(s) for s in labels] if labels is not None else [str(i + 1) for i in range(n)],
                'unit': unit, 'cmap': cmap, 'link': link, 'linkDisplay': bool(link_display), 'sections': bool(sections) and n > 1,
                'zspacing': _finite_float(zspacing) if zspacing is not None else None,
                'pixelSize': _finite_float(pixel_size) if pixel_size is not None else None, 'pixelUnit': pixel_unit,
                'symmetric': bool(symmetric), 'transform': transform, 'win': wins[0] if per_slice else win, 'wins': wins, 'note': note}
        if self._can_embed(n * h * w * 2 * 4 // 3):
            item['data'] = _encode_slices(stack)
        else:
            srcs = []
            for k in range(n):
                path, src = self._file('png')
                a = stack[k]
                if transform == 'log':
                    pos = stack[stack > 0]
                    a = np.log10(np.maximum(a, pos.max() * 1e-6 if pos.size else 1e-12))
                elif transform == 'sqrt':
                    a = np.sqrt(np.maximum(a, 0))
                wk = wins[k] if per_slice else win
                plt.imsave(path, np.nan_to_num(a, nan=wk[0]), cmap=cmap, vmin=wk[0], vmax=wk[1])
                srcs.append(src)
            item['srcs'] = srcs
        self.items.append(item)

    def add_curves(self, key, title, series, xlabel='', ylabel='', logy=False, vlines=None, markers=False, note=None):
        out = []
        for name, x, y in series:
            x = np.asarray(x, dtype=np.float64).ravel()
            y = np.asarray(y, dtype=np.float64).ravel()
            out.append({'name': str(name), 'x': [_finite_float(v) for v in x], 'y': [_finite_float(v) for v in y]})
        self.items.append({'type': 'curves', 'key': self._key(key), 'title': title, 'series': out, 'xlabel': xlabel,
                           'ylabel': ylabel, 'logy': bool(logy), 'markers': bool(markers),
                           'vlines': [{'x': float(v), 'label': str(l)} for v, l in (vlines or [])], 'note': note})

    def add_special(self, item, nbytes):
        if not self._can_embed(nbytes):
            print_and_log(f"report: '{item['title']}' needs report='full' (data embedded) and is skipped")
            return
        item['key'] = self._key(item.get('key', item['type']))
        self.items.append(item)

    def add_section(self, title):
        self.items.append({'type': 'section', 'title': title})

    def add_text(self, title, text):
        self.items.append({'type': 'text', 'title': title, 'text': str(text)})

    def add_metrics(self, metrics):
        for k, v in metrics.items():
            if isinstance(v, (float, np.floating)):
                v = f'{float(v):.6g}'
            self.metrics.append((str(k), str(v)))

    # -- writing
    def payload(self, status):
        return {'kind': 'report', 'method': self.method, 'file': str(self.file), 'start': self.start_text,
                'duration': time.time() - self.t0, 'status': status, 'mode': self.mode,
                'params': [{'name': k, 'value': _fmt_value(v), 'default': (None if k not in self.defaults else _same(v, self.defaults[k]))}
                           for k, v in self.params.items() if k != 'data_4D'],
                'metrics': self.metrics, 'items': self.items}

    def write(self, status, tb=None):
        log_path = os.path.join(self.dir, 'log.txt')
        log_text = ''
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
                f.seek(self.log_offset)
                log_text = f.read()
        if tb:
            log_text += '\n' + tb
        p = self.payload(status)
        path = os.path.join(self.dir, self.stem + '.html')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(_page(f'PtyChee {self.method} report', _report_header(p), p, log_text))
        return path


def _same(a, b):
    """True when a run argument equals its default (numbers compared by value, bool only with bool)."""
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return False
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, bool) or isinstance(b, bool):
            return isinstance(a, bool) and isinstance(b, bool) and a == b
        return bool(a == b)
    except Exception:
        return False


_HINT = ('Images: click into an image, then mouse wheel = zoom (Ctrl + wheel zooms at once), drag = pan, double click = reset view, ' +
         '&larr; / &rarr; = previous / next slice, hover = value. Curves: drag = zoom, double click = reset. Figures: click to enlarge.')


def _report_header(p):
    e = html.escape
    status_cls = 'ok' if p['status'] == 'finished' else 'bad'
    rows = ''.join(f'<tr class="{"req" if q["default"] is None else ("" if q["default"] else "nondef")}"><td>{e(q["name"])}</td><td>{e(q["value"])}</td></tr>' for q in p['params'])
    metrics = ''.join(f'<tr><td>{e(k)}</td><td>{e(v)}</td></tr>' for k, v in p['metrics'])
    return (f'<header><h1>PtyChee · {e(p["method"])}</h1>'
            f'<div class="meta">File: <b>{e(p["file"])}</b> · started {e(p["start"])} · duration {p["duration"]:.1f} s · '
            f'<span class="{status_cls}">{e(p["status"])}</span> · report mode: {e(p["mode"])}</div>'
            f'<div class="meta" style="opacity:.8">{_HINT}</div></header>'
            f'<nav id="toc"></nav>'
            + (f'<section class="card"><h2 id="sec-metrics">Key results</h2><table class="kv">{metrics}</table></section>' if metrics else '')
            + f'<section class="card"><h2 id="sec-params">Parameters</h2>'
            f'<label class="small"><input type="checkbox" id="nondef-only"> show only the required and the non-default values (non-default values are bold)</label>'
            f'<table class="kv params">{rows}</table></section>')


def _page(title, header_html, payload, log_text):
    data = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    luts = json.dumps(_luts(), separators=(',', ':'))
    log_html = (f'<section class="card"><details><summary><h2 style="display:inline" id="sec-log">Log</h2></summary>'
                f'<pre class="log">{html.escape(log_text)}</pre></details></section>') if log_text else ''
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>'
            f'<style>{REPORT_CSS}</style></head><body>{header_html}<main id="items"></main>{log_html}'
            f'<div id="lightbox"><img alt=""></div>'
            f'<script type="application/json" id="ptychee-luts">{luts}</script>'
            f'<script type="application/json" id="ptychee-data">{data}</script>'
            f'<script>{REPORT_JS}</script></body></html>')



# ---------------------------------------------------------------- public API used by output.py / run.py

def report_active():
    """True when a report is being collected (inside a run_* call with report enabled)."""
    return _REPORT is not None


def report_full():
    """True when the active report embeds data (report='full'), i.e. value read-out and data tools are available."""
    return _REPORT is not None and _REPORT.mode == 'full'


def report_section(title):
    """Start a new section (heading) in the active report."""
    if _REPORT is not None:
        _REPORT.add_section(title)


def report_stack(key, title, stack, **kwargs):
    """Add an interactive image or image stack (n, h, w) to the active report (see _Report.add_stack for the options)."""
    if _REPORT is not None:
        _REPORT.add_stack(key, title, stack, **kwargs)


def report_curves(key, title, series, **kwargs):
    """Add an interactive line plot to the active report; series is a list of (name, x, y)."""
    if _REPORT is not None:
        _REPORT.add_curves(key, title, series, **kwargs)


def report_metrics(**metrics):
    """Add key results (name = value) to the table at the top of the active report."""
    if _REPORT is not None:
        _REPORT.add_metrics(metrics)


def report_text(title, text):
    """Add a block of preformatted text to the active report."""
    if _REPORT is not None:
        _REPORT.add_text(title, text)


def report_cbed_picker(title, background, pick_iy, pick_ix, measured, calculated, unit='counts'):
    """Add the CBED picker: click a marked scan position on background (sy, sx) to compare its measured and calculated CBED."""
    if _REPORT is None:
        return
    measured = np.asarray(measured, dtype=np.float64)
    calculated = np.asarray(calculated, dtype=np.float64)
    n, dy, dx = measured.shape
    bg = np.asarray(background, dtype=np.float64)
    r = np.abs(measured - calculated).sum(axis=(1, 2)) / np.maximum(np.abs(measured).sum(axis=(1, 2)), 1e-30)
    item = {'type': 'cbedpick', 'title': title, 'n': n, 'h': dy, 'w': dx, 'sy': bg.shape[0], 'sx': bg.shape[1],
            'iy': [int(v) for v in pick_iy], 'ix': [int(v) for v in pick_ix], 'rfactor': [float(v) for v in r], 'unit': unit,
            'bg': _encode_slices(bg[None]), 'bgWin': _window(bg),
            'meas': _encode_slices(measured), 'calc': _encode_slices(calculated)}
    _REPORT.add_special(item, (2 * n * dy * dx + bg.size) * 2 * 4 // 3)


def report_virtual_detector(title, rings, edges, paCBED, center_dy, center_dx, aperture_radius):
    """Add the interactive virtual detector: rings (n, sy, sx) are the images of the annuli edges[i] - edges[i+1] (units of alpha)."""
    if _REPORT is None:
        return
    rings = np.asarray(rings, dtype=np.float64)
    n, sy, sx = rings.shape
    pac = np.asarray(paCBED, dtype=np.float64)
    item = {'type': 'vdet', 'title': title, 'n': n, 'sy': sy, 'sx': sx, 'dy': pac.shape[0], 'dx': pac.shape[1],
            'edges': [float(v) for v in edges], 'cy': float(center_dy), 'cx': float(center_dx), 'apr': float(aperture_radius),
            'rings': _encode_slices(rings), 'pac': _encode_slices(pac[None]), 'pacWin': _window(pac, transform='log')}
    _REPORT.add_special(item, (rings.size + pac.size) * 2 * 4 // 3)


def report_position_map(title, pos_y, pos_x, shift_y, shift_x, grid_iy, grid_ix, sy, sx, unit='px'):
    """Add the interactive position correction view: original positions (pos_y, pos_x) and their corrections
    (shift_y, shift_x) in the scan frame, with the scan grid indices (grid_iy, grid_ix) of a (sy, sx) scan for the shift maps."""
    if _REPORT is None:
        return
    rows = np.stack([np.asarray(a, dtype=np.float64).ravel() for a in (pos_y, pos_x, shift_y, shift_x)])
    n = rows.shape[1]
    item = {'type': 'posmap', 'title': title, 'n': n, 'sy': int(sy), 'sx': int(sx), 'unit': unit,
            'iy': [int(v) for v in grid_iy], 'ix': [int(v) for v in grid_ix], 'xy': _encode_slices(rows[:, None, :])}
    _REPORT.add_special(item, rows.size * 2 * 4 // 3 + n * 12)


def report_vector_map(title, vx, vy, unit='', names=('x', 'y'), note=None):
    """Add an interactive vector field on a grid (e.g. the local tilts of the adaptive propagator): vx, vy (sy, sx).
    Shown as maps of |v|, v_x, v_y and the direction, with arrows on top, hover / click values and mean subtraction."""
    if _REPORT is None:
        return
    vx = np.asarray(vx, dtype=np.float64)
    vy = np.asarray(vy, dtype=np.float64)
    sy, sx = vx.shape
    item = {'type': 'vecmap', 'title': title, 'sy': sy, 'sx': sx, 'unit': unit, 'names': list(names), 'note': note,
            'v': _encode_slices(np.stack([vx, vy]))}
    _REPORT.add_special(item, 2 * vx.size * 2 * 4 // 3)


def ptychee_run(method):
    """Decorator of the run_* functions: display mode, report collection and writing (also when the run fails).

    Reads the arguments show_results ('end' default), report ('full', 'light' or None) and report_max_mb of the run.
    """
    def decorator(fn):
        sig = inspect.signature(fn)
        defaults = {k: v.default for k, v in sig.parameters.items() if v.default is not inspect.Parameter.empty}

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            global _RUN_SHOW, _REPORT
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            p = dict(bound.arguments)
            show = resolve_show(p.get('show_results', 'end') or 'end')
            mode = p.get('report', None)
            if mode not in (None, False, 'full', 'light'):
                raise ValueError("report must be 'full', 'light' or None")
            resume_dir = p.get('resume_dir', None)
            if resume_dir is not None:      # continue in the directory of the earlier run
                prev_dir = set_log_dir(resume_dir)
            prev_show, prev_report = _RUN_SHOW, _REPORT
            _RUN_SHOW = show
            own_report = mode and _REPORT is None
            if own_report:
                _REPORT = _Report(method, p.get('file', ''), p, defaults, mode, p.get('report_max_mb', 200))
            status, tb = 'finished', None
            try:
                return fn(*args, **kwargs)
            except BaseException as err:
                status = f'failed: {type(err).__name__}: {err}'
                tb = traceback.format_exc()
                raise
            finally:
                if own_report:
                    try:
                        path = _REPORT.write(status, tb)
                        print_and_log(f'report: {os.path.abspath(path)}')
                    finally:
                        _REPORT = prev_report
                _RUN_SHOW = prev_show
                if resume_dir is not None:
                    set_log_dir(prev_dir)
                if show == 'end' and prev_show is None:
                    show_pending()
        return wrapper
    return decorator



# ---------------------------------------------------------------- comparison of two reports

def _read_payload(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    tag = '<script type="application/json" id="ptychee-data">'
    i = text.find(tag)
    j = text.find('</script>', i)
    if i < 0 or j < 0:
        raise ValueError(f'{path} is not a PtyChee report')
    return json.loads(text[i + len(tag):j])


def _find_report(path):
    if os.path.isdir(path):
        found = sorted(f for f in os.listdir(path) if f.startswith('report_') and f.endswith('.html'))
        if not found:
            raise ValueError(f'no report_*.html in {path}')
        if len(found) > 1:
            print_and_log(f'compare_reports: {path} holds {found}, using {found[0]}')
        return os.path.join(path, found[0])
    return path


def compare_reports(report_a, report_b, out=None, labels=('A', 'B')):
    """Side-by-side comparison page of two PtyChee reports (a report_*.html file or the results folder holding it).

    Parameters that differ are highlighted, curves are overlaid, images of the same name are shown linked side by side,
    with a swipe / blink view and, when both reports hold the data, the difference A - B. Figures are shown side by side.
    out: output HTML path (default: compare_<A folder>_vs_<B folder>.html in the current directory). Returns the path.
    """
    pa, pb = _find_report(report_a), _find_report(report_b)
    A, B = _read_payload(pa), _read_payload(pb)
    if out is None:
        name_a = os.path.basename(os.path.dirname(os.path.abspath(pa)))
        name_b = os.path.basename(os.path.dirname(os.path.abspath(pb)))
        out = f'compare_{name_a}_vs_{name_b}.html'
    out_dir = os.path.dirname(os.path.abspath(out))

    def fix_paths(item, report_path):
        base = os.path.dirname(os.path.abspath(report_path))
        def fix(src):
            if src.startswith('data:'):
                return src
            return os.path.relpath(os.path.join(base, src), out_dir).replace('\\', '/')
        item = dict(item)
        if 'src' in item:
            item['src'] = fix(item['src'])
        if 'srcs' in item:
            item['srcs'] = [fix(s) for s in item['srcs']]
        return item

    def index(payload, report_path):
        d = {}
        for it in payload['items']:
            if it['type'] in ('section', 'text'):
                continue
            key = (it['type'], it.get('key') or it.get('title'))
            if key in d:
                k = 2
                while (key[0], f'{key[1]}#{k}') in d:
                    k += 1
                key = (key[0], f'{key[1]}#{k}')
            d[key] = fix_paths(it, report_path)
        return d

    ia, ib = index(A, pa), index(B, pb)
    items, only_a, only_b = [], [], []
    for key, it in ia.items():
        if key in ib:
            items.append({'type': 'cmp', 'title': it['title'], 'A': it, 'B': ib[key]})
        else:
            only_a.append(it['title'])
    only_b = [it['title'] for key, it in ib.items() if key not in ia]

    e = html.escape
    pa_d = {q['name']: q for q in A['params']}
    pb_d = {q['name']: q for q in B['params']}
    rows = ''
    for name in list(pa_d) + [n for n in pb_d if n not in pa_d]:
        va = pa_d.get(name, {}).get('value', '—')
        vb = pb_d.get(name, {}).get('value', '—')
        rows += f'<tr class="{"diff" if va != vb else "same"}"><td>{e(name)}</td><td>{e(va)}</td><td>{e(vb)}</td></tr>'
    ma, mb = dict(A['metrics']), dict(B['metrics'])
    mrows = ''.join(f'<tr class="{"diff" if ma.get(k) != mb.get(k) else ""}"><td>{e(k)}</td><td>{e(ma.get(k, "—"))}</td><td>{e(mb.get(k, "—"))}</td></tr>'
                    for k in list(ma) + [k for k in mb if k not in ma])
    la, lb = e(labels[0]), e(labels[1])
    header = (f'<header><h1>PtyChee comparison · {e(A["method"])} vs {e(B["method"])}</h1>'
              f'<div class="meta"><b>{la}</b>: {e(os.path.abspath(pa))} ({e(A["start"])}, {A["duration"]:.1f} s, {e(A["status"])})<br>'
              f'<b>{lb}</b>: {e(os.path.abspath(pb))} ({e(B["start"])}, {B["duration"]:.1f} s, {e(B["status"])})</div></header>'
              f'<nav id="toc"></nav>'
              + (f'<section class="card"><h2 id="sec-metrics">Key results</h2><table class="kv"><tr><th></th><th>{la}</th><th>{lb}</th></tr>{mrows}</table></section>' if mrows else '')
              + f'<section class="card"><h2 id="sec-params">Parameters</h2>'
              f'<label class="small"><input type="checkbox" id="diff-only" checked> show only parameters that differ (highlighted)</label>'
              f'<table class="kv params cmp"><tr><th></th><th>{la}</th><th>{lb}</th></tr>{rows}</table></section>'
              + (f'<section class="card"><h2>Only in {la}</h2><p>{e(", ".join(only_a))}</p></section>' if only_a else '')
              + (f'<section class="card"><h2>Only in {lb}</h2><p>{e(", ".join(only_b))}</p></section>' if only_b else ''))
    payload = {'kind': 'compare', 'labels': list(labels), 'items': items}
    with open(out, 'w', encoding='utf-8') as f:
        f.write(_page('PtyChee comparison', header, payload, ''))
    print_and_log(f'comparison: {os.path.abspath(out)}')
    return out
