"""
TFT Simulator GUI
PyQt6 + matplotlib — poly-Si TFT, 2-D FEM Scharfetter-Gummel
"""

import sys
import os
import threading
import queue
import traceback
import numpy as np

import json

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter,
    QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
    QLabel, QLineEdit, QDoubleSpinBox, QSpinBox, QCheckBox,
    QPushButton, QTabWidget, QGroupBox, QScrollArea,
    QTextEdit, QComboBox, QSizePolicy, QFrame,
    QFileDialog, QMessageBox, QRadioButton,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QColor, QPalette

import matplotlib
matplotlib.use("QtAgg")
matplotlib.rcParams.update({
    'figure.facecolor':  '#1E1E1E',
    'axes.facecolor':    '#141414',
    'axes.edgecolor':    '#444444',
    'axes.labelcolor':   '#C0C0C0',
    'axes.titlecolor':   '#D4D4D4',
    'text.color':        '#C0C0C0',
    'xtick.color':       '#888888',
    'ytick.color':       '#888888',
    'grid.color':        '#2A2A2A',
    'legend.facecolor':  '#252525',
    'legend.edgecolor':  '#444444',
    'legend.labelcolor': '#C0C0C0',
    'lines.color':       '#5599EE',
})
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavToolbar
from matplotlib.figure import Figure
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors


# ── Worker: runs simulation in background thread ──────────────────────────────

class SimWorker(QObject):
    log      = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)
    partial  = pyqtSignal(dict)   # emitted after each solved point

    def __init__(self, mode, params, phys, sweep, mesh_cfg):
        super().__init__()
        self.mode     = mode      # 'dc' | 'transient'
        self.params   = params    # dict of device params
        self.phys     = phys      # dict of physics toggles
        self.sweep    = sweep     # dict of sweep settings
        self.mesh_cfg = mesh_cfg  # dict {nx, ny}
        self._abort   = False

    def abort(self):
        self._abort = True

    def run(self):
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "tft", os.path.join(os.path.dirname(__file__), "tft_simulator_stable.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            # Build parameters
            p = mod.polysi_params()
            dp = self.params
            p.L       = dp['Lch']   * 1e-6
            p.W       = dp['W']     * 1e-6
            p.t_semi  = dp['tsemi'] * 1e-9
            p.t_ox    = dp['tox']   * 1e-9
            p.L_LDD   = dp['Lldd']  * 1e-6
            p.L_nplus = dp['Lnp']   * 1e-6
            p.mu_n      = dp['mun']              * 1e-4   # cm²/Vs → m²/Vs
            p.eps_ox_r   = dp.get('eps_ins', 3.9)          # insulator ε_r
            p.eps_semi_r = dp.get('eps_si',  11.9)        # semiconductor ε_r
            p.phi_m     = dp['phi_m']                     # eV
            p.Na      = dp['Na']    * 1e6         # cm⁻³ → m⁻³
            p.Nd_LDD  = dp['NdLDD'] * 1e6
            p.Nd_nplus = dp['Ndnp'] * 1e6
            p.NGA     = dp['NGA']   * 1e6          # cm⁻³ → m⁻³
            p.EGA     = dp['EGA']
            p.WGA     = dp['WGA']
            p.NGD     = dp['NGD']   * 1e6
            p.EGD     = dp['EGD']
            p.WGD     = dp['WGD']
            p.NTA     = dp['NTA']   * 1e6
            p.WTA     = dp['WTA']
            p.NTD     = dp['NTD']   * 1e6
            p.WTD     = dp['WTD']
            # Capture cross-sections (cm² → m²).  ATLAS Table 15-2 asymmetry:
            # the Coulombic (charged-trap) capture is 100× the Dirac (neutral)
            # capture.  σ_acc = electron capture of acceptors (Dirac side);
            # σ_don = hole capture of donors (Dirac side).
            sig_a     = dp['sigma_acc'] * 1e-4
            sig_d     = dp['sigma_don'] * 1e-4
            p.SIGTAE  = sig_a;        p.SIGGAE = sig_a         # acc. e⁻ (Dirac)
            p.SIGTAH  = sig_a * 100;  p.SIGGAH = sig_a * 100   # acc. h⁺ (Coulombic)
            p.SIGTDH  = sig_d;        p.SIGGDH = sig_d         # don. h⁺ (Dirac)
            p.SIGTDE  = sig_d * 100;  p.SIGGDE = sig_d * 100   # don. e⁻ (Coulombic)
            p.tau_n0  = dp['taun']
            p.tau_p0  = dp['taup']

            # Physics toggles  (match polysi_params() defaults)
            ph = self.phys
            p.floating_body      = ph['float_body']
            p.vs_enable          = ph['vel_sat']
            p.gb_srh_enable      = ph['srh']
            p.btbt_enable        = ph['btbt']
            p.tat_enable         = ph['tat']
            p.auger_enable       = ph['auger']
            p.pf_enable          = ph['pf']
            p.gb_barrier_enable  = ph['gb_barrier']

            # Mesh
            nx = self.mesh_cfg['nx']
            ny = self.mesh_cfg['ny']

            self.log.emit(f"[sim] Building mesh {nx}×{ny} …")

            # Monkey-patch mesh size into the FEM class before construction
            orig_nx = mod.TFTMesh2D.__init__.__defaults__  # noqa
            p._nx_override = nx
            p._ny_override = ny

            sim = mod.TFTSimulator(p)
            # Patch mesh node counts after build
            # (tft_simulator uses fixed nx via TFTMesh2D; we rebuild)
            fem = sim._fem

            results = {}

            if self.mode == 'dc':
                sw = self.sweep
                log_scale  = sw.get('log_scale', False)
                sweep_type = sw.get('sweep_type', 'vgs')
                curves     = []   # list of dicts {x, y, label}

                def _emit_partial(done_curves, cur_x, cur_y, cur_label, meta):
                    snap = done_curves + ([{
                        'x': np.array(cur_x), 'y': np.array(cur_y),
                        'label': cur_label + ' …'}]
                        if len(cur_y) > 0 else [])
                    self.partial.emit({**meta, 'curves': snap})

                snap_vgs = sw.get('snap_vgs')  # None = disabled
                snap_vds = sw.get('snap_vds')
                _dc_snap = None
                _dc_snap_dist = float('inf')

                if sweep_type == 'vgs':
                    Vgs_arr = np.arange(sw['vgs_from'],
                                        sw['vgs_to'] + sw['vgs_step']/2,
                                        sw['vgs_step'])
                    meta = {'type': 'dc', 'sweep_type': 'vgs', 'log': log_scale,
                            'xlabel': 'Vgs  [V]', 'ylabel': 'Id  [uA]',
                            'title': 'Id-Vgs'}
                    for Vds in sw['vds_list']:
                        if self._abort: break
                        self.log.emit(
                            f"[dc] Id-Vgs  Vds={Vds:.2g}V  ({len(Vgs_arr)} pts)")
                        Id_arr = []
                        lbl = f'Vds={Vds:.2g}V'
                        for Vg in Vgs_arr:
                            if self._abort: break
                            fem.solve(Vg, Vds)
                            Id = fem._last_Id * 1e6
                            Id_arr.append(Id)
                            self.log.emit(f"  Vgs={Vg:+.2f}V  Id={Id:.4f} uA")
                            _emit_partial(curves, Vgs_arr[:len(Id_arr)],
                                          Id_arr, lbl, meta)
                            # Capture snapshot at closest (snap_vgs, snap_vds)
                            if snap_vgs is not None:
                                _sv = snap_vds if snap_vds is not None else Vds
                                dist = abs(Vg - snap_vgs) + abs(Vds - _sv)
                                if dist < _dc_snap_dist:
                                    _dc_snap_dist = dist
                                    _dc_snap = sim.get_current_field_snapshot(Vg, Vds)
                        if Id_arr:
                            curves.append({'x': Vgs_arr[:len(Id_arr)],
                                           'y': np.array(Id_arr), 'label': lbl})
                    results = {**meta, 'curves': curves, 'field_snap': _dc_snap}

                else:  # vds
                    Vds_arr = np.arange(sw['vds_from'],
                                        sw['vds_to'] + sw['vds_step']/2,
                                        sw['vds_step'])
                    meta = {'type': 'dc', 'sweep_type': 'vds', 'log': False,
                            'xlabel': 'Vds  [V]', 'ylabel': 'Id  [uA]',
                            'title': 'Id-Vds'}
                    for Vgs in sw['vgs_list']:
                        if self._abort: break
                        self.log.emit(
                            f"[dc] Id-Vds  Vgs={Vgs:.2g}V  ({len(Vds_arr)} pts)")
                        Id_arr = []
                        lbl = f'Vgs={Vgs:.2g}V'
                        for Vd in Vds_arr:
                            if self._abort: break
                            fem.solve(Vgs, Vd)
                            Id = fem._last_Id * 1e6
                            Id_arr.append(Id)
                            self.log.emit(f"  Vds={Vd:+.2f}V  Id={Id:.4f} uA")
                            _emit_partial(curves, Vds_arr[:len(Id_arr)],
                                          Id_arr, lbl, meta)
                            if snap_vds is not None:
                                _sg = snap_vgs if snap_vgs is not None else Vgs
                                dist = abs(Vd - snap_vds) + abs(Vgs - _sg)
                                if dist < _dc_snap_dist:
                                    _dc_snap_dist = dist
                                    _dc_snap = sim.get_current_field_snapshot(Vgs, Vd)
                        if Id_arr:
                            curves.append({'x': Vds_arr[:len(Id_arr)],
                                           'y': np.array(Id_arr), 'label': lbl})
                    results = {**meta, 'curves': curves, 'field_snap': _dc_snap}

                if self._abort:
                    self.log.emit("[dc] Aborted.")
                else:
                    self.log.emit("[dc] Done.")

            else:  # transient
                sw = self.sweep
                self.log.emit(
                    f"[tr] ON/OFF transient  Vgs: {sw['vgs_off']:.1f}V → "
                    f"{sw['vgs_on']:.1f}V → {sw['vgs_read']:.1f}V  Vds={sw['vds']:.1f}V")
                self.log.emit(
                    f"[tr] t_ON={sw['ton']:.2e}s  t_OFF={sw['toff']:.2g}s  {sw['npts']} pts/phase")

                _Cox   = fem.Cox
                _tsemi = fem.p.t_semi
                _q     = 1.6e-19
                _partial_state = {'nT_eq_off': None}

                def _tr_progress(phase, i_out, t_arr, Id_arr, nT_hist):
                    if phase == 'init':
                        # nT_hist[0] carries nT_eq_off_mean from simulator
                        _partial_state['nT_eq_off'] = nT_hist[0]
                        return
                    nT_eq = _partial_state['nT_eq_off'] or 0.0
                    dVth  = _q * (np.array(nT_hist) - nT_eq) * _tsemi / _Cox
                    snap = {
                        'type':    'transient',
                        'partial': True,
                        'phase':   phase,
                        'Vgs_on':  sw['vgs_on'],
                        'Vgs_read':sw['vgs_read'],
                    }
                    if phase == 'on':
                        snap['t_on']    = np.array(t_arr)
                        snap['Id_on']   = np.array(Id_arr) * 1e6
                        snap['dVth_on'] = dVth * 1e3
                    else:
                        snap['t_off']  = np.array(t_arr)
                        snap['Id_off'] = np.array(Id_arr) * 1e6
                        snap['dVth']   = dVth * 1e3
                    self.partial.emit(snap)

                out = sim.solve_transient_onoff(
                    Vgs_off   = sw['vgs_off'],
                    Vgs_on    = sw['vgs_on'],
                    Vgs_read  = sw['vgs_read'],
                    Vds       = sw['vds'],
                    t_on_max  = sw['ton'],
                    t_off_max = sw['toff'],
                    n_pts     = sw['npts'],
                    verbose   = True,
                    progress_cb = _tr_progress,
                    snap_on_t  = sw.get('snap_on_t'),
                    snap_off_t = sw.get('snap_off_t'),
                )
                (t_on, Id_on, nT_on,
                 t_off, Id_off, nT_off, dVth_off,
                 Id_on_0, nT_on_mean, nT_eq_off,
                 snap_on, snap_off) = out

                _partial_state['nT_eq_off'] = nT_eq_off
                dVth_on = _q * (np.array(nT_on) - nT_eq_off) * _tsemi / _Cox

                results = {
                    'type':    'transient',
                    't_on':    np.array(t_on),
                    'Id_on':   np.array(Id_on) * 1e6,
                    'nT_on':   np.array(nT_on),
                    'dVth_on': dVth_on * 1e3,              # V → mV
                    't_off':   np.array(t_off),
                    'Id_off':  np.array(Id_off) * 1e6,
                    'dVth':    np.array(dVth_off) * 1e3,   # V → mV
                    'nT_off':  np.array(nT_off),
                    'Id_on_0': Id_on_0 * 1e6,
                    'nT_on_mean': nT_on_mean,
                    'nT_eq_off':  nT_eq_off,
                    'Vgs_on':  sw['vgs_on'],
                    'Vgs_read':sw['vgs_read'],
                    'field_snap': snap_on or snap_off,
                }
                self.log.emit("[tr] Done.")

            self.finished.emit(results)

        except Exception:
            self.error.emit(traceback.format_exc())


# ── 2D Device Structure Canvas ────────────────────────────────────────────────

class DeviceCanvas(FigureCanvas):
    """Matplotlib canvas showing the 2-D TFT cross-section."""

    COLORS = {
        'gate':    '#4A90D9',
        'sd':      '#7A7A7A',
        'oxide':   '#C8DFF5',
        'nplus':   '#C83030',
        'ldd':     '#C87820',
        'channel': '#3A9A3A',
    }

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 2.6), tight_layout=True)
        self.fig.patch.set_facecolor('#1E1E1E')
        super().__init__(self.fig)
        self.setStyleSheet('background-color:#1E1E1E;')
        self.ax = self.fig.add_subplot(111)
        self._show_mesh   = True
        self._show_labels = True
        self._show_dims   = False
        self.setMinimumHeight(180)
        self.draw_device()

    def set_options(self, mesh=None, labels=None, dims=None):
        if mesh   is not None: self._show_mesh   = mesh
        if labels is not None: self._show_labels = labels
        if dims   is not None: self._show_dims   = dims
        self.draw_device()

    def draw_device(self, Lch=10, tsemi=50, tox=65, Lldd=1.5, Lnp=2.0, Nx=81, Ny=10):
        self.ax.cla()
        ax = self.ax
        ax.set_facecolor('#141414')
        for sp in ax.spines.values():
            sp.set_edgecolor('#444444')
        C  = self.COLORS

        Ltot = Lnp*2 + Lldd*2 + Lch
        # Heights in nm for plotting
        TG   = 55   # gate metal visual height
        TSD  = TG * 0.85  # S/D contact height

        # y-axis: 0 = gate top, positive = deeper; flip for display
        # We plot with y increasing downward by using ax.invert_yaxis

        def rect(x, y, w, h, color, ec='#333', lw=0.6, ls='-', alpha=1.0):
            ax.add_patch(mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="square,pad=0",
                facecolor=color, edgecolor=ec, linewidth=lw,
                linestyle=ls, alpha=alpha))

        # Semiconductor regions
        yS = TG + tox
        for x, w, c in [
            (0,                       Lnp,  C['nplus']),
            (Lnp,                     Lldd, C['ldd']),
            (Lnp+Lldd,                Lch,  C['channel']),
            (Lnp+Lldd+Lch,           Lldd, C['ldd']),
            (Lnp+Lldd+Lch+Lldd,      Lnp,  C['nplus']),
        ]:
            rect(x, yS, w, tsemi, c)

        # Gate oxide (partial gate region only)
        xGS, xGE = Lnp, Lnp+Lldd+Lch+Lldd
        rect(xGS, TG, xGE-xGS, tox, C['oxide'], ec='#5A88BB')

        # Gate electrode (above oxide)
        rect(xGS, 0, xGE-xGS, TG, C['gate'], ec='#1A5A99')

        # S/D contacts flush with semiconductor top
        cY = TG + tox - TSD
        rect(0,                      cY, Lnp, TSD, C['sd'], ec='#444')
        rect(Lnp+Lldd+Lch+Lldd,     cY, Lnp, TSD, C['sd'], ec='#444')

        # Terminal lines upward
        gMid = xGS + (xGE-xGS)/2
        sMid = Lnp/2
        dMid = Lnp+Lldd+Lch+Lldd + Lnp/2
        for xm, col, lbl in [(gMid, C['gate'], 'G'),
                              (sMid, C['sd'],   'S'),
                              (dMid, C['sd'],   'D')]:
            ax.plot([xm, xm], [-TG*0.6, 0], color=col, lw=1.2)
            ax.plot([xm-Lnp*0.35, xm+Lnp*0.35], [-TG*0.6, -TG*0.6], color=col, lw=1.2)
            ax.text(xm, -TG*0.72, lbl, ha='center', va='top',
                    fontsize=8, color=col, fontweight='bold')

        # Mesh overlay
        if self._show_mesh:
            yTop, yBot = yS, yS + tsemi
            for i in range(Nx):
                xv = i * Ltot / (Nx - 1)
                ax.plot([xv, xv], [yTop, yBot], color='#444', lw=0.3, alpha=0.3)
            r, dy, yy = 1.35, tsemi*(1.35-1)/(1.35**(Ny-1)-1), 0
            for _ in range(Ny):
                ax.plot([0, Ltot], [yS+yy, yS+yy], color='#444', lw=0.3, alpha=0.3)
                yy += dy; dy *= r
            ax.plot([0, Ltot], [yBot, yBot], color='#444', lw=0.3, alpha=0.3)
            # Oxide mesh lines
            for yo in [TG, TG+tox]:
                ax.plot([xGS, xGE], [yo, yo], color='#6060A0', lw=0.3, alpha=0.25)

        # Labels
        if self._show_labels:
            for x, w, lbl in [
                (0,                     Lnp,  'n⁺'),
                (Lnp,                   Lldd, 'LDD'),
                (Lnp+Lldd,              Lch,  'channel'),
                (Lnp+Lldd+Lch,         Lldd, 'LDD'),
                (Lnp+Lldd+Lch+Lldd,    Lnp,  'n⁺'),
            ]:
                ax.text(x + w/2, yS + tsemi/2, lbl,
                        ha='center', va='center', fontsize=7,
                        color='white', fontweight='bold')
            ax.text(gMid, TG/2, 'Gate', ha='center', va='center',
                    fontsize=7, color='white', fontweight='bold')
            if tox > 8:
                ax.text(gMid, TG + tox/2, 'Insulator', ha='center', va='center',
                        fontsize=7, color='#2A5090')
            ax.text(Lnp/2,  cY + TSD/2, 'S', ha='center', va='center',
                    fontsize=7, color='white', fontweight='bold')
            ax.text(dMid,   cY + TSD/2, 'D', ha='center', va='center',
                    fontsize=7, color='white', fontweight='bold')

        # Dimensions
        if self._show_dims:
            yD = yS + tsemi + 10
            for x1, x2, lbl in [
                (0,                       Lnp,              f'n⁺ {Lnp}µm'),
                (Lnp,                     Lnp+Lldd,         f'LDD {Lldd}µm'),
                (Lnp+Lldd,               Lnp+Lldd+Lch,     f'L={Lch}µm'),
                (Lnp+Lldd+Lch,          xGE,               f'LDD {Lldd}µm'),
                (xGE,                    Ltot,              f'n⁺ {Lnp}µm'),
            ]:
                ax.annotate('', xy=(x2, yD), xytext=(x1, yD),
                            arrowprops=dict(arrowstyle='<->', color='#666', lw=0.7))
                ax.text((x1+x2)/2, yD+5, lbl, ha='center', va='bottom',
                        fontsize=6, color='#666')

        ax.set_xlim(-Ltot*0.02, Ltot*1.02)
        ax.set_ylim(yS + tsemi + (20 if self._show_dims else 5), -TG*0.85)
        ax.set_xlabel('x  (source -> drain)  [um]', fontsize=8)
        ax.set_ylabel('depth  (gate->body)  [nm]', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(
            f'Poly-Si TFT  L={Lch}um  t_semi={tsemi}nm  t_ox={tox}nm  '
            f'mesh {Nx}x{Ny}',
            fontsize=8, pad=4)
        self.draw()


# ── Results Canvas ────────────────────────────────────────────────────────────

class ResultsCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(5, 5), tight_layout=True)
        self.fig.patch.set_facecolor('#1E1E1E')
        super().__init__(self.fig)
        self.setStyleSheet('background-color:#1E1E1E;')
        self.setMinimumHeight(360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._last_dc        = None   # cache for log/lin toggle
        self._tr_partial_on  = None   # partial ON  transient data
        self._tr_partial_off = None   # partial OFF transient data
        self._tr_meta        = {}     # Vgs_on / Vgs_read for partial display
        ax = self.fig.add_subplot(111)
        ax.set_facecolor('#141414')
        ax.text(0.5, 0.5, 'Run a simulation to see results here.',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color='#666666')
        ax.set_axis_off()
        self.draw()

    # Color palette for multi-curve overlay
    _CURVE_COLORS = [
        '#5599EE', '#EE6655', '#55CC88', '#FFAA33',
        '#CC55EE', '#44CCDD', '#FF8888', '#AABB44',
    ]

    def plot_dc(self, res, log_override=None):
        """res: dict from SimWorker with 'curves', 'sweep_type', 'log', etc."""
        self._last_dc = res
        self.fig.clf()
        curves     = res['curves']
        log_scale  = log_override if log_override is not None else res.get('log', False)
        sweep_type = res.get('sweep_type', 'vgs')
        xlabel     = res.get('xlabel', 'V  [V]')
        ylabel     = res.get('ylabel', 'Id  [uA]')
        title      = res.get('title', 'DC sweep')

        if log_scale and sweep_type == 'vgs':
            # dual y-axis: log on left, linear on right
            ax1 = self.fig.add_subplot(111)
            _dark_ax(ax1)
            ax2 = ax1.twinx()
            _dark_ax(ax2)
            for i, cv in enumerate(curves):
                c = self._CURVE_COLORS[i % len(self._CURVE_COLORS)]
                y_pos = np.where(cv['y'] > 0, cv['y'], 1e-30)
                ax1.semilogy(cv['x'], y_pos * 1e-6, color=c,
                             marker='o', ms=2, lw=1.3, label=cv['label'])
                ax2.plot(cv['x'], cv['y'], color=c,
                         linestyle='--', ms=2, lw=0.9)
            ax1.set_xlabel(xlabel)
            ax1.set_ylabel('Id  [A]  (log)')
            ax2.set_ylabel('Id  [uA]  (lin)')
            ax1.set_title(title, fontsize=9)
            ax1.legend(fontsize=7)
            ax1.grid(True, which='both', ls=':', alpha=0.4)
            # Vth annotation for first curve only
            try:
                cv0 = curves[0]
                gm = np.gradient(cv0['y'], cv0['x'])
                i_max = int(np.argmax(gm))
                slope = gm[i_max]
                if slope > 0:
                    Vth = cv0['x'][i_max] - cv0['y'][i_max] / slope
                    ax1.axvline(Vth, color='#88CC88', ls='--', lw=0.9, alpha=0.8,
                                label=f'Vth~{Vth:.2f}V')
                    ax1.legend(fontsize=7)
            except Exception:
                pass
        else:
            ax = self.fig.add_subplot(111)
            _dark_ax(ax)
            for i, cv in enumerate(curves):
                c = self._CURVE_COLORS[i % len(self._CURVE_COLORS)]
                ax.plot(cv['x'], cv['y'], color=c,
                        marker='o', ms=2, lw=1.3, label=cv['label'])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(True, ls=':', alpha=0.4)

        self.draw()

    def plot_transient(self, res):
        # Accumulate partial data across calls so both phases are always visible
        if res.get('partial'):
            phase = res.get('phase', '')
            if phase == 'on':
                self._tr_partial_on  = res
            else:
                self._tr_partial_off = res
            # Merge: show whatever we have so far
            merged = {'type': 'transient', 'partial': True,
                      'Vgs_on':  res.get('Vgs_on',  self._tr_meta.get('Vgs_on',  0)),
                      'Vgs_read':res.get('Vgs_read', self._tr_meta.get('Vgs_read', 0))}
            merged.update({k: v for k, v in (self._tr_partial_on or {}).items()
                           if k not in ('type', 'partial', 'phase')})
            merged.update({k: v for k, v in (self._tr_partial_off or {}).items()
                           if k not in ('type', 'partial', 'phase')})
            res = merged
        else:
            # Final result: clear partial state
            self._tr_partial_on  = None
            self._tr_partial_off = None
            self._tr_meta = {'Vgs_on': res.get('Vgs_on'), 'Vgs_read': res.get('Vgs_read')}

        self.fig.clf()
        gs = self.fig.add_gridspec(2, 2, hspace=0.45, wspace=0.38,
                                   left=0.10, right=0.97, top=0.93, bottom=0.09)
        ax_on_id  = self.fig.add_subplot(gs[0, 0])
        ax_on_nt  = self.fig.add_subplot(gs[0, 1])
        ax_off_id = self.fig.add_subplot(gs[1, 0])
        ax_off_vt = self.fig.add_subplot(gs[1, 1])
        for ax in (ax_on_id, ax_on_nt, ax_off_id, ax_off_vt):
            _dark_ax(ax)

        has_on  = 't_on'  in res and len(res['t_on'])  > 0
        has_off = 't_off' in res and len(res['t_off']) > 0

        # ── (1) ON phase: Id(t) ────────────────────────────────
        if has_on:
            t_on  = res['t_on']
            Id_on = res['Id_on']
            Id_on_ss = res.get('Id_on_0', Id_on[-1])
            ax_on_id.semilogx(t_on, Id_on, color='#5599EE', lw=1.5)
            ax_on_id.axhline(Id_on_ss, color='#5599EE', lw=0.8, ls='--', alpha=0.55,
                             label=f'SS={Id_on_ss:.1f} µA')
            ax_on_id.legend(fontsize=7, framealpha=0.3)
        ax_on_id.set_xlabel('time  [s]')
        ax_on_id.set_ylabel('Id  [µA]')
        ax_on_id.set_title(f'Turn-ON  Vgs={res.get("Vgs_on", 0):.1f} V', fontsize=8)
        ax_on_id.grid(True, which='both', ls=':', alpha=0.35)

        # ── (2) ON phase: ΔVth(t) ──────────────────────────────
        if has_on and 'dVth_on' in res:
            dVth_on = res['dVth_on']
            ax_on_nt.semilogx(t_on, dVth_on, color='#AADDAA', lw=1.5)
            ax_on_nt.axhline(0, color='#888', lw=0.7, ls='--')
        ax_on_nt.set_xlabel('time  [s]')
        ax_on_nt.set_ylabel('ΔVth  [mV]')
        ax_on_nt.set_title('Threshold shift (ON phase)', fontsize=8)
        ax_on_nt.grid(True, which='both', ls=':', alpha=0.35)

        # ── (3) OFF phase: Id(t) ────────────────────────────────
        if has_off:
            t_off  = res['t_off']
            Id_off = res['Id_off']
            if np.max(np.abs(Id_off)) < 0.5:
                Id_off_plot = Id_off * 1e3
                id_unit = 'nA'
            else:
                Id_off_plot = Id_off
                id_unit = 'µA'
            ax_off_id.semilogx(t_off, Id_off_plot, color='#EE9966', lw=1.5)
        else:
            id_unit = 'µA'
        ax_off_id.set_xlabel('time  [s]')
        ax_off_id.set_ylabel(f'Id  [{id_unit}]')
        ax_off_id.set_title(
            f'OFF recovery  Vgs_read={res.get("Vgs_read", 0):.1f} V', fontsize=8)
        ax_off_id.grid(True, which='both', ls=':', alpha=0.35)

        # ── (4) OFF phase: ΔVth(t) ─────────────────────────────
        if has_off and 'dVth' in res:
            dVth = res['dVth']
            ax_off_vt.semilogx(t_off, dVth, color='#EE6655', lw=1.5)
            ax_off_vt.axhline(0, color='#888', lw=0.7, ls='--')
        ax_off_vt.set_xlabel('time  [s]')
        ax_off_vt.set_ylabel('ΔVth  [mV]')
        ax_off_vt.set_title('Threshold shift (OFF phase)', fontsize=8)
        ax_off_vt.grid(True, which='both', ls=':', alpha=0.35)

        # ── summary annotation ─────────────────────────────────
        parts = []
        if has_on and 'dVth_on' in res:
            parts.append(f'ΔVth(ON-SS)={float(res["dVth_on"][-1]):.1f} mV')
        if has_off and 'dVth' in res:
            parts.append(f'ΔVth(OFF-end)={float(res["dVth"][-1]):.1f} mV')
        if parts:
            self.fig.text(0.5, 0.975, '   '.join(parts),
                          ha='center', va='top', fontsize=8, color='#AAAAAA')

        self.draw()


# ── DOS Canvas ────────────────────────────────────────────────────────────────

class DOSCanvas(FigureCanvas):
    """Plot the 4-band trap DOS (g_TA, g_GA, g_TD, g_GD) vs energy."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(5, 5), tight_layout=True)
        self.fig.patch.set_facecolor('#1E1E1E')
        super().__init__(self.fig)
        self.setStyleSheet('background-color:#1E1E1E;')
        self.setMinimumHeight(360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._draw_placeholder()

    def _draw_placeholder(self):
        ax = self.fig.add_subplot(111)
        ax.set_facecolor('#141414')
        ax.text(0.5, 0.5, 'Press "Update DOS" to plot trap density of states.',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color='#666666')
        ax.set_axis_off()
        self.draw()

    def plot(self, dp):
        """
        dp: dict with keys NTA, WTA, NTD, WTD, NGA, EGA, WGA, NGD, EGD, WGD
            All densities in cm⁻³, energies in eV.
        """
        Eg   = 1.12
        Ec   =  Eg / 2.0
        Ev   = -Eg / 2.0
        E    = np.linspace(Ev - 0.05, Ec + 0.05, 800)  # eV relative to Ei

        # Convert cm⁻³ to m⁻³ for DOS formula then back to cm⁻³ eV⁻¹ for display
        fac = 1e-6  # m⁻³ eV⁻¹ → cm⁻³ eV⁻¹

        NTA = dp['NTA'] * 1e6;  WTA = dp['WTA']
        NTD = dp['NTD'] * 1e6;  WTD = dp['WTD']
        NGA = dp['NGA'] * 1e6;  EGA = dp['EGA'];  WGA = dp['WGA']
        NGD = dp['NGD'] * 1e6;  EGD = dp['EGD'];  WGD = dp['WGD']

        g_ta = NTA * np.exp(np.clip((E - Ec) / WTA, -500, 0)) * fac
        g_td = NTD * np.exp(np.clip((Ev - E) / WTD, -500, 0)) * fac
        g_ga = NGA * np.exp(-((E - (Ec - EGA)) / WGA) ** 2) * fac
        g_gd = NGD * np.exp(-((E - (Ev + EGD)) / WGD) ** 2) * fac
        g_tot = g_ta + g_td + g_ga + g_gd

        self.fig.clf()
        ax = self.fig.add_subplot(111)
        _dark_ax(ax)

        # Horizontal axis: E − Ei [eV],  vertical axis: g(E) [cm⁻³ eV⁻¹] (log)
        ax.semilogy(E, g_ta,  color='#5599EE', lw=1.4, label='Tail acc. (g_TA)')
        ax.semilogy(E, g_td,  color='#EE6655', lw=1.4, label='Tail don. (g_TD)')
        ax.semilogy(E, g_ga,  color='#55CC88', lw=1.4, label='Gauss acc. (g_GA)')
        ax.semilogy(E, g_gd,  color='#FFAA33', lw=1.4, label='Gauss don. (g_GD)')
        ax.semilogy(E, g_tot, color='#CCCCCC', lw=1.0, ls='--', label='Total')

        ax.axvline(Ec, color='#888888', ls=':', lw=0.9)
        ax.axvline(Ev, color='#888888', ls=':', lw=0.9)
        ax.axvline(0,  color='#555555', ls=':', lw=0.7)

        ax.set_ylabel('g(E)  [cm⁻³ eV⁻¹]')
        ax.set_title('Trap Density of States', fontsize=9)
        ax.legend(fontsize=8, loc='upper center')
        ax.grid(True, which='both', ls=':', alpha=0.3)
        ax.set_xlim(Ev - 0.08, Ec + 0.08)

        # X-axis: mixed numeric + named ticks for Ev / Ei / Ec
        mid_ticks  = [v for v in np.arange(-0.4, 0.5, 0.2)
                      if abs(v) > 0.05 and abs(v - Ec) > 0.05 and abs(v - Ev) > 0.05]
        named_pos  = [Ev,   0.0,  Ec]
        named_lbl  = ['Ev', 'Ei', 'Ec']
        all_pos    = sorted(mid_ticks + named_pos)
        all_lbl    = []
        for p in all_pos:
            if abs(p - Ev) < 1e-6:
                all_lbl.append(f'Ev\n({Ev:.2f})')
            elif abs(p) < 1e-6:
                all_lbl.append('Ei\n(0)')
            elif abs(p - Ec) < 1e-6:
                all_lbl.append(f'Ec\n({Ec:.2f})')
            else:
                all_lbl.append(f'{p:.1f}')
        ax.set_xticks(all_pos)
        ax.set_xticklabels(all_lbl, fontsize=7)

        # Colour the Ev/Ei/Ec tick labels distinctly
        for tick, lbl in zip(ax.get_xticklabels(), all_lbl):
            if lbl.startswith('Ev'):
                tick.set_color('#EE6655')
            elif lbl.startswith('Ei'):
                tick.set_color('#888888')
            elif lbl.startswith('Ec'):
                tick.set_color('#5599EE')

        self.draw()


# ── Field Map Canvas ─────────────────────────────────────────────────────────

# Quantity catalogue: (label, dict-key, log-scale, unit, colormap)
_FIELD_QUANTITIES = [
    ('ψ  (Electrostatic potential)',  'psi',      False, 'V',      'RdBu_r'),
    ('n  (Electron density)',         'n',         True,  'm⁻³',   'inferno'),
    ('p  (Hole density)',             'p',         True,  'm⁻³',   'inferno'),
    ('|E|  (Electric field)',         'E_field',   True,  'V/m',   'hot'),
    ('φ_n  (e⁻ quasi-Fermi level)',   'phi_n',     False, 'V',      'plasma'),
    ('φ_p  (h⁺ quasi-Fermi level)',   'phi_p',     False, 'V',      'plasma'),
    ('nT  (Trapped electrons)',       'nT',        False, 'm⁻³',   'YlOrRd'),
    ('pT  (Trapped holes)',           'pT',        False, 'm⁻³',   'YlOrRd'),
    ('nT−pT  (Net trap charge)',      'net_trap',  False, 'm⁻³',   'RdBu_r'),
    ('N_D−N_A  (Net doping)',         'net_dop',   False, 'm⁻³',   'PiYG'),
]

class FieldMapCanvas(FigureCanvas):
    """2-D field visualisation: colormap or contour, colour or monochrome."""

    # Plot style modes
    STYLE_COLORMAP = 'colormap'
    STYLE_CONTOUR  = 'contour'
    COLOR_COLOR    = 'color'
    COLOR_MONO     = 'mono'

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(6, 3.2), tight_layout=True)
        self.fig.patch.set_facecolor('#1E1E1E')
        super().__init__(self.fig)
        self.setStyleSheet('background-color:#1E1E1E;')
        self.setMinimumHeight(260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._snap      = None
        self._qty_idx   = 0
        self._plot_style = self.STYLE_COLORMAP
        self._color_mode = self.COLOR_COLOR
        self._draw_placeholder()

    def _draw_placeholder(self):
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        ax.set_facecolor('#141414')
        ax.text(0.5, 0.5,
                'Set Vgs / Vds and press "Compute" to visualise internal fields.',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=10, color='#666666')
        ax.set_axis_off()
        self.draw()

    # ── external setters called by GUI controls ───────────────────────────
    def update_quantity(self, qty_idx: int):
        self._qty_idx = qty_idx
        if self._snap is not None:
            self._plot(self._snap, qty_idx)

    def set_snapshot(self, snap: dict, qty_idx: int):
        self._snap    = snap
        self._qty_idx = qty_idx
        self._plot(snap, qty_idx)

    def set_plot_style(self, style: str):
        self._plot_style = style
        if self._snap is not None:
            self._plot(self._snap, self._qty_idx)

    def set_color_mode(self, mode: str):
        self._color_mode = mode
        if self._snap is not None:
            self._plot(self._snap, self._qty_idx)

    # ── internal helpers ──────────────────────────────────────────────────
    def _is_mono(self):
        return self._color_mode == self.COLOR_MONO

    def _ax_style(self, ax):
        """Apply dark or white background depending on colour mode."""
        if self._is_mono():
            self.fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            for sp in ax.spines.values():
                sp.set_edgecolor('black')
            ax.tick_params(colors='black', labelsize=8)
            ax.xaxis.label.set_color('black')
            ax.yaxis.label.set_color('black')
            ax.title.set_color('black')
        else:
            self.fig.patch.set_facecolor('#1E1E1E')
            _dark_ax(ax)

    def _build_norm(self, Z, key, use_log):
        import matplotlib.colors as mcolors
        if use_log:
            vmin = max(float(np.nanmax(Z)) * 1e-6, 1.0)
            return mcolors.LogNorm(vmin=vmin, vmax=max(float(np.nanmax(Z)), vmin * 10))
        if key in ('net_trap', 'net_dop', 'psi', 'phi_n', 'phi_p'):
            zlo, zhi = float(np.nanmin(Z)), float(np.nanmax(Z))
            if zlo < 0 < zhi:
                return mcolors.TwoSlopeNorm(vmin=zlo, vcenter=0.0, vmax=zhi)
        return mcolors.Normalize(vmin=float(np.nanmin(Z)), vmax=float(np.nanmax(Z)))

    def _draw_structure(self, ax, snap, Y):
        """Draw electrode / LDD region overlays and gate interface line."""
        reg   = snap.get('device_regions', {})
        t_nm  = reg.get('t_semi_nm', float(np.nanmax(Y)))
        mono  = self._is_mono()

        _region_style = {
            'src_contact': ('#4488FF', '#AAAAAA', 0.20, 0.10, 'S'),
            'drn_contact': ('#FF8844', '#888888', 0.20, 0.10, 'D'),
            'src_ldd':     ('#88CCFF', '#CCCCCC', 0.12, 0.05, 'LDD'),
            'drn_ldd':     ('#FFCC88', '#DDDDDD', 0.12, 0.05, 'LDD'),
        }
        for rkey, (col_c, col_m, alpha_c, alpha_m, lbl) in _region_style.items():
            if rkey not in reg:
                continue
            x0, x1 = reg[rkey]
            clr   = col_m if mono else col_c
            alp   = alpha_m if mono else alpha_c
            hatch = '///' if (mono and rkey.endswith('_contact')) else None
            ax.axvspan(x0, x1, color=clr, alpha=alp, hatch=hatch, zorder=1,
                       edgecolor='black' if hatch else clr)
            tc = 'black' if mono else clr
            ax.text((x0 + x1) / 2, t_nm * 0.08, lbl,
                    ha='center', va='top', fontsize=6,
                    color=tc, fontweight='bold', zorder=3)

        if 'channel' in reg:
            lc = '#333333' if mono else '#AAFFAA'
            for xb in reg['channel']:
                ax.axvline(xb, color=lc, lw=0.8, ls=':', alpha=0.8, zorder=2)

        gate_lc = '#333333' if mono else '#88BBFF'
        ax.axhline(0, color=gate_lc, lw=0.8, ls='--', alpha=0.8, zorder=2)

    # ── main drawing entry point ──────────────────────────────────────────
    def _plot(self, snap: dict, qty_idx: int):
        label, key, use_log, unit, cmap_name = _FIELD_QUANTITIES[qty_idx]
        X = snap['x_um']
        Y = snap['y_nm']
        Z = snap[key]

        self.fig.clf()
        ax = self.fig.add_subplot(111)
        self._ax_style(ax)

        norm = self._build_norm(Z, key, use_log)
        mono = self._is_mono()

        t_str = f'  t={snap["t_snap"]:.2e}s' if 't_snap' in snap else ''
        title = (f'{label.split("(")[0].strip()}  '
                 f'(Vgs={snap["Vgs"]:.2f}V, Vds={snap["Vds"]:.2f}V{t_str})')
        txt_c = 'black' if mono else '#CCCCCC'

        x1d = X[:, 0]   # (n_x,) — channel axis
        y1d = Y[0, :]   # (n_y,) — depth axis

        if self._plot_style == self.STYLE_CONTOUR:
            # ── Contour plot ──────────────────────────────────────────────
            n_levels = 15
            if mono:
                cf = ax.contourf(x1d, y1d, Z.T, levels=n_levels,
                                 cmap='gray_r', norm=norm)
                cs = ax.contour(x1d, y1d, Z.T, levels=n_levels,
                                colors='black', linewidths=0.5, norm=norm)
                ax.clabel(cs, inline=True, fontsize=6, fmt='%.2g', colors='black')
            else:
                cf = ax.contourf(x1d, y1d, Z.T, levels=n_levels,
                                 cmap=cmap_name, norm=norm)
                cs = ax.contour(x1d, y1d, Z.T, levels=n_levels,
                                colors='black', linewidths=0.4, alpha=0.6, norm=norm)
                ax.clabel(cs, inline=True, fontsize=6, fmt='%.2g', colors='white')
            cb = self.fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)

        else:
            # ── Colormap (pcolormesh) ─────────────────────────────────────
            actual_cmap = 'gray_r' if mono else cmap_name
            pcm = ax.pcolormesh(x1d, y1d, Z.T, cmap=actual_cmap, norm=norm,
                                shading='auto', rasterized=True)
            cb = self.fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)

        cb.set_label(unit, fontsize=8, color=txt_c)
        cb.ax.yaxis.set_tick_params(color=txt_c, labelcolor=txt_c)

        self._draw_structure(ax, snap, Y)

        ax.set_xlabel('x  [µm]', fontsize=8, color=txt_c)
        ax.set_ylabel('y  [nm]', fontsize=8, color=txt_c)
        ax.set_title(title, fontsize=9, color=txt_c)
        ax.invert_yaxis()

        self.draw()


# ── Param group helpers ───────────────────────────────────────────────────────

def make_spin(val, lo, hi, step=1.0, decimals=0, suffix=''):
    if decimals == 0:
        w = QSpinBox()
        w.setRange(int(lo), int(hi))
        w.setValue(int(val))
    else:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setValue(val)
        w.setSingleStep(step)
        w.setDecimals(decimals)
    _ = suffix
    w.setMaximumWidth(120)
    return w

def hline():
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet('color: #333;')
    return f

def _dark_ax(ax):
    ax.set_facecolor('#141414')
    for sp in ax.spines.values():
        sp.set_edgecolor('#444444')


# ── Main Window ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('TFT Simulator  —  poly-Si 2-D FEM')
        self.resize(1280, 820)
        self._worker   = None
        self._thread   = None
        self._results  = {}
        # Graveyard: keeps Python refs to aborting threads/workers so the OS
        # thread is never alive when the Python wrapper is GC-collected.
        # Entries are (QThread, SimWorker) tuples; removed when thread.finished fires.
        self._graveyard: list = []
        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # Left panel (device params)
        left = QWidget()
        left.setMaximumWidth(280)
        left.setMinimumWidth(230)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(4, 4, 4, 4)
        iv.setSpacing(6)
        self._build_device_params(iv)
        self._build_mesh_params(iv)
        iv.addStretch()
        scroll.setWidget(inner)
        lv.addWidget(scroll)

        # Save / Load buttons below the scroll area
        sl_row = QHBoxLayout()
        btn_save = QPushButton('Save params')
        btn_load = QPushButton('Load params')
        for b in [btn_save, btn_load]:
            b.setFixedHeight(26)
            sl_row.addWidget(b)
        lv.addLayout(sl_row)
        btn_save.clicked.connect(self._save_params)
        btn_load.clicked.connect(self._load_params)

        splitter.addWidget(left)

        # Right panel
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(6)
        self._build_right(rv)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 3)

    def _build_device_params(self, parent):
        grp = QGroupBox('Device structure')
        grp.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        fm = QFormLayout(grp)
        fm.setSpacing(4)
        fm.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.p_Lch   = make_spin(10,   1,   200,  1,    0, 'µm')   # L = 10 µm
        self.p_W     = make_spin(100,  1,   1000, 10,   0, 'µm')   # W = 100 µm
        self.p_tsemi = make_spin(50,   10,  500,  5,    0, 'nm')   # t_semi = 50 nm
        self.p_tox   = make_spin(65,   5,   500,  5,    0, 'nm')   # t_ox = 65 nm SiO2
        self.p_Lldd  = make_spin(1.5,  0,   20,   0.5,  1, 'µm')   # L_LDD = 1.5 µm
        self.p_Lnp   = make_spin(2.0,  0.5, 20,   0.5,  1, 'µm')   # L_n+ = 2.0 µm

        for lbl, w in [
            ('L_ch (µm)', self.p_Lch), ('W (µm)', self.p_W),
            ('t_semi (nm)', self.p_tsemi), ('t_ox (nm)', self.p_tox),
            ('L_LDD (µm)', self.p_Lldd), ('L_n+ (µm)', self.p_Lnp),
        ]:
            fm.addRow(lbl, w)

        fm.addRow(hline())

        grp2 = QGroupBox('Material')
        grp2.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        fm2 = QFormLayout(grp2)
        fm2.setSpacing(4)
        fm2.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.p_mun      = make_spin(200,   1,    2000, 10,   0)
        self.p_eps_ins  = make_spin(3.9,   1.0,  30.0, 0.1,  1)   # Insulator ε_r
        self.p_eps_si   = make_spin(11.7,  1.0,  30.0, 0.1,  1)   # Si/poly-Si ε_r
        self.p_eps_ins.setToolTip(
            'Insulator relative permittivity\n'
            '  SiO₂:   3.9  (default)\n'
            '  SiNx:   7.5\n'
            '  Al₂O₃: 9.0\n'
            '  HfO₂:  25.0')
        self.p_eps_si.setToolTip(
            'Semiconductor relative permittivity\n'
            '  poly-Si / a-Si: 11.7  (default)\n'
            '  IGZO:            10.0\n'
            '  a-IGZO:          10.0')
        # Gate work function: Al = 4.28 eV (default)
        self.p_phi_m = make_spin(4.28, 3.0, 6.0, 0.01, 2)
        self.p_phi_m.setToolTip(
            'Gate electrode work function [eV]\n'
            '  Al:        4.28 eV  (default)\n'
            '  n+ poly:   4.05 eV\n'
            '  p+ poly:   5.17 eV\n'
            '  Mo:        4.60 eV\n'
            '  ITO:       4.70 eV')
        # Use QLineEdit for scientific notation doping values
        self.p_Na    = QLineEdit('1e16')
        self.p_NdLDD = QLineEdit('2e17')
        self.p_Ndnp  = QLineEdit('2e19')
        for w in [self.p_Na, self.p_NdLDD, self.p_Ndnp]:
            w.setMaximumWidth(120)

        for lbl, w in [
            ('µn (cm²/Vs)', self.p_mun),
            ('ε_r Insulator', self.p_eps_ins),
            ('ε_r Si', self.p_eps_si),
            ('phi_m gate (eV)', self.p_phi_m),
            ('Na ch (cm⁻³)', self.p_Na),
            ('Nd LDD (cm⁻³)', self.p_NdLDD),
            ('Nd n+ (cm⁻³)', self.p_Ndnp),
        ]:
            fm2.addRow(lbl, w)

        grp3 = QGroupBox('Trap states')
        grp3.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        fm3 = QFormLayout(grp3)
        fm3.setSpacing(4)
        fm3.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        # Gaussian acceptor traps (GB)
        self.p_NGA   = QLineEdit('2e16')       # 2e22 m⁻³ = 2e16 cm⁻³  (ELA)
        self.p_EGA   = make_spin(0.49, 0.1, 1.0, 0.01, 2)   # Ec-0.49 eV
        self.p_WGA   = make_spin(0.15, 0.01, 0.5, 0.01, 2)  # σ=0.15 eV
        # Gaussian donor traps (GB)
        self.p_NGD   = QLineEdit('1e16')       # 1e22 m⁻³ = 1e16 cm⁻³
        self.p_EGD   = make_spin(0.44, 0.1, 1.0, 0.01, 2)   # Ev+0.44 eV
        self.p_WGD   = make_spin(0.15, 0.01, 0.5, 0.01, 2)
        # Exponential tail states
        self.p_NTA   = QLineEdit('5e14')       # 5e20 m⁻³ = 5e14 cm⁻³  (ELA)
        self.p_WTA   = make_spin(0.030, 0.005, 0.2, 0.005, 3)
        self.p_NTD   = QLineEdit('2e14')       # 2e20 m⁻³ = 2e14 cm⁻³
        self.p_WTD   = make_spin(0.045, 0.005, 0.2, 0.005, 3)
        # Capture cross-sections (ATLAS Table 15-2 asymmetric model):
        # σ_acc = Dirac-side σ of acceptor traps (electron capture)
        # σ_don = Dirac-side σ of donor traps (hole capture)
        # Coulombic side is 100× internally (ATLAS default ratio).
        self.p_sigma_acc = QLineEdit('1e-16')  # SIGTAE/SIGGAE [cm²]
        self.p_sigma_don = QLineEdit('1e-16')  # SIGTDH/SIGGDH [cm²]
        # SRH lifetimes
        self.p_taun  = QLineEdit('1e-9')       # tau_n0 = 1 ns (GB-limited)
        self.p_taup  = QLineEdit('1e-9')       # tau_p0 = 1 ns

        for w in [self.p_NGA, self.p_NGD, self.p_NTA, self.p_NTD,
                  self.p_sigma_acc, self.p_sigma_don, self.p_taun, self.p_taup]:
            w.setMaximumWidth(120)

        for lbl, w in [
            ('NGA (cm⁻³)', self.p_NGA),
            ('EGA (Ec−, eV)', self.p_EGA),
            ('WGA (eV)', self.p_WGA),
            ('NGD (cm⁻³)', self.p_NGD),
            ('EGD (Ev+, eV)', self.p_EGD),
            ('WGD (eV)', self.p_WGD),
            ('NTA (cm⁻³/eV)', self.p_NTA),
            ('WTA (eV)', self.p_WTA),
            ('NTD (cm⁻³/eV)', self.p_NTD),
            ('WTD (eV)', self.p_WTD),
            ('σ_acc (cm²)', self.p_sigma_acc),
            ('σ_don (cm²)', self.p_sigma_don),
            ('tau_n0 (s)', self.p_taun),
            ('tau_p0 (s)', self.p_taup),
        ]:
            fm3.addRow(lbl, w)

        parent.addWidget(grp)
        parent.addWidget(grp2)
        parent.addWidget(grp3)

        # Physical models
        self._build_physics(parent)

    def _build_physics(self, parent):
        grp = QGroupBox('Physical models')
        grp.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        vb = QVBoxLayout(grp)
        vb.setSpacing(3)

        self.phys_checks = {}
        models = [
            # (key, label, default_ON, user_editable)
            # defaults match polysi_params() exactly
            ('drift_diff',  'Drift-diffusion (2-D FEM)',   True,  False),  # always on
            ('float_body',  'Float body (kink effect)',    True,  True),   # floating_body=True
            ('vel_sat',     'Field-dep. mobility (v_sat)', True,  True),   # vs_enable=True
            ('srh',         'SRH recombination (GB)',      True,  True),   # gb_srh_enable=True
            ('btbt',        'Band-to-band tunneling',      True,  True),   # btbt_enable=True
            ('tat',         'Trap-assisted tunneling',     True,  True),   # tat_enable=True
            ('auger',       'Auger recombination',         True,  True),   # auger_enable=True
            ('pf',          'Poole-Frenkel emission',      True,  True),   # pf_enable=True
            ('gb_barrier',  'GB potential barrier (Seto)', True,  True),   # gb_barrier_enable=True
            ('gb_traps',    'Gaussian GB traps (DOS)',     True,  False),  # always on (Poisson)
            ('tail_states', 'Tail states (Urbach)',        True,  False),  # always on
            ('trap_tr',     'Trap transient (BE)',         True,  False),  # always on
            ('gummel_wu',   'Gummel warm-up (5 steps)',   True,  False),  # always on
            ('picard',      'Picard corrector',            True,  False),  # always on
        ]
        for key, lbl, default, editable in models:
            cb = QCheckBox(lbl)
            cb.setChecked(default)
            cb.setEnabled(editable)
            cb.setStyleSheet('font-size: 11px;')
            vb.addWidget(cb)
            self.phys_checks[key] = cb

        parent.addWidget(grp)

    def _build_mesh_params(self, parent):
        grp = QGroupBox('Mesh')
        grp.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        fm = QFormLayout(grp)
        fm.setSpacing(4)
        fm.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.p_nx     = make_spin(81,  10, 200, 1, 0)
        self.p_ny     = make_spin(10,  4,  30,  1, 0)
        self.p_dymin  = make_spin(5,   1,  50,  1, 0, 'nm')

        self.cb_grading = QComboBox()
        self.cb_grading.addItems(['geometric', 'uniform'])
        self.cb_grading.setMaximumWidth(120)

        for lbl, w in [
            ('Nodes x', self.p_nx), ('Nodes y', self.p_ny),
            ('Δy_min (nm)', self.p_dymin), ('Grading', self.cb_grading),
        ]:
            fm.addRow(lbl, w)

        parent.addWidget(grp)

    def _build_right(self, parent):
        # 2D device view
        dev_grp = QGroupBox('2D device structure')
        dev_grp.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        dv = QVBoxLayout(dev_grp)
        dv.setSpacing(4)

        # Toolbar for device view
        dtb = QHBoxLayout()
        self.cb_mesh2d   = QCheckBox('Mesh')
        self.cb_labels2d = QCheckBox('Labels')
        self.cb_dims2d   = QCheckBox('Dimensions')
        self.cb_mesh2d.setChecked(True)
        self.cb_labels2d.setChecked(True)
        btn_update = QPushButton('Update')
        btn_update.setFixedWidth(70)
        for w in [self.cb_mesh2d, self.cb_labels2d, self.cb_dims2d, btn_update]:
            dtb.addWidget(w)
        dtb.addStretch()
        dv.addLayout(dtb)

        self.dev_canvas = DeviceCanvas()
        dv.addWidget(self.dev_canvas)
        parent.addWidget(dev_grp)

        btn_update.clicked.connect(self._update_device_view)
        self.cb_mesh2d.stateChanged.connect(self._update_device_view)
        self.cb_labels2d.stateChanged.connect(self._update_device_view)
        self.cb_dims2d.stateChanged.connect(self._update_device_view)

        # Simulation panels
        sim_tabs = QTabWidget()
        sim_tabs.setTabPosition(QTabWidget.TabPosition.North)
        parent.addWidget(sim_tabs)
        self.sim_tabs = sim_tabs  # store for programmatic tab switching

        # DC tab
        dc_w = QWidget()
        dc_h = QHBoxLayout(dc_w)
        dc_h.setContentsMargins(8, 8, 8, 8)
        self._build_dc_panel(dc_h)
        sim_tabs.addTab(dc_w, 'DC characteristics')

        # Transient tab
        tr_w = QWidget()
        tr_h = QHBoxLayout(tr_w)
        tr_h.setContentsMargins(8, 8, 8, 8)
        self._build_tr_panel(tr_h)
        sim_tabs.addTab(tr_w, 'Transient (ON/OFF)')

        # Trap DOS tab
        dos_w = QWidget()
        dos_v = QVBoxLayout(dos_w)
        dos_v.setContentsMargins(8, 8, 8, 8)
        dos_btn_row = QHBoxLayout()
        btn_dos = QPushButton('Update DOS')
        btn_dos.setFixedWidth(110)
        dos_btn_row.addWidget(btn_dos)
        dos_btn_row.addStretch()
        dos_v.addLayout(dos_btn_row)
        self.dos_canvas = DOSCanvas()
        dos_v.addWidget(self.dos_canvas)
        sim_tabs.addTab(dos_w, 'Trap DOS')

        # Field Map tab
        fm_w = QWidget()
        fm_v = QVBoxLayout(fm_w)
        fm_v.setContentsMargins(8, 8, 8, 8)
        fm_v.setSpacing(6)
        self._build_field_map_panel(fm_v)
        sim_tabs.addTab(fm_w, 'Field Map')
        btn_dos.clicked.connect(self._update_dos)

        # Results
        res_grp = QGroupBox('Results')
        res_grp.setStyleSheet('QGroupBox { font-weight: bold; font-size: 11px; }')
        rv = QVBoxLayout(res_grp)
        rv.setSpacing(4)

        res_nav_row = QHBoxLayout()
        self.res_canvas  = ResultsCanvas()
        self.res_toolbar = NavToolbar(self.res_canvas, self)
        res_nav_row.addWidget(self.res_toolbar)
        res_nav_row.addStretch()
        self.res_log_cb = QCheckBox('Log Y')
        self.res_log_cb.setChecked(True)
        self.res_log_cb.setToolTip('Toggle log/linear scale on Y-axis (DC only)')
        self.res_log_cb.stateChanged.connect(self._on_log_scale_toggle)
        res_nav_row.addWidget(self.res_log_cb)
        rv.addLayout(res_nav_row)
        rv.addWidget(self.res_canvas)

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMaximumHeight(100)
        self.log_edit.setFont(QFont('Courier New', 10))
        self.log_edit.setStyleSheet(
            'background:#0D0D0D; color:#A8C8A0; border: 1px solid #2A2A2A; border-radius:4px;')
        rv.addWidget(self.log_edit)

        parent.addWidget(res_grp)

    def _build_dc_panel(self, parent):
        _btn_style = (
            'QPushButton { background: #1A3A6A; color: #7AB8FF; border: 1px solid #2A5090;'
            'border-radius: 6px; padding: 6px; font-weight: bold; }'
            'QPushButton:hover { background: #1E4A88; }'
            'QPushButton:disabled { color: #444; border-color: #333; background: #222; }')

        vb = QVBoxLayout()

        # --- sweep type ---
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel('Sweep type:'))
        self.dc_type = QComboBox()
        self.dc_type.addItems(['Id–Vgs', 'Id–Vds'])
        type_row.addWidget(self.dc_type)
        type_row.addStretch()
        vb.addLayout(type_row)
        vb.addWidget(hline())

        # --- Id–Vgs group ---
        self._dc_vgs_grp = QGroupBox('Id–Vgs sweep')
        fm1 = QFormLayout(); fm1.setSpacing(4)
        fm1.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.dc_vgs_from = make_spin(-5,  -20, 20, 0.5, 1, 'V')
        self.dc_vgs_to   = make_spin( 6,  -20, 20, 0.5, 1, 'V')
        self.dc_vgs_step = make_spin(0.5,  0.05, 5, 0.05, 2, 'V')
        self.dc_vds_list = QLineEdit('6')
        self.dc_vds_list.setPlaceholderText('e.g.  1, 3, 6')
        self.dc_vds_list.setMaximumWidth(160)
        fm1.addRow('Vgs from (V)', self.dc_vgs_from)
        fm1.addRow('Vgs to (V)',   self.dc_vgs_to)
        fm1.addRow('Vgs step (V)', self.dc_vgs_step)
        fm1.addRow('Vds list [V]', self.dc_vds_list)
        self._dc_vgs_grp.setLayout(fm1)
        vb.addWidget(self._dc_vgs_grp)

        # --- Id–Vds group ---
        self._dc_vds_grp = QGroupBox('Id–Vds sweep')
        fm2 = QFormLayout(); fm2.setSpacing(4)
        fm2.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.dc_vds_from = make_spin(0,   -20, 20, 0.5, 1, 'V')
        self.dc_vds_to   = make_spin(6,   -20, 20, 0.5, 1, 'V')
        self.dc_vds_step = make_spin(0.5,  0.05, 5, 0.05, 2, 'V')
        self.dc_vgs_list = QLineEdit('2, 4, 6')
        self.dc_vgs_list.setPlaceholderText('e.g.  2, 4, 6')
        self.dc_vgs_list.setMaximumWidth(160)
        fm2.addRow('Vds from (V)', self.dc_vds_from)
        fm2.addRow('Vds to (V)',   self.dc_vds_to)
        fm2.addRow('Vds step (V)', self.dc_vds_step)
        fm2.addRow('Vgs list [V]', self.dc_vgs_list)
        self._dc_vds_grp.setLayout(fm2)
        vb.addWidget(self._dc_vds_grp)

        self.dc_log = QCheckBox('Log scale (Id–Vgs only)')
        self.dc_log.setChecked(True)
        vb.addWidget(self.dc_log)

        # Field snapshot condition
        snap_grp = QGroupBox('Field snapshot (captured during sweep)')
        snap_grp.setStyleSheet('QGroupBox { font-size: 10px; }')
        snap_fm = QFormLayout(); snap_fm.setSpacing(4)
        snap_fm.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.dc_snap_en  = QCheckBox('Enable')
        self.dc_snap_vgs = make_spin(3.0, -20.0, 20.0, 0.5, 1, ' V')
        self.dc_snap_vds = make_spin(2.0,  0.0,  20.0, 0.5, 1, ' V')
        snap_fm.addRow('', self.dc_snap_en)
        snap_fm.addRow('at Vgs', self.dc_snap_vgs)
        snap_fm.addRow('at Vds', self.dc_snap_vds)
        snap_grp.setLayout(snap_fm)
        vb.addWidget(snap_grp)

        self.dc_run_btn  = QPushButton('▶  Run DC sweep')
        self.dc_run_btn.setStyleSheet(_btn_style)
        self.dc_run_btn.clicked.connect(self._run_dc)
        self.dc_stop_btn = QPushButton('■  Stop')
        self.dc_stop_btn.setEnabled(False)
        self.dc_stop_btn.clicked.connect(self._stop_sim)

        vb.addWidget(self.dc_run_btn)
        vb.addWidget(self.dc_stop_btn)
        vb.addStretch()
        parent.addLayout(vb)

        # show/hide groups on type change
        def _on_type_change(idx):
            self._dc_vgs_grp.setVisible(idx == 0)
            self._dc_vds_grp.setVisible(idx == 1)
        self.dc_type.currentIndexChanged.connect(_on_type_change)
        _on_type_change(0)

    def _build_tr_panel(self, parent):
        fm = QFormLayout()
        fm.setSpacing(5)
        fm.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.tr_vgs_off  = make_spin(-0.6, -20, 20, 0.1, 1, 'V')
        self.tr_vgs_on   = make_spin(6,   -20, 20, 0.5, 1, 'V')
        self.tr_vgs_read = make_spin(0.0, -20, 20, 0.5, 1, 'V')
        self.tr_vds      = make_spin(6,   -20, 20, 0.5, 1, 'V')
        self.tr_ton      = QLineEdit('1e-6')
        self.tr_toff     = make_spin(30,  0.001, 3600, 1, 0, 's')
        self.tr_npts     = make_spin(50,  10, 200, 10, 0)
        for w in [self.tr_ton]:
            w.setMaximumWidth(120)

        for lbl, w in [
            ('Vgs_off (V)', self.tr_vgs_off), ('Vgs_on (V)', self.tr_vgs_on),
            ('Vgs_read (V)', self.tr_vgs_read), ('Vds (V)', self.tr_vds),
            ('t_ON (s)', self.tr_ton), ('t_OFF (s)', self.tr_toff),
            ('Points/phase', self.tr_npts),
        ]:
            fm.addRow(lbl, w)

        note = QLabel(
            '<small><i>Vgs_read: depletion region near threshold (Vfb &lt; Vgs &lt; Vth) recommended</i></small>')
        note.setWordWrap(True)
        note.setStyleSheet('color: #888; padding: 2px 0;')

        self.tr_run_btn  = QPushButton('▶  Run transient')
        self.tr_run_btn.setStyleSheet(
            'QPushButton { background: #1A3A6A; color: #7AB8FF; border: 1px solid #2A5090;'
            'border-radius: 6px; padding: 6px; font-weight: bold; }'
            'QPushButton:hover { background: #1E4A88; }'
            'QPushButton:disabled { color: #444; border-color: #333; background: #222; }')
        self.tr_run_btn.clicked.connect(self._run_tr)

        self.tr_stop_btn = QPushButton('■  Stop')
        self.tr_stop_btn.setEnabled(False)
        self.tr_stop_btn.clicked.connect(self._stop_sim)

        # Field snapshot condition for transient
        tr_snap_grp = QGroupBox('Field snapshot (captured during simulation)')
        tr_snap_grp.setStyleSheet('QGroupBox { font-size: 10px; }')
        tr_snap_fm = QFormLayout(); tr_snap_fm.setSpacing(4)
        tr_snap_fm.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.tr_snap_en = QCheckBox('Enable')
        # Phase selector
        phase_row = QHBoxLayout()
        self.tr_snap_on_rb  = QRadioButton('ON phase')
        self.tr_snap_off_rb = QRadioButton('OFF phase')
        self.tr_snap_on_rb.setChecked(True)
        phase_row.addWidget(self.tr_snap_on_rb)
        phase_row.addWidget(self.tr_snap_off_rb)
        phase_row.addStretch()
        phase_w = QWidget(); phase_w.setLayout(phase_row)
        self.tr_snap_t = QLineEdit('1e-9')
        self.tr_snap_t.setMaximumWidth(120)
        tr_snap_fm.addRow('', self.tr_snap_en)
        tr_snap_fm.addRow('Phase', phase_w)
        tr_snap_fm.addRow('at t (s)', self.tr_snap_t)
        tr_snap_grp.setLayout(tr_snap_fm)

        vb = QVBoxLayout()
        vb.addLayout(fm)
        vb.addWidget(note)
        vb.addWidget(tr_snap_grp)
        vb.addWidget(self.tr_run_btn)
        vb.addWidget(self.tr_stop_btn)
        vb.addStretch()
        parent.addLayout(vb)

    # ── Device view update ────────────────────────────────────────────────────

    def _update_device_view(self):
        self.dev_canvas.set_options(
            mesh   = self.cb_mesh2d.isChecked(),
            labels = self.cb_labels2d.isChecked(),
            dims   = self.cb_dims2d.isChecked(),
        )
        self.dev_canvas.draw_device(
            Lch   = self.p_Lch.value(),
            tsemi = self.p_tsemi.value(),
            tox   = self.p_tox.value(),
            Lldd  = self.p_Lldd.value(),
            Lnp   = self.p_Lnp.value(),
            Nx    = self.p_nx.value(),
            Ny    = self.p_ny.value(),
        )

    # ── Collect params ────────────────────────────────────────────────────────

    def _device_params(self):
        def fval(w):
            try:    return float(w.text())
            except: return 0.0
        return {
            'Lch':   self.p_Lch.value(),
            'W':     self.p_W.value(),
            'tsemi': self.p_tsemi.value(),
            'tox':   self.p_tox.value(),
            'Lldd':  self.p_Lldd.value(),
            'Lnp':   self.p_Lnp.value(),
            'mun':     self.p_mun.value(),
            'eps_ins': self.p_eps_ins.value(),
            'eps_si':  self.p_eps_si.value(),
            'phi_m':   self.p_phi_m.value(),
            'Na':    fval(self.p_Na),
            'NdLDD': fval(self.p_NdLDD),
            'Ndnp':  fval(self.p_Ndnp),
            'NGA':   fval(self.p_NGA),
            'EGA':   self.p_EGA.value(),
            'WGA':   self.p_WGA.value(),
            'NGD':   fval(self.p_NGD),
            'EGD':   self.p_EGD.value(),
            'WGD':   self.p_WGD.value(),
            'NTA':   fval(self.p_NTA),
            'WTA':   self.p_WTA.value(),
            'NTD':   fval(self.p_NTD),
            'WTD':   self.p_WTD.value(),
            'sigma_acc': fval(self.p_sigma_acc),
            'sigma_don': fval(self.p_sigma_don),
            'taun':  fval(self.p_taun),
            'taup':  fval(self.p_taup),
        }

    def _update_dos(self):
        dp = self._device_params()
        self.dos_canvas.plot(dp)

    # ── Field Map tab ─────────────────────────────────────────────────────────

    def _build_field_map_panel(self, parent_layout):
        from PyQt6.QtWidgets import QComboBox, QLabel, QButtonGroup

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)

        ctrl.addWidget(QLabel('Quantity:'))
        self.fm_qty = QComboBox()
        for label, *_ in _FIELD_QUANTITIES:
            self.fm_qty.addItem(label)
        self.fm_qty.setMinimumWidth(240)
        ctrl.addWidget(self.fm_qty)
        ctrl.addStretch()
        parent_layout.addLayout(ctrl)

        # ── style controls row ────────────────────────────────────────────
        style_row = QHBoxLayout()
        style_row.setSpacing(12)

        style_row.addWidget(QLabel('Plot:'))
        self.fm_rb_colormap = QRadioButton('Colormap')
        self.fm_rb_contour  = QRadioButton('Contour')
        self.fm_rb_colormap.setChecked(True)
        _pt_grp = QButtonGroup(self)
        _pt_grp.addButton(self.fm_rb_colormap)
        _pt_grp.addButton(self.fm_rb_contour)
        style_row.addWidget(self.fm_rb_colormap)
        style_row.addWidget(self.fm_rb_contour)

        style_row.addSpacing(20)

        style_row.addWidget(QLabel('Mode:'))
        self.fm_rb_color = QRadioButton('Color')
        self.fm_rb_mono  = QRadioButton('Mono')
        self.fm_rb_color.setChecked(True)
        _cm_grp = QButtonGroup(self)
        _cm_grp.addButton(self.fm_rb_color)
        _cm_grp.addButton(self.fm_rb_mono)
        style_row.addWidget(self.fm_rb_color)
        style_row.addWidget(self.fm_rb_mono)
        style_row.addStretch()
        parent_layout.addLayout(style_row)

        self.fm_canvas = FieldMapCanvas()
        self.fm_toolbar = NavToolbar(self.fm_canvas, self)
        nav_row = QHBoxLayout()
        nav_row.addWidget(self.fm_toolbar)
        nav_row.addStretch()
        parent_layout.addLayout(nav_row)
        parent_layout.addWidget(self.fm_canvas)

        self.fm_qty.currentIndexChanged.connect(
            lambda idx: self.fm_canvas.update_quantity(idx))
        self.fm_rb_colormap.toggled.connect(
            lambda on: on and self.fm_canvas.set_plot_style(FieldMapCanvas.STYLE_COLORMAP))
        self.fm_rb_contour.toggled.connect(
            lambda on: on and self.fm_canvas.set_plot_style(FieldMapCanvas.STYLE_CONTOUR))
        self.fm_rb_color.toggled.connect(
            lambda on: on and self.fm_canvas.set_color_mode(FieldMapCanvas.COLOR_COLOR))
        self.fm_rb_mono.toggled.connect(
            lambda on: on and self.fm_canvas.set_color_mode(FieldMapCanvas.COLOR_MONO))

    # ── Save / Load params ────────────────────────────────────────────────────

    def _collect_all_params(self):
        """Return a JSON-serialisable dict with every GUI setting."""
        dp = self._device_params()

        # DC sweep panel
        dc = {
            'type_idx':  self.dc_type.currentIndex(),
            'vgs_from':  self.dc_vgs_from.value(),
            'vgs_to':    self.dc_vgs_to.value(),
            'vgs_step':  self.dc_vgs_step.value(),
            'vds_list':  self.dc_vds_list.text(),
            'vds_from':  self.dc_vds_from.value(),
            'vds_to':    self.dc_vds_to.value(),
            'vds_step':  self.dc_vds_step.value(),
            'vgs_list':  self.dc_vgs_list.text(),
            'log_scale': self.dc_log.isChecked(),
        }

        # Transient panel
        tr = {
            'vgs_off':  self.tr_vgs_off.value(),
            'vgs_on':   self.tr_vgs_on.value(),
            'vgs_read': self.tr_vgs_read.value(),
            'vds':      self.tr_vds.value(),
            'ton':      self.tr_ton.text(),
            'toff':     self.tr_toff.value(),
        }

        return {
            'version': 1,
            'device':  dp,
            'physics': self._phys_params(),
            'mesh':    self._mesh_cfg(),
            'dc':      dc,
            'transient': tr,
        }

    def _apply_all_params(self, data):
        """Write a saved param dict back to every GUI widget."""
        dp = data.get('device', {})

        def set_spin(w, v):
            if v is not None:
                w.setValue(v)

        def set_line(w, v):
            if v is not None:
                if isinstance(v, float):
                    s = f'{v:.3g}'
                else:
                    s = str(v)
                w.setText(s)

        set_spin(self.p_Lch,   dp.get('Lch'))
        set_spin(self.p_W,     dp.get('W'))
        set_spin(self.p_tsemi, dp.get('tsemi'))
        set_spin(self.p_tox,   dp.get('tox'))
        set_spin(self.p_Lldd,  dp.get('Lldd'))
        set_spin(self.p_Lnp,   dp.get('Lnp'))
        set_spin(self.p_mun,     dp.get('mun'))
        set_spin(self.p_eps_ins, dp.get('eps_ins'))
        set_spin(self.p_eps_si,  dp.get('eps_si'))
        set_spin(self.p_phi_m,   dp.get('phi_m'))
        set_line(self.p_Na,    dp.get('Na'))
        set_line(self.p_NdLDD, dp.get('NdLDD'))
        set_line(self.p_Ndnp,  dp.get('Ndnp'))
        set_line(self.p_NGA,   dp.get('NGA'))
        set_spin(self.p_EGA,   dp.get('EGA'))
        set_spin(self.p_WGA,   dp.get('WGA'))
        set_line(self.p_NGD,   dp.get('NGD'))
        set_spin(self.p_EGD,   dp.get('EGD'))
        set_spin(self.p_WGD,   dp.get('WGD'))
        set_line(self.p_NTA,   dp.get('NTA'))
        set_spin(self.p_WTA,   dp.get('WTA'))
        set_line(self.p_NTD,   dp.get('NTD'))
        set_spin(self.p_WTD,   dp.get('WTD'))
        # New split cross-sections; old JSON files carry a single 'sigma'
        set_line(self.p_sigma_acc, dp.get('sigma_acc', dp.get('sigma')))
        set_line(self.p_sigma_don, dp.get('sigma_don', dp.get('sigma')))
        set_line(self.p_taun,  dp.get('taun'))
        set_line(self.p_taup,  dp.get('taup'))

        for key, checked in data.get('physics', {}).items():
            if key in self.phys_checks:
                self.phys_checks[key].setChecked(bool(checked))

        mc = data.get('mesh', {})
        if 'nx' in mc: self.p_nx.setValue(mc['nx'])
        if 'ny' in mc: self.p_ny.setValue(mc['ny'])

        dc = data.get('dc', {})
        if 'type_idx' in dc:
            self.dc_type.setCurrentIndex(dc['type_idx'])
        set_spin(self.dc_vgs_from, dc.get('vgs_from'))
        set_spin(self.dc_vgs_to,   dc.get('vgs_to'))
        set_spin(self.dc_vgs_step, dc.get('vgs_step'))
        set_line(self.dc_vds_list, dc.get('vds_list'))
        set_spin(self.dc_vds_from, dc.get('vds_from'))
        set_spin(self.dc_vds_to,   dc.get('vds_to'))
        set_spin(self.dc_vds_step, dc.get('vds_step'))
        set_line(self.dc_vgs_list, dc.get('vgs_list'))
        if 'log_scale' in dc:
            self.dc_log.setChecked(bool(dc['log_scale']))

        tr = data.get('transient', {})
        set_spin(self.tr_vgs_off,  tr.get('vgs_off'))
        set_spin(self.tr_vgs_on,   tr.get('vgs_on'))
        set_spin(self.tr_vgs_read, tr.get('vgs_read'))
        set_spin(self.tr_vds,      tr.get('vds'))
        set_line(self.tr_ton,      tr.get('ton'))
        set_spin(self.tr_toff,     tr.get('toff'))

    def _save_params(self):
        path, _ = QFileDialog.getSaveFileName(
            self, 'Save parameters', '', 'TFT params (*.json);;All files (*)')
        if not path:
            return
        if not path.endswith('.json'):
            path += '.json'
        try:
            with open(path, 'w') as f:
                json.dump(self._collect_all_params(), f, indent=2)
        except Exception as e:
            QMessageBox.critical(self, 'Save error', str(e))

    def _load_params(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load parameters', '', 'TFT params (*.json);;All files (*)')
        if not path:
            return
        try:
            with open(path) as f:
                data = json.load(f)
            self._apply_all_params(data)
        except Exception as e:
            QMessageBox.critical(self, 'Load error', str(e))

    def _phys_params(self):
        return {k: cb.isChecked() for k, cb in self.phys_checks.items()}

    def _mesh_cfg(self):
        return {'nx': self.p_nx.value(), 'ny': self.p_ny.value()}

    # ── Run / Stop ────────────────────────────────────────────────────────────

    def _run_dc(self):
        def _parse_list(text, default):
            try:
                vals = [float(v.strip()) for v in text.split(',') if v.strip()]
                return vals if vals else [default]
            except Exception:
                return [default]

        if self.dc_type.currentIndex() == 0:   # Id–Vgs
            sweep = {
                'sweep_type': 'vgs',
                'vgs_from':   self.dc_vgs_from.value(),
                'vgs_to':     self.dc_vgs_to.value(),
                'vgs_step':   self.dc_vgs_step.value(),
                'vds_list':   _parse_list(self.dc_vds_list.text(), 6.0),
                'log_scale':  self.dc_log.isChecked(),
            }
        else:                                   # Id–Vds
            sweep = {
                'sweep_type': 'vds',
                'vds_from':   self.dc_vds_from.value(),
                'vds_to':     self.dc_vds_to.value(),
                'vds_step':   self.dc_vds_step.value(),
                'vgs_list':   _parse_list(self.dc_vgs_list.text(), 6.0),
                'log_scale':  False,
            }
        if self.dc_snap_en.isChecked():
            sweep['snap_vgs'] = self.dc_snap_vgs.value()
            sweep['snap_vds'] = self.dc_snap_vds.value()
        self._start_sim('dc', sweep)

    def _run_tr(self):
        try:    ton = float(self.tr_ton.text())
        except: ton = 1e-6
        sweep = {
            'vgs_off':  self.tr_vgs_off.value(),
            'vgs_on':   self.tr_vgs_on.value(),
            'vgs_read': self.tr_vgs_read.value(),
            'vds':      self.tr_vds.value(),
            'ton':      ton,
            'toff':     self.tr_toff.value(),
            'npts':     self.tr_npts.value(),
        }
        if self.tr_snap_en.isChecked():
            try:    snap_t = float(self.tr_snap_t.text())
            except: snap_t = 1e-9
            if self.tr_snap_on_rb.isChecked():
                sweep['snap_on_t']  = snap_t
            else:
                sweep['snap_off_t'] = snap_t
        self._start_sim('transient', sweep)

    def _start_sim(self, mode, sweep):
        if self._thread is not None and self._thread.isRunning():
            return
        self.log_edit.clear()
        # Clear previous results canvas
        self.res_canvas._last_dc        = None
        self.res_canvas._tr_partial_on  = None
        self.res_canvas._tr_partial_off = None
        self.res_canvas._tr_meta        = {}
        self._set_running(True)

        worker = SimWorker(mode, self._device_params(),
                           self._phys_params(), sweep, self._mesh_cfg())
        thread = QThread()
        worker.moveToThread(thread)
        worker.log.connect(self._on_log)
        if mode == 'dc':
            worker.partial.connect(self.res_canvas.plot_dc)
        else:
            worker.partial.connect(self.res_canvas.plot_transient)
        worker.finished.connect(self._on_finished)
        worker.error.connect(self._on_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        # Release Python references only after the OS thread has fully exited.
        # Capture thread/worker in the closure so the lambda owns the last ref
        # and prevents GC until QThread::finished fires.
        thread.finished.connect(
            lambda t=thread, w=worker: self._release_refs(t, w))
        thread.started.connect(worker.run)
        thread.start()

        self._worker = worker
        self._thread = thread

    def _release_refs(self, thread, worker):
        """Called from thread.finished — QThread has fully exited, safe to GC."""
        if self._thread is thread:
            self._thread = None
        if self._worker is worker:
            self._worker = None
        # Remove from graveyard if STOP had placed them there
        entry = (thread, worker)
        if entry in self._graveyard:
            self._graveyard.remove(entry)

    def _stop_sim(self):
        if self._worker:
            self._worker.abort()
            # Disconnect UI-facing signals so a dying worker cannot update
            # the UI or re-trigger _on_finished after a new sim is started.
            for sig, slot in [
                (self._worker.finished, self._on_finished),
                (self._worker.error,    self._on_error),
                (self._worker.log,      self._on_log),
                (self._worker.partial,  self.res_canvas.plot_dc),
            ]:
                try:
                    sig.disconnect(slot)
                except Exception:
                    pass

        # Move refs to graveyard — this keeps the Python wrapper alive so the
        # OS thread can finish without QThread::~QThread() being called on a
        # live thread.  _release_refs (already connected to thread.finished)
        # will pull them out of the graveyard once the thread exits.
        if self._thread is not None:
            self._graveyard.append((self._thread, self._worker))
        self._thread = None   # safe: graveyard holds the only remaining ref
        self._worker = None
        self._set_running(False)

    def _set_running(self, running):
        self.dc_run_btn.setEnabled(not running)
        self.tr_run_btn.setEnabled(not running)
        self.dc_stop_btn.setEnabled(running)
        self.tr_stop_btn.setEnabled(running)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_log(self, msg):
        self.log_edit.append(msg)
        sb = self.log_edit.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_finished(self, res):
        # Do NOT touch self._thread / self._worker here.
        # The QThread may not have fully exited yet — nulling the Python
        # wrapper while the OS thread is alive triggers QThread::~QThread()
        # → qFatal() → SIGABRT.  _release_refs (connected to thread.finished)
        # handles cleanup once the thread is truly gone.
        self._set_running(False)
        if not res.get('curves', [None]) and res.get('type') == 'dc':
            return   # aborted with no data — leave canvas as-is
        self._results = res
        if res.get('type') == 'dc':
            self.res_canvas.plot_dc(res)
        elif res.get('type') == 'transient':
            self.res_canvas.plot_transient(res)
        # Auto-display field snapshot if captured
        snap = res.get('field_snap')
        if snap is not None:
            self.fm_canvas.set_snapshot(snap, self.fm_qty.currentIndex())
            self.sim_tabs.setCurrentIndex(
                self.sim_tabs.count() - 1)  # switch to Field Map tab

    def _on_log_scale_toggle(self):
        if self.res_canvas._last_dc is not None:
            self.res_canvas.plot_dc(
                self.res_canvas._last_dc,
                log_override=self.res_log_cb.isChecked())

    def _on_error(self, tb):
        # Same reasoning as _on_finished: don't touch self._thread.
        self._set_running(False)
        self.log_edit.append('\n[ERROR]\n' + tb)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Dark palette
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window,          QColor('#1E1E1E'))
    pal.setColor(QPalette.ColorRole.WindowText,      QColor('#D4D4D4'))
    pal.setColor(QPalette.ColorRole.Base,            QColor('#141414'))
    pal.setColor(QPalette.ColorRole.AlternateBase,   QColor('#252525'))
    pal.setColor(QPalette.ColorRole.ToolTipBase,     QColor('#2A2A2A'))
    pal.setColor(QPalette.ColorRole.ToolTipText,     QColor('#D4D4D4'))
    pal.setColor(QPalette.ColorRole.Text,            QColor('#D4D4D4'))
    pal.setColor(QPalette.ColorRole.Button,          QColor('#2A2A2A'))
    pal.setColor(QPalette.ColorRole.ButtonText,      QColor('#D4D4D4'))
    pal.setColor(QPalette.ColorRole.BrightText,      QColor('#FFFFFF'))
    pal.setColor(QPalette.ColorRole.Link,            QColor('#4A9EFF'))
    pal.setColor(QPalette.ColorRole.Highlight,       QColor('#2255A0'))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor('#FFFFFF'))
    pal.setColor(QPalette.ColorRole.Mid,             QColor('#333333'))
    pal.setColor(QPalette.ColorRole.Dark,            QColor('#111111'))
    pal.setColor(QPalette.ColorRole.Shadow,          QColor('#000000'))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor('#666666'))
    # Disabled state
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor('#555555'))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text,       QColor('#555555'))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor('#555555'))
    app.setPalette(pal)

    win = MainWindow()
    win.show()
    win._update_device_view()   # initial render
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
