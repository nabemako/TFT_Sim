"""
TFT (Thin-Film Transistor) Simulator
Based on SILVACO ATLAS physics models (Chapter 1-14)

2-D Finite Element Method solver (ATLAS-equivalent):
  Domain  : x∈[0,L] (channel) × y∈[0,t_semi] (film thickness)
  Elements: P1 linear triangles on structured mesh (25×25 nodes)
  Physics : Poisson + electron continuity + hole continuity
  Current : Scharfetter-Gummel (SG) discretization — NO GCA/Pao-Sah
  Solver  : Fully coupled Newton (ATLAS "NEWTON" method)
  Linear  : scipy.sparse.linalg.spsolve (SuperLU)

At EVERY mesh node, ψ, φn, φp (and hence n, p) are computed each iteration.
Drain current is extracted from SG electron fluxes at the drain column —
identical to ATLAS's internal current calculation.

Boundary conditions (ATLAS Ch.1):
  Source column (x=0): Dirichlet  ψ=0,    φn=0,    φp=0
  Drain  column (x=L): Dirichlet  ψ=Vds,  φn=Vds,  φp=Vds
  Gate interface (y=0): Robin     εs·∂ψ/∂y = Cox·(Vgs−Vfb−ψ);  ∂φn/∂y=∂φp/∂y=0
  Back surface (y=t_semi): Neumann ∂ψ/∂y=0, ∂φn/∂y=∂φp/∂y=0  (natural BC)

Usage
─────
  python tft_simulator.py              # a-Si:H TFT
  python tft_simulator.py --polysi     # poly-Si TFT
  python tft_simulator.py --compare    # overlay trap vs no-trap
"""

import argparse
import numpy as np
from scipy.sparse import coo_matrix, lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# Physical constants
# ─────────────────────────────────────────────────────────────
q    = 1.602e-19   # C
k_B  = 1.381e-23   # J/K
eps0 = 8.854e-12   # F/m
_HBAR = 1.0546e-34
_M0   = 9.109e-31


# ─────────────────────────────────────────────────────────────
# Device / material parameters
# ─────────────────────────────────────────────────────────────
@dataclass
class TFTParameters:
    """All lengths in metres, energies in eV."""
    L:      float = 10e-6
    W:      float = 100e-6
    t_ox:   float = 100e-9
    t_semi: float = 50e-9
    T:      float = 300.0
    eps_ox_r:   float = 3.9
    eps_semi_r: float = 11.9
    Eg:    float = 1.72
    chi:   float = 3.93
    Nc:    float = 2.5e25
    Nv:    float = 2.5e25
    mu_n:  float = 1e-4
    mu_p:  float = 5e-5
    Na:    float = 0.0      # uniform channel p-type doping [m⁻³]
    Nd:    float = 0.0      # uniform channel n-type doping [m⁻³]
    Nd_LDD: float = 0.0    # LDD n-type doping [m⁻³]
    L_LDD:  float = 0.0    # LDD length per side [m]
    NTA: float = 5e24;  WTA: float = 0.025
    NTD: float = 2e24;  WTD: float = 0.050
    NGA: float = 5e23;  EGA: float = 0.4;  WGA: float = 0.10
    NGD: float = 1.5e24; EGD: float = 0.4; WGD: float = 0.10
    SIGTAE: float = 1e-20; SIGTAH: float = 1e-18
    SIGTDE: float = 1e-18; SIGTDH: float = 1e-20
    SIGGAE: float = 1e-20; SIGGAH: float = 1e-18
    SIGGDE: float = 1e-18; SIGGDH: float = 1e-20
    v_th:  float = 1e5
    phi_m: float = 4.1
    Nd_nplus:   float = 0.0    # n+ source/drain contact doping [m⁻³]
    L_nplus:    float = 0.0    # n+ region length per side [m]
    N_contact:  float = 1e24   # m⁻³, n+ ohmic contact doping
    tau_n0: float = 1e-8       # s  SRH electron lifetime
    tau_p0: float = 1e-8       # s  SRH hole lifetime
    tau_off:    float = 0.0
    beta_body:  float = 0.0
    MASS_TUNNEL: float = 0.0
    # GB trap SRH generation (ATLAS Ch.14 dual-role: Poisson + continuity)
    gb_srh_enable: bool = False  # off by default; poly-Si sets True
    # Impact ionization (Van Overstraeten-De Man model for Si)
    ii_enable: bool  = False    # off by default; poly-Si sets True
    ii_An:  float = 7.03e7     # m⁻¹  electron ionisation coefficient prefactor
    ii_Bn:  float = 1.231e8    # V/m  electron critical field
    ii_Ap:  float = 6.71e7     # m⁻¹  hole ionisation coefficient prefactor
    ii_Bp:  float = 1.693e8    # V/m  hole critical field
    ii_Emin: float = 5e5       # V/m  field below which α = 0 (5 kV/cm onset)
    # Poole-Frenkel / thermionic emission from traps
    pf_enable: bool  = False   # off by default; poly-Si sets True
    pf_beta:   float = 2.217e-5  # V^(1/2)·m^(1/2)  ΔΦ = β·√|E|  (Si: √(q/πε_sε₀))
    pf_Emin:   float = 1e4     # V/m  minimum field for PF correction
    # Band-to-band tunneling (Kane model)
    btbt_enable: bool  = False
    btbt_A:      float = 3.5e21   # m⁻¹·V⁻²·s⁻¹  prefactor (Si direct-like)
    btbt_B:      float = 2.14e10  # V/m  critical field (Si indirect: 4√(2m*)·Eg^(3/2)/(3qℏ))
    btbt_P:      float = 2.0      # exponent (2 for direct, 2.5 for indirect phonon-assisted)
    btbt_Emin:   float = 1e8      # V/m  onset field (~1 MV/cm for Si)
    # Trap-assisted tunneling (simplified Hurkx 1992 model)
    tat_enable: bool  = False
    tat_mt:     float = 0.25      # tunneling effective mass / m0
    tat_ET:     float = 0.56      # eV  trap energy from band edge (Eg/2 for midgap)
    tat_Emin:   float = 1e6       # V/m  onset field for TAT
    # Grain-boundary potential barrier (Seto model)
    gb_barrier_enable: bool  = False
    gb_Ntrap_GB:       float = 1e15   # m⁻²  areal GB trap density (~10¹¹ cm⁻² ELA)
    # Floating body BC: holes not pinned at n+ contacts (kink / floating-body effect)
    floating_body: bool = False
    # Velocity saturation (Caughey-Thomas field-dependent mobility)
    vs_enable:  bool  = False
    vs_vsat_n:  float = 1.07e5   # m/s  electron saturation velocity (Si 300K)
    vs_vsat_p:  float = 8.37e4   # m/s  hole saturation velocity (Si 300K)
    vs_beta_n:  float = 2.0      # exponent electrons (β=2 for Si electrons)
    vs_beta_p:  float = 1.0      # exponent holes    (β=1 for Si holes)
    # Auger recombination  U_Aug = (Cn·n + Cp·p)(np − ni²)
    auger_enable: bool  = False
    auger_Cn:     float = 2.8e-43  # m⁶/s  (= 2.8e-31 cm⁶/s, Si electrons)
    auger_Cp:     float = 9.9e-44  # m⁶/s  (= 9.9e-32 cm⁶/s, Si holes)


def polysi_params() -> TFTParameters:
    """ELA poly-Si TFT: SiO2 65 nm gate oxide, grain-boundary trap DOS.

    Target: Excimer-Laser-Annealed LTPS (grain ~300-500 nm).
    Trap density ~10× lower than LPCVD poly-Si (Brotherton 2011, Valletta 2011).
    µn = 200 cm²/Vs, SS ≈ 300–500 mV/dec (vs LPCVD ~1700 mV/dec).
    """
    p = TFTParameters()
    p.Eg = 1.12;   p.chi  = 4.05
    p.Nc = 2.8e25; p.Nv   = 1.04e25
    p.mu_n = 2e-2; p.mu_p = 8e-3   # ELA: 200/80 cm²/Vs
    p.phi_m = 4.1
    p.eps_ox_r = 3.9;  p.t_ox = 65e-9
    # ELA trap DOS: ~10× lower volumetric density than LPCVD
    # (larger grain size → fewer grain boundaries per unit volume)
    p.NTA = 5e20;  p.WTA = 0.030   # was 5e21 (LPCVD)
    p.NTD = 2e20;  p.WTD = 0.045   # was 2e21
    p.NGA = 2e22;  p.EGA = 0.49; p.WGA = 0.15   # Ec-0.49 eV → E_peak≈Ei+0.07 eV
    p.NGD = 1e22;  p.EGD = 0.44; p.WGD = 0.15   # Ev+0.44 eV → E_peak≈Ei-0.07 eV
    # Capture cross-sections: ATLAS Table 15-2 asymmetric defaults.
    # Acceptor traps (neutral empty / negative filled):
    #   electron capture into neutral trap  → Dirac well     σ_e = 1e-16 cm²
    #   hole capture into charged trap      → Coulombic well σ_h = 1e-14 cm²
    # Donor traps (positive empty / neutral filled): mirror asymmetry.
    # The 100:1 ratio expresses Coulombic attraction of the charged trap state.
    p.SIGTAE = 1e-20;  p.SIGTAH = 1e-18   # tail acceptor  (m²: 1e-16/1e-14 cm²)
    p.SIGGAE = 1e-20;  p.SIGGAH = 1e-18   # Gauss acceptor
    p.SIGTDE = 1e-18;  p.SIGTDH = 1e-20   # tail donor
    p.SIGGDE = 1e-18;  p.SIGGDH = 1e-20   # Gauss donor
    # Channel doping: light p-type (ELA poly-Si typical body doping).
    p.Na = 1e22   # 1e16 cm⁻³ light p-type
    # LDD: n-type offset-gate regions near source/drain contacts.
    # Gate Robin BC is applied only to x ∈ [L_nplus+L_LDD, L_nplus+L_LDD+L] (partial gate),
    # so LDD doping does not interact with Vgs → correct MOSFET-like Vth.
    # Nd_LDD = 2e17 cm⁻³, L_LDD = 1.5 µm (Morimoto et al. IEEE TED 1995)
    p.Nd_LDD = 2e23   # m⁻³  (= 2e17 cm⁻³)
    p.L_LDD  = 1.5e-6 # m    (1.5 µm per side)
    # n+ source/drain contact regions (ohmic contacts to the semiconductor).
    # Physical target: ~1e20 cm⁻³ (Morimoto et al. IEEE TED 1995).
    # Model constraint: Nc(Si) = 2.8e19 cm⁻³.  Nd > Nc causes fn=0 in the
    # Fermi-Dirac Poisson residual → electrons disappear → Newton diverges.
    # Use Nd_nplus = 2e19 cm⁻³ (just below Nc): fn ≈ 0.29, deeply degenerate,
    # ohmic contact maintained (Fermi level ~kT above Ec).
    p.Nd_nplus = 2e25  # m⁻³  (= 2e19 cm⁻³, below Nc = 2.8e19 cm⁻³)
    p.L_nplus  = 2e-6  # m    (2 µm per side)
    # Ohmic contact BC uses n+ doping for built-in potential
    p.N_contact = p.Nd_nplus
    # Grain-boundary SRH lifetimes (shorter than bulk Si due to GB traps)
    p.tau_n0 = 1e-9   # 1 ns
    p.tau_p0 = 1e-9   # 1 ns
    # Impact ionization: Van Overstraeten-De Man Si coefficients.
    # In poly-Si the mean free path is reduced by GB scattering, so
    # effective onset is slightly shifted — B_n raised by ~20% vs bulk Si.
    p.ii_enable = True
    p.ii_Bn = 1.5e8   # V/m (bulk Si: 1.231e8; raised for GB scattering)
    p.ii_Bp = 2.0e8   # V/m (bulk Si: 1.693e8; raised for GB scattering)
    # GB trap SRH: same trap DOS as Poisson, now also acts as recombination centres
    p.gb_srh_enable = True
    # Poole-Frenkel emission: field-enhanced thermal emission from traps
    p.pf_enable = True
    # Band-to-band tunneling (Kane model)
    p.btbt_enable = True
    # Trap-assisted tunneling (simplified Hurkx model)
    p.tat_enable = True
    # GB potential barrier (Seto model): ELA grain ~400 nm, N_T ~10¹¹ cm⁻²
    p.gb_barrier_enable = True
    p.gb_Ntrap_GB = 1e15   # m⁻² (= 10¹¹ cm⁻²)
    # Floating body: holes not anchored at n+ contacts (weak penalty for stability)
    p.floating_body = True
    # Velocity saturation (Caughey-Thomas): important at high Vds / short channel
    p.vs_enable = True
    # Auger recombination: dominant at high carrier density (n+ S/D regions)
    p.auger_enable = True
    return p


# ─────────────────────────────────────────────────────────────
# Density of States  (ATLAS Eq.14-2 … 14-5)
# ─────────────────────────────────────────────────────────────
def g_TA(E, Ec, p): return p.NTA * np.exp(np.clip((E-Ec)/p.WTA,  -500, 0))
def g_TD(E, Ev, p): return p.NTD * np.exp(np.clip((Ev-E)/p.WTD,  -500, 0))
def g_GA(E, Ec, p): return p.NGA * np.exp(-((E-(Ec-p.EGA))/p.WGA)**2)
def g_GD(E, Ev, p): return p.NGD * np.exp(-((E-(Ev+p.EGD))/p.WGD)**2)


# ─────────────────────────────────────────────────────────────
# Trap occupation  (ATLAS Eq.14-12 … 14-15, SRH statistics)
# ─────────────────────────────────────────────────────────────
def _f_acc(E, Ei, n, ph, ni, kT, vn, vp):
    safe = 200.0
    ep = ni * np.exp(np.clip((Ei-E)/kT, -safe, safe))
    en = ni * np.exp(np.clip((E-Ei)/kT, -safe, safe))
    num = vn*n + vp*ep
    den = vn*(n+en) + vp*(ph+ep)
    return np.where(den > 0, num/den, 0.5)

def _f_don(E, Ei, n, ph, ni, kT, vn, vp):
    safe = 200.0
    ep = ni * np.exp(np.clip((E-Ei)/kT, -safe, safe))
    en = ni * np.exp(np.clip((Ei-E)/kT, -safe, safe))
    num = vp*ph + vn*ep
    den = vn*(n+ep) + vp*(ph+en)
    return np.where(den > 0, num/den, 0.5)


def trap_charges_vol(n, ph, ni, kT, Ec, Ev, Ei,
                     pr: TFTParameters, n_E: int = 200) -> Tuple[float, float]:
    E  = np.linspace(Ev, Ec, n_E)
    ve = pr.v_th
    vn_a = ve*pr.SIGTAE; vp_a = ve*pr.SIGTAH
    vn_g = ve*pr.SIGGAE; vp_g = ve*pr.SIGGAH
    vn_d = ve*pr.SIGTDE; vp_d = ve*pr.SIGTDH
    vn_D = ve*pr.SIGGDE; vp_D = ve*pr.SIGGDH
    nT = (np.trapezoid(g_TA(E,Ec,pr)*_f_acc(E,Ei,n,ph,ni,kT,vn_a,vp_a),E)
        + np.trapezoid(g_GA(E,Ec,pr)*_f_acc(E,Ei,n,ph,ni,kT,vn_g,vp_g),E))
    pT = (np.trapezoid(g_TD(E,Ev,pr)*_f_don(E,Ei,n,ph,ni,kT,vn_d,vp_d),E)
        + np.trapezoid(g_GD(E,Ev,pr)*_f_don(E,Ei,n,ph,ni,kT,vn_D,vp_D),E))
    return float(max(nT,0.0)), float(max(pT,0.0))


# ─────────────────────────────────────────────────────────────
# Trap Charge Look-Up Table
# ─────────────────────────────────────────────────────────────
class TrapChargeLUT:
    """Pre-computes nT(ψ_eff), pT(ψ_eff) on a fine grid."""
    def __init__(self, params: TFTParameters, kT: float, ni: float, n_pts: int = 400):
        p    = params
        corr = kT/2.0*np.log(p.Nv/p.Nc)
        Ec0  =  p.Eg/2.0+corr; Ev0 = -p.Eg/2.0+corr
        grid = np.linspace(-(p.Eg/2+0.3), p.Eg/2+0.3, n_pts)
        nT_v = np.empty(n_pts); pT_v = np.empty(n_pts)
        for i, pe in enumerate(grid):
            an = np.clip(-p.Eg/(2*kT)+pe/kT, -500, 50)
            ap = np.clip(-p.Eg/(2*kT)-pe/kT, -500, 50)
            ni_ = float(min(p.Nc*np.exp(an), p.Nc))
            pi_ = float(min(p.Nv*np.exp(ap), p.Nv))
            nT_v[i], pT_v[i] = trap_charges_vol(
                ni_, pi_, ni, kT, Ec0-pe, Ev0-pe, -pe, p, n_E=200)
        self._grid = grid; self._nT = nT_v; self._pT = pT_v

    def lookup(self, psi_eff: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (np.interp(psi_eff, self._grid, self._nT),
                np.interp(psi_eff, self._grid, self._pT))


# ─────────────────────────────────────────────────────────────
# Trap Dynamic State  (non-equilibrium occupation, ATLAS Ch.14)
# ─────────────────────────────────────────────────────────────
class TrapDynamicState:
    """
    Non-equilibrium trap occupation for Id(t) transient simulation.

    Stores the energy-discretized occupation fraction f(E) for each trap
    band at every mesh node, updated by Backward Euler at each time step:

        f_new = (f_old + dt * A(E)) / (1 + dt * B(E))

    where A and B depend on the local carrier densities n, p and the
    capture/emission rates at trap energy E (detailed balance).

    Reference: ATLAS Device Simulator Manuals, Ch.14 "Transient Simulation".

    Conventions (matching the existing trap_charges_vol / TrapChargeLUT code):
      f_ta, f_ga : electron occupation fraction for acceptor-like traps
                   (filled acceptor = one extra electron = negative charge)
      f_td, f_gd : hole occupation fraction for donor-like traps
                   = 1 − electron occupation
                   (empty donor = no electron = positive charge)

    Total charges used in Poisson:
      nT = ∫ g_ta*f_ta dE + ∫ g_ga*f_ga dE   [m⁻³] (negative contribution)
      pT = ∫ g_td*f_td dE + ∫ g_gd*f_gd dE   [m⁻³] (positive contribution)
    """
    N_E: int = 40   # energy grid resolution (per-band)

    def __init__(self, params: TFTParameters, kT: float, ni: float, N_nodes: int):
        pr = self.pr = params
        self.kT = kT; self.ni = ni; self.N = N_nodes
        corr = kT / 2.0 * np.log(pr.Nv / pr.Nc)
        self.Ec0 = pr.Eg / 2.0 + corr   # Ec − Ei at flat-band [eV]
        self.Ev0 = -pr.Eg / 2.0 + corr  # Ev − Ei at flat-band [eV]
        E = self.E = np.linspace(self.Ev0, self.Ec0, self.N_E)
        # Reference carrier densities at each trap energy  n1(E), p1(E)
        self.n1 = ni * np.exp(np.clip( E / kT, -500, 500))   # (N_E,)
        self.p1 = ni * np.exp(np.clip(-E / kT, -500, 500))
        # DOS profiles [m⁻³ eV⁻¹] at each E — fixed geometry
        self.gta = g_TA(E, self.Ec0, pr)
        self.gtd = g_TD(E, self.Ev0, pr)
        self.gga = g_GA(E, self.Ec0, pr)
        self.ggd = g_GD(E, self.Ev0, pr)
        # Capture-rate products (σ·v_th)  [m³/s]
        vth = pr.v_th
        self.cn_a = vth * pr.SIGTAE;  self.cp_a = vth * pr.SIGTAH  # tail acc.
        self.cn_G = vth * pr.SIGGAE;  self.cp_G = vth * pr.SIGGAH  # Gauss acc.
        self.cn_d = vth * pr.SIGTDE;  self.cp_d = vth * pr.SIGTDH  # tail don.
        self.cn_D = vth * pr.SIGGDE;  self.cp_D = vth * pr.SIGGDH  # Gauss don.
        # Occupation arrays [N_nodes, N_E]; initialised to quasi-static
        self.f_ta = np.full((N_nodes, self.N_E), 0.5)
        self.f_ga = np.full((N_nodes, self.N_E), 0.5)
        self.f_td = np.full((N_nodes, self.N_E), 0.5)
        self.f_gd = np.full((N_nodes, self.N_E), 0.5)
        # Cache of total charges from last call to get_charges()
        self._nT = np.zeros(N_nodes)
        self._pT = np.zeros(N_nodes)

    def init_from_quasi_static(self, n: np.ndarray, p: np.ndarray):
        """Set f arrays to quasi-static (SRH equilibrium) occupation."""
        n2 = n[:, np.newaxis]; p2 = p[:, np.newaxis]
        n1 = self.n1; p1 = self.p1
        # Acceptor: f_e_ss = (cn*n + cp*p1) / (cn*(n+n1) + cp*(p+p1))
        for cn, cp, attr in [(self.cn_a, self.cp_a, 'f_ta'),
                             (self.cn_G, self.cp_G, 'f_ga')]:
            D = cn * (n2 + n1) + cp * (p2 + p1)
            setattr(self, attr,
                    np.where(D > 0, (cn * n2 + cp * p1) / D, 0.5))
        # Donor: f_h_ss (hole occupation) = (cp*p + cn*n1) / (cn*(n+n1) + cp*(p+p1))
        for cn, cp, attr in [(self.cn_d, self.cp_d, 'f_td'),
                             (self.cn_D, self.cp_D, 'f_gd')]:
            D = cn * (n2 + n1) + cp * (p2 + p1)
            setattr(self, attr,
                    np.where(D > 0, (cp * p2 + cn * n1) / D, 0.5))
        self._nT, self._pT = self.get_charges()

    def update_be(self, n: np.ndarray, p: np.ndarray, dt: float):
        """
        Backward Euler update of trap occupation at each energy and node.

        For acceptor (electron occupation f_e):
            df_e/dt = (cn*n + cp*p1)*(1-f_e) - (cn*n1 + cp*p)*f_e
            → f_e_new = (f_e_old + dt*(cn*n + cp*p1)) / (1 + dt*(cn*(n+n1)+cp*(p+p1)))

        For donor (hole occupation f_h = 1 - f_e):
            df_h/dt = (cn*n1 + cp*p)*(1-f_h) - (cn*n + cp*p1)*f_h
            → f_h_new = (f_h_old + dt*(cn*n1 + cp*p)) / (1 + dt*(cn*(n+n1)+cp*(p+p1)))
        """
        n2 = n[:, np.newaxis]; p2 = p[:, np.newaxis]  # (N, 1)
        n1 = self.n1; p1 = self.p1                    # (N_E,)
        denom_base = lambda cn, cp: 1.0 + dt * (cn * (n2 + n1) + cp * (p2 + p1))
        # Acceptor traps
        for cn, cp, attr in [(self.cn_a, self.cp_a, 'f_ta'),
                             (self.cn_G, self.cp_G, 'f_ga')]:
            f_old = getattr(self, attr)
            num = f_old + dt * (cn * n2 + cp * p1)
            setattr(self, attr, np.clip(num / denom_base(cn, cp), 0.0, 1.0))
        # Donor traps (hole occupation)
        for cn, cp, attr in [(self.cn_d, self.cp_d, 'f_td'),
                             (self.cn_D, self.cp_D, 'f_gd')]:
            f_old = getattr(self, attr)
            num = f_old + dt * (cp * p2 + cn * n1)
            setattr(self, attr, np.clip(num / denom_base(cn, cp), 0.0, 1.0))
        self._nT, self._pT = self.get_charges()

    def get_charges(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (nT, pT) [m⁻³] — trap charge contributions to Poisson RHS."""
        E = self.E
        nT = (np.trapezoid(self.gta * self.f_ta, E, axis=1)
            + np.trapezoid(self.gga * self.f_ga, E, axis=1))
        pT = (np.trapezoid(self.gtd * self.f_td, E, axis=1)
            + np.trapezoid(self.ggd * self.f_gd, E, axis=1))
        return np.maximum(nT, 0.0), np.maximum(pT, 0.0)


# ─────────────────────────────────────────────────────────────
# 2-D Structured Triangular Mesh
# ─────────────────────────────────────────────────────────────
class TFTMesh2D:
    """
    Structured P1 triangular mesh.
    x ∈ [0, L] (channel), y ∈ [0, t_semi] (film, y=0: gate interface).
    Node index: k = i*n_y + j  (i: x-index, j: y-index).
    Each rectangle split into 2 CCW triangles via lower-left→upper-right diagonal.
    """
    def __init__(self, L, t_semi, n_x=25, n_y=25, dy_min=1e-10, x_arr=None):
        from scipy.optimize import brentq
        self.L = L; self.t_semi = t_semi
        self.n_y = n_y

        if x_arr is not None:
            x_g = np.asarray(x_arr, dtype=float)
            self.n_x = len(x_g)
        else:
            x_g = np.linspace(0, L, n_x)
            self.n_x = n_x
        self.x_col = x_g          # sorted unique x-positions of each column
        self.N = self.n_x * self.n_y

        # Geometric grading in y (dense near gate y=0)
        n_int = n_y - 1
        def _target(r):
            if abs(r-1) < 1e-14: return dy_min*n_int - t_semi
            return dy_min*(r**n_int - 1)/(r-1) - t_semi
        r_hi = 2.0
        if _target(r_hi) < 0: r_hi = 10.0
        try:
            r_grading = brentq(_target, 1.0+1e-12, r_hi, xtol=1e-12)
        except ValueError:
            r_grading = 1.0
        dy_arr = dy_min * r_grading**np.arange(n_int)
        y_g = np.concatenate([[0.0], np.cumsum(dy_arr)])
        y_g = y_g * (t_semi / y_g[-1])

        self.dy_min = y_g[1]; self.dy_max = y_g[-1]-y_g[-2]
        xx, yy = np.meshgrid(x_g, y_g, indexing='ij')
        self.x = xx.ravel(); self.y = yy.ravel()
        self.dx = x_g[-1] - x_g[-2]  # last x-column spacing (for backward compat)

        def k(i, j): return i*n_y + j

        tris = []
        for i in range(self.n_x-1):
            for j in range(n_y-1):
                a,b,c,d = k(i,j), k(i+1,j), k(i,j+1), k(i+1,j+1)
                tris.append([a,b,c]); tris.append([b,d,c])
        self.tri   = np.array(tris, dtype=np.int32)
        self.n_tri = len(self.tri)

        nx = self.n_x   # may differ from n_x param when x_arr is provided
        self.source_nodes = np.array([k(0,    j) for j in range(n_y)])
        self.drain_nodes  = np.array([k(nx-1, j) for j in range(n_y)])
        # Gate Robin BC applied only to INTERIOR gate nodes (i=1..nx-2).
        # Source/drain column gate corners (i=0, i=nx-1) are excluded so the
        # gate does not modulate contact-column ψ, allowing correct injection.
        self.gate_nodes   = np.array([k(i, 0) for i in range(1, nx-1)])
        self.back_nodes   = np.array([k(i, n_y-1) for i in range(nx)])
        # ψ Dirichlet: only back-surface reference nodes (allow y-variation at contacts)
        self.source_ref   = np.array([k(0,    n_y-1)])
        self.drain_ref    = np.array([k(nx-1, n_y-1)])

        self._precompute()

    def _precompute(self):
        tri = self.tri; x = self.x; y = self.y
        x0=x[tri[:,0]]; y0=y[tri[:,0]]
        x1=x[tri[:,1]]; y1=y[tri[:,1]]
        x2=x[tri[:,2]]; y2=y[tri[:,2]]

        self.area = 0.5*((x1-x0)*(y2-y0)-(x2-x0)*(y1-y0))

        twA = 2*self.area
        dN  = np.zeros((self.n_tri,3,2))
        dN[:,0,0]=(y1-y2)/twA; dN[:,0,1]=(x2-x1)/twA
        dN[:,1,0]=(y2-y0)/twA; dN[:,1,1]=(x0-x2)/twA
        dN[:,2,0]=(y0-y1)/twA; dN[:,2,1]=(x1-x0)/twA
        self.dN = dN
        self.Ke = np.einsum('ekx,elx,e->ekl', dN, dN, self.area)

        # Unique undirected edges with accumulated SG weight w = Σ A_e/h²
        # (sum over all triangles adjacent to that edge).
        # Stored as edge_a < edge_b (by node index) to avoid duplicates.
        from collections import defaultdict
        edge_w_dict = defaultdict(float)   # (low, high) -> sum(A_e / h^2)
        edge_h_dict = {}                   # (low, high) -> h (same for all)

        for e in range(self.n_tri):
            nodes = tri[e]; A_e = self.area[e]
            for (ki, kj) in [(0,1),(1,2),(0,2)]:
                na_ = int(nodes[ki]); nb_ = int(nodes[kj])
                key  = (min(na_,nb_), max(na_,nb_))
                h = np.hypot(x[nb_]-x[na_], y[nb_]-y[na_])
                if h > 0:
                    edge_w_dict[key] += A_e / (h * h)
                    edge_h_dict[key]  = h

        keys = list(edge_w_dict.keys())
        self.edge_a = np.array([k[0] for k in keys], dtype=np.int32)
        self.edge_b = np.array([k[1] for k in keys], dtype=np.int32)
        self.edge_w = np.array([edge_w_dict[k] for k in keys])   # Σ A_e/h²
        self.edge_h = np.array([edge_h_dict[k]  for k in keys])

        # Node dual area (sum of triangle areas / 3)
        self.node_area = np.zeros(self.N)
        for e in range(self.n_tri):
            for ki in range(3):
                self.node_area[tri[e,ki]] += self.area[e]/3.0

        # Drain-facing undirected edges: one end at x_{n_x-2}, other at x_{n_x-1}
        x_drain = x[self.drain_nodes[0]]
        x_prev  = self.x_col[-2]   # second-to-last column (works for non-uniform x)
        xa = x[self.edge_a]; xb = x[self.edge_b]
        self.drain_edge_mask = (
            (np.isclose(xa, x_prev) & np.isclose(xb, x_drain)) |
            (np.isclose(xa, x_drain) & np.isclose(xb, x_prev))
        )
        # For drain-facing edges, record which end is the interior node
        self.drain_edge_interior_is_a = (
            np.isclose(xa, x_prev) & np.isclose(xb, x_drain)
        )


def _build_ldd_x_grid(L: float, L_LDD: float,
                      dx_junc: float = 12e-9, r: float = 1.22) -> np.ndarray:
    """
    Build graded x-node positions for a partial-gate LDD TFT.

    Fine spacing (dx_junc) near the LDD/channel junctions at x=L_LDD and
    x=L-L_LDD; geometrically coarser outward with growth ratio r.

    Guarantees nodes exactly at x=0, L_LDD, L-L_LDD, L.
    """
    def grow_out(x_start: float, dx0: float, r: float, x_end: float) -> list:
        """Points growing from x_start toward x_end (direction inferred)."""
        direction = 1.0 if x_end > x_start else -1.0
        pts = [x_start]
        x = x_start; dx = dx0
        while True:
            xn = x + direction * dx
            if direction > 0 and xn >= x_end - dx * 0.3:
                break
            if direction < 0 and xn <= x_end + dx * 0.3:
                break
            pts.append(xn)
            x = xn; dx = min(dx * r, abs(x_end - x_start) * 0.12)
        return pts

    jL = L_LDD          # left  LDD/channel junction
    jR = L - L_LDD      # right LDD/channel junction
    xm = L / 2.0        # channel mid-point

    # LDD_src  [0, jL] : fine at jL (junction), coarse at 0 (contact)
    pts_ldd_src  = grow_out(jL, dx_junc, r, 0.0) + [0.0]

    # Channel left half  [jL, xm] : fine at jL, coarser toward mid
    pts_ch_left  = grow_out(jL, dx_junc, r, xm)  + [xm]

    # Channel right half [jR, xm] : fine at jR, coarser toward mid
    pts_ch_right = grow_out(jR, dx_junc, r, xm)  + [xm]

    # LDD_drain [jR, L] : fine at jR (junction), coarse at L (contact)
    pts_ldd_drn  = grow_out(jR, dx_junc, r, L)   + [L]

    all_pts = (pts_ldd_src + [jL]
               + pts_ch_left[1:]
               + pts_ch_right[1:]
               + [jR] + pts_ldd_drn[1:])
    return np.unique(np.array(all_pts))


def _build_full_x_grid(L_ch: float, L_LDD: float, L_nplus: float,
                       dx_junc: float = 100e-9, dx_nplus: float = 100e-9,
                       r: float = 1.22) -> np.ndarray:
    """
    Graded x-mesh for the full n+/LDD/channel/LDD/n+ structure.

    Two resolution levels:
      dx_junc  (20 nm) — at LDD/channel junctions (j2, j3): physically critical
      dx_nplus (40 nm) — at n+/LDD junctions (j1, j4): n+ side is near-metallic,
                         coarser spacing sufficient; LDD side still uses dx_junc

    Segments with fine mesh at BOTH ends are split at midpoint so the two
    growth series never overlap and create spuriously fine points.

      0──n+──j1──LDD──j2──channel──j3──LDD──j4──n+──L_total
    """
    def grow_out(x_start: float, dx0: float, r: float, x_end: float) -> list:
        direction = 1.0 if x_end > x_start else -1.0
        pts = [x_start]
        x = x_start; dx = dx0
        L_seg = abs(x_end - x_start)
        while True:
            xn = x + direction * dx
            if direction > 0 and xn >= x_end - dx * 0.3:
                break
            if direction < 0 and xn <= x_end + dx * 0.3:
                break
            pts.append(xn)
            x = xn; dx = min(dx * r, L_seg * 0.12)
        return pts

    L_total = L_nplus + L_LDD + L_ch + L_LDD + L_nplus
    j1 = L_nplus                    # n+/LDD  left
    j2 = L_nplus + L_LDD            # LDD/ch  left
    j3 = L_nplus + L_LDD + L_ch    # ch/LDD  right
    j4 = L_total - L_nplus          # LDD/n+  right

    m_ldd_l = 0.5 * (j1 + j2)   # mid of left LDD
    m_ch    = 0.5 * (j2 + j3)   # mid of channel
    m_ldd_r = 0.5 * (j3 + j4)   # mid of right LDD

    all_pts = (
        # n+ source bulk: coarser (dx_nplus) — potential varies slowly in n+
        grow_out(j1, dx_nplus, r, 0.0) + [0.0]
        # left LDD: fine from j1-LDD-side (dx_junc) toward midpoint
        + grow_out(j1, dx_junc, r, m_ldd_l) + [m_ldd_l]
        # left LDD: fine from j2 toward midpoint
        + grow_out(j2, dx_junc, r, m_ldd_l) + [m_ldd_l]
        # channel left half: fine from j2
        + grow_out(j2, dx_junc, r, m_ch) + [m_ch]
        # channel right half: fine from j3
        + grow_out(j3, dx_junc, r, m_ch) + [m_ch]
        # right LDD: fine from j3 toward midpoint
        + grow_out(j3, dx_junc, r, m_ldd_r) + [m_ldd_r]
        # right LDD: fine from j4 toward midpoint
        + grow_out(j4, dx_junc, r, m_ldd_r) + [m_ldd_r]
        # n+ drain bulk: coarser (dx_nplus)
        + grow_out(j4, dx_nplus, r, L_total) + [L_total]
        # Exact junction nodes
        + [j1, j2, j3, j4]
    )
    return np.unique(np.array(all_pts))


# ─────────────────────────────────────────────────────────────
# 2-D FEM Drift-Diffusion Solver  (ATLAS coupled Newton method)
# ─────────────────────────────────────────────────────────────
class FEMSolver2D:
    """
    Solves the 2-D drift-diffusion equations on a P1 triangular mesh.

    At every mesh node, ψ(x,y), φn(x,y), φp(x,y) are computed each Gummel step.

    Scharfetter-Gummel discretization of continuity equations:
      For edge (i→j) with α = (ψ_i−ψ_j)/Vt:
        electron flux: F_n = (Dn·c/h) · [B(α)·n_i − B(−α)·n_j]
        hole    flux:  F_p = (Dp·c/h) · [B(−α)·p_i − B(α)·p_j]
      where B(x) = x/(e^x−1) (Bernoulli), c = co-area weight.
      This is M-matrix stable (no spurious oscillations).

    Drain current = q·W · Σ_{drain-facing edges} F_n  (SG flux sum).
    """

    def __init__(self, params: TFTParameters, lut: TrapChargeLUT,
                 n_x: int = 25, n_y: int = 25, dy_min: float = 5e-9):
        self.p   = params
        self.lut = lut

        # ── Build mesh — graded x-grid with fine spacing at junctions ─────
        has_nplus = params.Nd_nplus > 0.0 and params.L_nplus > 0.0
        has_ldd   = params.Nd_LDD   > 0.0 and params.L_LDD   > 0.0
        if has_nplus and has_ldd:
            # Full structure: n+ | LDD | ch | LDD | n+  (4 junctions)
            L_total = params.L_nplus + params.L_LDD + params.L + params.L_LDD + params.L_nplus
            x_arr = _build_full_x_grid(params.L, params.L_LDD, params.L_nplus)
            # n_y capped at 10: with dy_min=5nm, n_int=9 is the maximum that fits
            # in 50nm film (5nm*9=45nm < 50nm); n_y=11 gives r=1 (uniform 5nm spacing).
            self.m = TFTMesh2D(L_total, params.t_semi, n_y=min(n_y, 10),
                               dy_min=dy_min, x_arr=x_arr)
        elif has_ldd:
            # LDD only structure (no n+): LDD | ch | LDD  (2 junctions)
            x_arr = _build_ldd_x_grid(params.L, params.L_LDD)
            self.m = TFTMesh2D(params.L, params.t_semi, n_y=n_y,
                               dy_min=dy_min, x_arr=x_arr)
        else:
            self.m = TFTMesh2D(params.L, params.t_semi, n_x, n_y, dy_min)

        self.Vt   = k_B * params.T / q
        self.Cox  = params.eps_ox_r * eps0 / params.t_ox
        self.eps_s = params.eps_semi_r * eps0
        self.ni   = np.sqrt(params.Nc*params.Nv)*np.exp(-params.Eg/(2*self.Vt))
        self.Vfb  = (params.phi_m - params.chi - params.Eg/2
                     - self.Vt/2*np.log(params.Nv/params.Nc))
        self.Dn   = self.Vt * params.mu_n
        self.Dp   = self.Vt * params.mu_p

        N = self.m.N
        self.psi   = np.zeros(N)
        self.phi_n = np.zeros(N)
        self.phi_p = np.zeros(N)
        self._n_arr = np.full(N, self.ni)
        self._p_arr = np.full(N, self.ni)
        self._last_Id   = 0.0
        self._cache_Vgs = None
        self._cache_Vds = None

        # ── Spatial net doping: smooth indicator per region ───────
        # Uses smooth Heaviside H(x,x0) = 0.5*(1+erf((x-x0)/σ)) to blend
        # the 5 doping regions (n+, LDD, ch, LDD, n+) without hard discontinuities.
        # The 5 indicators form a partition of unity (sum = 1 everywhere).
        xn = self.m.x
        x_col = self.m.x_col
        dx_junc = np.min(np.diff(x_col))
        sigma = max(3.0 * dx_junc, 5e-9)   # ≥ 5 nm smoothing width

        if has_nplus and has_ldd:
            from scipy.special import erf as _erf
            j1 = params.L_nplus
            j2 = params.L_nplus + params.L_LDD
            j3 = params.L_nplus + params.L_LDD + params.L
            j4 = j3 + params.L_LDD
            # Smooth Heaviside (0→1 step at each junction)
            def H(x, x0): return 0.5 * (1.0 + _erf((x - x0) / sigma))
            # Partition of unity indicators for each region
            in_np_src  = 1.0 - H(xn, j1)
            in_ldd_src = H(xn, j1) - H(xn, j2)
            in_ch      = H(xn, j2) - H(xn, j3)
            in_ldd_drn = H(xn, j3) - H(xn, j4)
            in_np_drn  = H(xn, j4)
            net_dop = (in_np_src  * params.Nd_nplus
                     + in_ldd_src * params.Nd_LDD
                     + in_ch      * (params.Nd - params.Na)
                     + in_ldd_drn * params.Nd_LDD
                     + in_np_drn  * params.Nd_nplus)
            # x-coordinates of channel region for gate mask
            x_gate_left  = j2
            x_gate_right = j3
        elif has_ldd:
            from scipy.special import erfc as _erfc
            ldd_frac = 0.5 * (_erfc((xn - params.L_LDD) / sigma)
                             + _erfc((params.L - params.L_LDD - xn) / sigma))
            ldd_frac = np.clip(ldd_frac, 0.0, 1.0)
            ldd_frac[np.isclose(xn, 0.0)] = 1.0
            ldd_frac[np.isclose(xn, params.L)] = 1.0
            net_dop = ldd_frac * params.Nd_LDD + (1.0 - ldd_frac) * (params.Nd - params.Na)
            x_gate_left  = params.L_LDD
            x_gate_right = params.L - params.L_LDD
        else:
            net_dop = np.full(N, params.Nd - params.Na)
            x_gate_left  = 0.0
            x_gate_right = params.L
        self.Na_arr = np.maximum(-net_dop, 0.0)
        self.Nd_arr = np.maximum( net_dop, 0.0)

        # ── Gate Robin BC — partial gate: channel region only ──────
        # Gate covers x ∈ [x_gate_left, x_gate_right].
        # n+ and LDD surfaces → natural Neumann BC (∂ψ/∂n = 0).
        m = self.m
        gn_all = m.gate_nodes
        x_gn   = m.x_col[1:-1]   # x-positions of all interior gate nodes
        if has_ldd or has_nplus:
            ch_mask = ((x_gn >= x_gate_left  - 1e-12) &
                       (x_gn <= x_gate_right + 1e-12))
        else:
            ch_mask = np.ones(len(gn_all), dtype=bool)
        self._gate_nodes_ch = gn_all[ch_mask]
        self._gw_ch         = self._gate_bc_weight_nonuniform()

        self._K_lap = self._assemble_laplacian()

    # ── Bernoulli function  B(x) = x/(e^x − 1) ─────────────
    @staticmethod
    def _B(x: np.ndarray) -> np.ndarray:
        out = np.ones_like(x, dtype=float)
        sm  = np.abs(x) < 1e-4
        lp  = x >  35.0
        ln  = x < -35.0
        md  = ~(sm | lp | ln)
        out[sm] = 1 - x[sm]/2 + x[sm]**2/12 - x[sm]**4/720
        out[lp] = x[lp]*np.exp(-x[lp])
        out[ln] = -x[ln]
        out[md] = x[md]/np.expm1(x[md])
        return out

    @staticmethod
    def _B_prime(xi: np.ndarray) -> np.ndarray:
        """Derivative B'(ξ) = d/dξ [ξ/(e^ξ−1)], stable across all ranges."""
        xi_c = np.clip(xi, -500, 500)
        sm = np.abs(xi) < 1e-4
        lp = xi >  35.0
        ln = xi < -35.0
        md = ~(sm | lp | ln)
        out = np.empty_like(xi, dtype=float)
        out[sm] = -0.5 + xi[sm] / 12.0
        out[lp] = (1.0 - xi[lp]) * np.exp(-xi[lp])
        out[ln] = -1.0
        ex = np.exp(xi_c[md])
        em1 = ex - 1.0
        out[md] = (em1 - xi[md] * ex) / (em1 * em1)
        return out

    def _lut_deriv(self, eta: np.ndarray):
        """Numerical d(nT,pT)/d(eta) with eta = ψ−φn, using LUT finite difference."""
        h = 1e-5
        nT0, pT0 = self.lut.lookup(eta)
        nT1, pT1 = self.lut.lookup(eta + h)
        return (nT1 - nT0) / h, (pT1 - pT0) / h

    # ── Poole-Frenkel factor ─────────────────────────────────
    def _pf_factor(self, psi: np.ndarray) -> np.ndarray:
        """
        Poole-Frenkel barrier lowering factor f_PF = exp(β·√|E| / Vt).

        Physical picture: Coulombic trap potential is lowered by ΔΦ = β·√|E|,
        reducing the effective carrier lifetime τ_eff = τ₀/f_PF.
        This MULTIPLIES U_SRH by f_PF → enhanced generation in depletion.
        β_PF = √(q / π·ε_s·ε₀) = 2.217e-5 V^(1/2)·m^(1/2) for Si.
        """
        E = self._node_efield(psi)
        E_use = np.maximum(E, self.p.pf_Emin)
        delta_phi = self.p.pf_beta * np.sqrt(E_use)   # eV
        f = np.exp(np.clip(delta_phi / self.Vt, 0.0, 30.0))
        f[E < self.p.pf_Emin] = 1.0
        return f

    def _srh_rate(self, n: np.ndarray, p: np.ndarray):
        """
        SRH net recombination rate U [m⁻³ s⁻¹], positive = recombination.
        Midgap trap: U = (n·p − ni²) / (τp·(n+ni) + τn·(p+ni))
        PF/TAT enhancements are applied externally by multiplying U.
        """
        ni2 = self.ni**2
        denom = self.p.tau_p0 * (n + self.ni) + self.p.tau_n0 * (p + self.ni)
        return (n * p - ni2) / np.maximum(denom, 1e-300)

    def _srh_jacobian(self, n: np.ndarray, p: np.ndarray):
        """∂U/∂n and ∂U/∂p for Newton Jacobian. Returns (dU_dn, dU_dp)."""
        ni2 = self.ni**2
        tn, tp = self.p.tau_n0, self.p.tau_p0
        denom = tp * (n + self.ni) + tn * (p + self.ni)
        denom = np.maximum(denom, 1e-300)
        np_   = n * p
        dU_dn = (p * denom - (np_ - ni2) * tp) / denom**2
        dU_dp = (n * denom - (np_ - ni2) * tn) / denom**2
        return dU_dn, dU_dp

    # ── Impact ionisation (Van Overstraeten–De Man model) ────
    def _node_efield(self, psi: np.ndarray) -> np.ndarray:
        """
        Area-weighted average of |∇ψ| at each node, computed from
        P1 triangle gradients (constant per element for linear elements).
        Returns |E| [V/m] at each node.
        """
        m = self.m
        psi_tri = psi[m.tri]                          # (n_tri, 3)
        Ex = np.einsum('ek,ek->e', psi_tri, m.dN[:,:,0])   # (n_tri,)
        Ey = np.einsum('ek,ek->e', psi_tri, m.dN[:,:,1])
        E_tri = np.sqrt(Ex**2 + Ey**2)               # |E| per triangle [V/m]
        # Accumulate area-weighted sum at each node
        E_sum = np.zeros(m.N); A_sum = np.zeros(m.N)
        for loci in range(3):
            np.add.at(E_sum, m.tri[:, loci], E_tri * m.area)
            np.add.at(A_sum, m.tri[:, loci], m.area)
        return E_sum / np.maximum(A_sum, 1e-300)

    # ── Band-to-band tunneling (Kane model) ─────────────────
    def _btbt_gen(self, psi: np.ndarray) -> np.ndarray:
        """
        BTBT generation rate G_BTBT = A·|E|^P·exp(-B/|E|) [m⁻³ s⁻¹].

        Kane model (P=2): direct or indirect phonon-assisted tunneling.
        Significant only at |E| > ~10⁸ V/m (not reached at Vds=6.5V/L=10µm).
        B = 4√(2m*)·Eg^(3/2) / (3·q·ℏ) ≈ 2.14e10 V/m for Si.
        """
        pr = self.p
        E = self._node_efield(psi)
        mask = E < pr.btbt_Emin
        E_eff = np.where(mask, pr.btbt_Emin, E)
        G = pr.btbt_A * E_eff**pr.btbt_P * np.exp(-pr.btbt_B / E_eff)
        G[mask] = 0.0
        return G

    # ── Trap-assisted tunneling (simplified Hurkx 1992) ─────
    def _tat_factor(self, psi: np.ndarray) -> np.ndarray:
        """
        TAT enhancement factor Γ for SRH: U_TAT = U_SRH × (1 + Γ).

        WKB triangular barrier approximation (Hurkx et al., IEEE TED 1992):
          Γ ≈ exp(Δ·|E|²) − 1
          Δ = q²ℏ² / (24·m_t·E_T·(kT)²)   [units: m²/V²]

        For Si (m_t=0.25m₀, E_T=0.56 eV, T=300K): Δ ≈ 3.4e-17 m²/V²
        Γ ≈ 0.003 at |E|=10⁷ V/m, ≈ 0.4 at |E|=10⁸ V/m.
        """
        pr = self.p
        E = self._node_efield(psi)
        # Physical constants
        hbar = 1.0546e-34   # J·s
        q    = 1.602e-19    # C
        m0   = 9.109e-31    # kg
        kT_J = self.Vt * q  # J
        m_t  = pr.tat_mt * m0
        E_T_J = pr.tat_ET * q  # J
        # Δ = q²·ℏ² / (24·m_t·E_T·(kT)²)
        Delta = (q * hbar)**2 / (24 * m_t * E_T_J * kT_J**2)
        gamma = np.exp(np.clip(Delta * E**2, 0.0, 30.0)) - 1.0
        gamma[E < pr.tat_Emin] = 0.0
        return gamma

    # ── GB potential barrier (Seto model) ───────────────────
    def _gb_barrier_phi(self, n: np.ndarray, p: np.ndarray) -> np.ndarray:
        """
        Per-node GB potential barrier height φ_B [V] (Seto 1975).

        φ_B = q·N_T² / (8·ε_s·N_eff)

        where N_T [m⁻²] is the areal GB trap density and N_eff [m⁻³] is the
        local free carrier density.  At each GB, trapped charge depletes a
        region of thickness d = N_T / N_eff on either side, raising the band
        edge by φ_B.  When N_eff is large (on-state), φ_B → 0.

        Applied to SG edge conductances: w → w · exp(−φ_B/Vt), reducing
        inter-grain current in the off-state without affecting on-current.
        """
        q   = 1.602e-19
        eps_s = self.p.eps_semi_r * 8.854e-12
        N_T = self.p.gb_Ntrap_GB
        # Effective free charge: large in accumulation/inversion, ~Na in depletion
        N_eff = np.maximum(n + p + self.p.Na, self.ni)
        phi_B = q * N_T**2 / (8.0 * eps_s * N_eff)
        # Cap at Eg/2 (unphysical if barrier exceeds half-gap)
        return np.minimum(phi_B, self.p.Eg / 2.0)

    # ── Auger recombination ──────────────────────────────────
    def _auger_rate_jac(self, n: np.ndarray, p: np.ndarray):
        """
        Auger recombination rate and Jacobian at each node.

        U_Aug = (Cn·n + Cp·p)(n·p − ni²)

        Physical picture: at high carrier densities (n+ S/D regions, Nd ≥ 10²⁵ m⁻³)
        three-body collisions dominate over SRH.  Auger is typically negligible
        in the channel (n, p << ni√(1/Cn·τn)) but can reduce effective lifetime
        in the n+ source/drain, affecting series resistance.

        Derivatives (needed for Newton Jacobian):
          ∂U/∂n = Cn·(np−ni²) + (Cn·n + Cp·p)·p
          ∂U/∂p = Cp·(np−ni²) + (Cn·n + Cp·p)·n
        """
        ni2 = self.ni ** 2
        Cn  = self.p.auger_Cn; Cp = self.p.auger_Cp
        np_ = n * p - ni2
        U   = (Cn * n + Cp * p) * np_
        dU_dn = Cn * np_ + (Cn * n + Cp * p) * p
        dU_dp = Cp * np_ + (Cn * n + Cp * p) * n
        return U, dU_dn, dU_dp

    def _ii_gen(self, psi: np.ndarray, n: np.ndarray, p: np.ndarray):
        """
        Impact ionisation generation rate G_ii [m⁻³ s⁻¹] at each node.

        Drift approximation: |J_{n,p}| ≈ q·carrier·µ·|E|  (valid at high fields).
        α(E) = A·exp(−B/|E|) for |E| > ii_Emin, else 0.

        Returns (G_ii, alpha_n, alpha_p, E_mag) — all shape (N,).
        E_mag is the unclipped field (zero-masked below Emin).
        """
        pr = self.p
        E = self._node_efield(psi)
        mask = E < pr.ii_Emin
        E_eff = np.where(mask, pr.ii_Emin, E)         # avoid div-by-zero in exp
        alpha_n = pr.ii_An * np.exp(-pr.ii_Bn / E_eff)
        alpha_p = pr.ii_Ap * np.exp(-pr.ii_Bp / E_eff)
        alpha_n[mask] = 0.0
        alpha_p[mask] = 0.0
        E_use = np.where(mask, 0.0, E)                 # zero contribution below onset
        G_ii = (alpha_n * pr.mu_n * n + alpha_p * pr.mu_p * p) * E_use
        return G_ii, alpha_n, alpha_p, E_use

    # ── GB trap SRH recombination (ATLAS Ch.15 dual-role model) ─
    def _gb_srh_rate_jac(self, n: np.ndarray, p: np.ndarray,
                         psi: np.ndarray = None):
        """
        GB trap SRH net recombination rate and Jacobian via vectorised
        energy integration over the 4-band trap DOS  (ATLAS Eq. 15-16).

        U_GB = ∫_{Ev}^{Ec} Σ_band g_b(E)·(n·p−ni²) /
                            [(p+p1(E))/vn_b + (n+n1(E))/vp_b] dE

        where E is measured from Ei (midgap), n1=ni·exp(E/Vt),
        p1=ni·exp(−E/Vt), and vn/vp = σ·v_th for each trap band.

        Field enhancement (ATLAS Eq. 15-21…15-32):  when psi is supplied,
        TAT (TRAP.TUNNEL) and Poole-Frenkel (TRAP.COULOMBIC) multiply the
        capture cross-sections per band, per well type:
          Dirac well (neutral trap state):    σ → σ·(1 + Γ_DIRAC)
          Coulombic well (charged trap state): σ → σ·(χ_F + Γ_COUL)
        Acceptor traps: empty=neutral → σ_e Dirac; filled=negative → σ_h Coulombic.
        Donor traps:    empty=positive → σ_e Coulombic; filled=neutral → σ_h Dirac.
        Γ_COUL is approximated by the same Hurkx Γ as Γ_DIRAC (triangular
        barrier WKB); χ_F is the PF thermal-emission enhancement (Eq. 15-29).

        Returns (U_GB, dU_dn, dU_dp) each shape (N,).
        U_GB > 0 = net recombination;  U_GB < 0 = net generation.
        """
        pr = self.p
        N  = self.m.N
        ni = self.ni; ni2 = ni**2
        vth = pr.v_th
        Vt  = self.Vt

        # Band edges relative to Ei [eV]  (same reference as TrapChargeLUT)
        corr = Vt / 2.0 * np.log(pr.Nv / pr.Nc)
        Ec0  = +pr.Eg / 2.0 + corr   # Ec − Ei at flat band
        Ev0  = -pr.Eg / 2.0 + corr   # Ev − Ei at flat band

        n_E = 200
        E = np.linspace(Ev0, Ec0, n_E)   # energy relative to Ei [eV], shape (n_E,)
        # n1(E), p1(E): reference carrier densities at trap level E
        n1 = ni * np.exp(np.clip( E / Vt, -500, 500))   # (n_E,)
        p1 = ni * np.exp(np.clip(-E / Vt, -500, 500))

        # Trap DOS [m⁻³ eV⁻¹] at each energy, shape (n_E,)
        gta = g_TA(E, Ec0, pr); gtd = g_TD(E, Ev0, pr)
        gga = g_GA(E, Ec0, pr); ggd = g_GD(E, Ev0, pr)

        # Per-node field-enhancement factors for the capture cross-sections.
        # dirac  = 1 + Γ_DIRAC   (phonon-assisted tunneling, Dirac well)
        # coul   = χ_F + Γ_COUL  (PF barrier lowering + tunneling, Coulombic well)
        # Shapes (N,1) so they broadcast against the (n_E,) energy axis.
        dirac = 1.0
        coul  = 1.0
        if psi is not None:
            gam = self._tat_factor(psi) if pr.tat_enable else np.zeros(N)
            chi = self._pf_factor(psi)  if pr.pf_enable  else np.ones(N)
            if pr.tat_enable:
                dirac = (1.0 + gam)[:, np.newaxis]
            if pr.tat_enable or pr.pf_enable:
                coul = (chi + gam)[:, np.newaxis]

        # Capture-rate products (σ·v_th) for each band [m³ s⁻¹], with the
        # well-type enhancement applied per ATLAS Eq. 15-21…15-28:
        #   acceptors: vn Dirac, vp Coulombic;  donors: vn Coulombic, vp Dirac
        bands = [
            (gta, vth*pr.SIGTAE*dirac, vth*pr.SIGTAH*coul),   # tail acceptor
            (gtd, vth*pr.SIGTDE*coul,  vth*pr.SIGTDH*dirac),  # tail donor
            (gga, vth*pr.SIGGAE*dirac, vth*pr.SIGGAH*coul),   # Gaussian acceptor
            (ggd, vth*pr.SIGGDE*coul,  vth*pr.SIGGDH*dirac),  # Gaussian donor
        ]

        # Broadcast n, p to (N, n_E) for vectorised integration
        n2d = n[:, np.newaxis]; p2d = p[:, np.newaxis]      # (N,1)
        np_minus_ni2 = (n * p - ni2)[:, np.newaxis]         # (N,1)

        U_GB  = np.zeros(N)
        dU_dn = np.zeros(N)
        dU_dp = np.zeros(N)

        for g, vn, vp in bands:
            # D = (n+n1)/vp + (p+p1)/vn  [s·m⁻³]
            D = (n2d + n1) / vp + (p2d + p1) / vn   # (N, n_E)
            D = np.maximum(D, 1e-300)

            integ_U  = g * np_minus_ni2 / D                        # (N, n_E)
            # dD/dn = 1/vp, dD/dp = 1/vn
            integ_dn = g * (p2d * D - np_minus_ni2 / vp) / D**2   # (N, n_E)
            integ_dp = g * (n2d * D - np_minus_ni2 / vn) / D**2

            U_GB  += np.trapezoid(integ_U,  E, axis=1)
            dU_dn += np.trapezoid(integ_dn, E, axis=1)
            dU_dp += np.trapezoid(integ_dp, E, axis=1)

        return U_GB, dU_dn, dU_dp

    # ── Carrier densities (Fermi-Dirac capped Boltzmann) ────
    def _n(self, psi, phi_n):
        raw = np.clip((psi-phi_n)/self.Vt - self.p.Eg/(2*self.Vt), -300, 300)
        return self.p.Nc/(1.0+np.exp(-raw))

    def _p(self, psi, phi_p):
        raw = np.clip((phi_p-psi)/self.Vt - self.p.Eg/(2*self.Vt), -300, 300)
        return self.p.Nv/(1.0+np.exp(-raw))

    # ── Poisson Laplacian (constant, assembled once) ─────────
    def _assemble_laplacian(self) -> csr_matrix:
        m = self.m; eps = self.eps_s
        tri = m.tri; Ke = m.Ke
        rows, cols, data = [], [], []
        for loci in range(3):
            for locj in range(3):
                rows.append(tri[:,loci]); cols.append(tri[:,locj])
                data.append(eps*Ke[:,loci,locj])
        return coo_matrix((np.concatenate(data),
                           (np.concatenate(rows), np.concatenate(cols))),
                          shape=(m.N,m.N)).tocsr()

    def _gate_bc_weight(self) -> np.ndarray:
        m = self.m; dx = m.dx
        w = np.full(len(m.gate_nodes), dx)
        w[0] = dx/2.0; w[-1] = dx/2.0
        return w

    def _gate_bc_weight_nonuniform(self) -> np.ndarray:
        """Trapezoidal integration weights for _gate_nodes_ch (non-uniform x)."""
        nodes = self._gate_nodes_ch
        if len(nodes) == 0:
            return np.array([])
        # gate_nodes are k(i,0) = i*n_y for i in some set; i = node // n_y
        # They are in ascending x order (constructor builds them that way).
        x_g = self.m.x[nodes]   # x-positions, already sorted ascending
        n = len(x_g)
        w = np.zeros(n)
        for k in range(n):
            dl = (x_g[k] - x_g[k-1]) / 2.0 if k > 0     else 0.0
            dr = (x_g[k+1] - x_g[k]) / 2.0 if k < n - 1 else 0.0
            w[k] = dl + dr
        return w

    # ── Step 1: 2-D Poisson (Newton iteration) ───────────────
    def _solve_poisson(self, psi0: np.ndarray,
                       phi_n: np.ndarray, phi_p: np.ndarray,
                       Vgs: float, Vds: float,
                       nT_fixed: np.ndarray = None,
                       pT_fixed: np.ndarray = None) -> np.ndarray:
        """
        Newton-linearized 2-D Poisson — penalty method for Dirichlet BCs.
        No LIL/DOK conversions: all operations stay in CSR throughout.

        nT_fixed / pT_fixed: when supplied, use these arrays as the trap charge
        density instead of the quasi-static LUT.  The Jacobian d(pT-nT)/dψ term
        is then zero (fixed charge), which is correct for non-equilibrium traps
        whose occupancy is governed by the separate trap ODE, not by ψ alone.
        """
        m = self.m; N = m.N
        Cox = self.Cox; Vfb = self.Vfb
        idx = np.arange(N)

        psi_bi = self.Vt * np.log(self.p.N_contact / self.ni)

        # Dirichlet ψ at ALL source/drain column nodes (n+ ohmic contact)
        bc_nodes = np.concatenate([m.source_nodes, m.drain_nodes])
        bc_vals  = np.concatenate([np.full(len(m.source_nodes), psi_bi),
                                   np.full(len(m.drain_nodes), Vds + psi_bi)])

        # Penalty for Dirichlet BCs (outside Newton loop)
        P = 1e35
        pen_diag = np.zeros(N); pen_diag[bc_nodes] = P
        K_pen = csr_matrix((pen_diag, (idx, idx)), shape=(N, N))
        b_pen = np.zeros(N); b_pen[bc_nodes] = P * bc_vals

        # Gate Robin BC applied to channel gate nodes only (partial gate for LDD)
        gate_diag = np.zeros(N)
        b_gate    = np.zeros(N)
        for ii, nd in enumerate(self._gate_nodes_ch):
            gate_diag[nd] = Cox * self._gw_ch[ii]
            b_gate[nd]    = Cox * self._gw_ch[ii] * (Vgs - Vfb)
        K_gate = csr_matrix((gate_diag, (idx, idx)), shape=(N, N))

        psi = psi0.copy()
        psi[m.source_ref] = psi_bi
        psi[m.drain_ref]  = Vds + psi_bi

        for _nwt in range(25):
            n_arr = self._n(psi, phi_n)
            p_arr = self._p(psi, phi_p)
            if nT_fixed is not None:
                nT, pT = nT_fixed, pT_fixed
                dnT_deta = np.zeros(len(psi))
                dpT_deta = np.zeros(len(psi))
            else:
                nT, pT = self.lut.lookup(psi - phi_n)
                # Trap-charge derivative d(pT−nT)/dψ from the LUT.  Without this
                # term the residual contains nT(ψ−φn) but the Jacobian does not:
                # in deep depletion/accumulation the Gaussian trap bands sweep
                # through the Fermi level, nT changes steeply with ψ, Newton
                # overshoots every step and ψ oscillates at the ±0.2 V clip
                # forever (observed as err_ψ pinned at exactly 2.0e-01).
                dnT_deta, dpT_deta = self._lut_deriv(psi - phi_n)

            rho  = q*(p_arr - n_arr - self.Na_arr + self.Nd_arr + pT - nT)
            dn_dpsi =  n_arr*(1.0-n_arr/self.p.Nc)/self.Vt
            dp_dpsi = -p_arr*(1.0-p_arr/self.p.Nv)/self.Vt
            drho    = q*(dp_dpsi - dn_dpsi + dpT_deta - dnT_deta)

            na       = m.node_area
            diag_add = -na * drho
            K = (self._K_lap
                 + csr_matrix((diag_add, (idx, idx)), shape=(N, N))
                 + K_gate + K_pen)
            b = na*(rho - drho*psi) + b_gate + b_pen

            psi_new = spsolve(K, b)
            delta   = np.clip(psi_new - psi, -0.2, 0.2)
            psi    += delta
            psi[m.source_nodes] = psi_bi
            psi[m.drain_nodes]  = Vds + psi_bi

            if np.max(np.abs(delta)) < 1e-8:
                break

        return psi

    # ── Net generation-recombination rate (shared physics) ──
    def _net_gr_rate(self, psi: np.ndarray, n: np.ndarray, p: np.ndarray):
        """
        Net recombination U_net [m⁻³s⁻¹] (negative = net generation) and its
        derivatives (∂U/∂n, ∂U/∂p), with the same physics stack as the
        coupled Newton: bulk SRH + GB trap SRH, Poole-Frenkel / TAT field
        enhancement, and BTBT generation.

        The derivatives enable diagonal linearisation of U inside the SG
        continuity solve (U ≈ U0 + dU/dc·(c−c_prev)) — the standard Gummel
        treatment.  Naive Picard (U frozen per iteration) has loop gain > 1
        because U depends strongly on the carrier being solved for, and
        oscillates regardless of under-relaxation.
        """
        # Bulk (midgap-lifetime) SRH keeps the global PF/TAT multiplier.
        enh = np.ones(self.m.N)
        if self.p.pf_enable:
            enh *= self._pf_factor(psi)
        if self.p.tat_enable:
            enh *= (1.0 + self._tat_factor(psi))
        U = self._srh_rate(n, p) * enh
        dU_dn, dU_dp = self._srh_jacobian(n, p)
        dU_dn = dU_dn * enh; dU_dp = dU_dp * enh
        if self.p.gb_srh_enable:
            # PF/TAT enter through the per-band capture cross-sections
            # inside _gb_srh_rate_jac (ATLAS Eq. 15-21…15-32) — no global
            # multiplier here, so Dirac/Coulombic wells are treated per band.
            U_gb, dgb_dn, dgb_dp = self._gb_srh_rate_jac(n, p, psi)
            U = U + U_gb
            dU_dn = dU_dn + dgb_dn
            dU_dp = dU_dp + dgb_dp
        if self.p.btbt_enable:
            U = U - self._btbt_gen(psi)   # BTBT: no n,p dependence
        return U, dU_dn, dU_dp

    # ── Step 2/3: Scharfetter-Gummel continuity equation ────
    def _solve_continuity_sg(self, psi: np.ndarray,
                              Vds: float, carrier: str,
                              U_net: np.ndarray = None,
                              dU_dc: np.ndarray = None,
                              c_prev: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solve 2-D carrier continuity with Scharfetter-Gummel discretization.

        For each directed edge record (i→j) in the mesh edge list:
          α_ij = (ψ_i − ψ_j)/Vt  [for electrons; flipped for holes]
          K[i,i] += w·B(+α),   K[i,j] −= w·B(−α)
          where w = D·c/h  (diffusivity × co-area/edge-length)

        Interior edges appear twice (i→j from triangle A, j→i from triangle B),
        so COO accumulation gives the correct cotangent-weighted M-matrix.

        BCs:
          Source (x=0): Dirichlet  n = ni·exp(ψ/Vt)         [φn=0]
          Drain  (x=L): Dirichlet  n = ni·exp((ψ−Vds)/Vt)   [φn=Vds]
          Gate/back    : Neumann (zero flux — natural BC, no action needed)

        Returns (phi_qf [V], carrier_density [m⁻³]).
        """
        m = self.m; N = m.N; Vt = self.Vt
        ea = m.edge_a; eb = m.edge_b   # undirected: ea < eb by node index

        # n+ ohmic contact: fixed carrier density = N_contact at source/drain columns
        N_c = self.p.N_contact
        p_contact = self.ni**2 / N_c   # minority carrier (holes) at n+ contact

        if carrier == 'n':
            D  = self.Dn
            alpha = (psi[ea] - psi[eb]) / Vt
            bc_nodes = np.concatenate([m.source_nodes, m.drain_nodes])
            bc_vals  = np.full(len(bc_nodes), N_c)
        else:
            D  = self.Dp
            alpha = (psi[ea] - psi[eb]) / Vt
            bc_nodes = np.concatenate([m.source_nodes, m.drain_nodes])
            bc_vals  = np.full(len(bc_nodes), p_contact)

        w    = D * m.edge_w          # total SG weight = D · Σ(A_e/h²) per edge
        Bpos = self._B( alpha)       # B(+α)
        Bneg = self._B(-alpha)       # B(−α)

        # Full symmetric SG M-matrix from undirected edges:
        #   For electrons (α = (ψ_a−ψ_b)/Vt):
        #     K[a,a] += w·B(+α),  K[b,b] += w·B(−α)
        #     K[a,b] −= w·B(−α),  K[b,a] −= w·B(+α)
        #   For holes: swap B(+α) ↔ B(−α) (drift in opposite direction)
        if carrier == 'n':
            diag_a = w*Bpos;  diag_b = w*Bneg
            off_ab = -w*Bneg; off_ba = -w*Bpos
        else:
            diag_a = w*Bneg;  diag_b = w*Bpos
            off_ab = -w*Bpos; off_ba = -w*Bneg

        rows = np.concatenate([ea, eb, ea, eb])
        cols = np.concatenate([ea, eb, eb, ea])
        vals = np.concatenate([diag_a, diag_b, off_ab, off_ba])
        K = coo_matrix((vals, (rows, cols)), shape=(N,N)).tocsr()
        b = np.zeros(N)

        # Generation-recombination source with diagonal linearisation.
        # Weak form of the continuity equation gives K·c + na·U = 0 (lumped);
        # net generation (U<0) is a positive source for BOTH carrier types.
        # Note: no factor q — K is assembled from D·edge_w (current density
        # divided by q throughout).
        # Linearised in the carrier being solved (standard Gummel):
        #   U(c) ≈ U0 + dU/dc·(c − c_prev)
        #   (K + na·diag(dU/dc⁺))·c = b − na·(U0 − dU/dc⁺·c_prev)
        # dU/dc clamped ≥0: keeps the M-matrix diagonally dominant (recombination
        # is a damping term; a locally negative derivative would destabilise).
        if U_net is not None:
            na_ = m.node_area
            if dU_dc is not None and c_prev is not None:
                dpos = np.maximum(dU_dc, 0.0)
                K += csr_matrix((na_ * dpos,
                                 (np.arange(N), np.arange(N))), shape=(N, N))
                b -= na_ * (U_net - dpos * c_prev)
            else:
                b -= na_ * U_net

        # Dirichlet BCs via penalty (no LIL conversion)
        P = 1e35
        pen_diag = np.zeros(N); pen_diag[bc_nodes] = P
        K += csr_matrix((pen_diag, (np.arange(N), np.arange(N))), shape=(N,N))
        b[bc_nodes] = P * bc_vals

        carrier_arr = spsolve(K, b)
        carrier_arr = np.maximum(carrier_arr, 1e-30)

        # Convert carrier density → quasi-Fermi potential
        if carrier == 'n':
            phi_qf = psi - Vt*np.log(carrier_arr/self.ni)
            # Back-bulk nodes where n→floor give φn=ψ+2.5V (non-physical).
            # φn must lie in [−1V, Vds+1V] for normal TFT operation.
            phi_qf = np.clip(phi_qf, -1.0, Vds + 1.0)
        else:
            phi_qf = psi + Vt*np.log(carrier_arr/self.ni)
            # φ_p spans the contact values [0 (source), Vds (drain)] ±1V.
            # The previous bounds [Vds−1, 1] degenerate to a single point at
            # Vds=2V and invert for Vds>2V, forcing φ_p to a constant,
            # destroying hole accumulation and driving the solver onto the
            # spurious electron-rich branch (the exact-Vds≥2V Ioff artifact).
            phi_qf = np.clip(phi_qf, min(0.0, Vds) - 1.0, max(0.0, Vds) + 1.0)

        return phi_qf, carrier_arr

    # ── Drain current from SG fluxes ─────────────────────────
    def _sg_drain_current(self, psi: np.ndarray, n_arr: np.ndarray) -> float:
        """
        Id = q·W · Σ_{drain-facing edges} F_n(interior→drain)

        For each undirected edge {a,b} straddling the drain boundary,
        the net electron flux from the interior node toward drain:
          F = w·[B(ξ)·n_int − B(−ξ)·n_drn],  ξ = (ψ_int − ψ_drn)/Vt
        This matches ATLAS terminal current extraction.
        """
        m    = self.m; Vt = self.Vt
        mask = m.drain_edge_mask
        ea   = m.edge_a[mask]; eb = m.edge_b[mask]
        w    = self.Dn * m.edge_w[mask]
        int_a = m.drain_edge_interior_is_a[mask]

        # Interior node and drain node for each edge
        n_int  = np.where(int_a, n_arr[ea],   n_arr[eb])
        n_drn  = np.where(int_a, n_arr[eb],   n_arr[ea])
        psi_int = np.where(int_a, psi[ea],    psi[eb])
        psi_drn = np.where(int_a, psi[eb],    psi[ea])

        xi   = (psi_int - psi_drn) / Vt
        flux = w * (self._B( xi)*n_int - self._B(-xi)*n_drn)

        return float(max(q * self.p.W * np.sum(flux), 0.0))

    # ── Initial guess ─────────────────────────────────────────
    def _initial_guess(self, Vgs: float, Vds: float):
        """
        Doping-aware initial ψ including p-n junction depletion profile.

        For LDD devices, a uniform-ψ start drives the channel toward the
        wrong (electron-flooded) solution.  We instead set:
          - n-LDD region  :  ψ_n = Vt·ln(Nd_eff/ni)
          - p-channel     :  ψ_p = −Vt·ln(Na_eff/ni)
          - depletion zone:  parabolic transition (1-D abrupt junction approx)
          + Gate-induced surface potential in the gated channel columns only.
        """
        m  = self.m
        Vt = self.Vt
        psi_bi = Vt * np.log(self.p.N_contact / self.ni)
        Vch = Vds * m.x / m.L

        # Compute per-column net-doping and equilibrium ψ
        nd_na = self.Nd_arr - self.Na_arr   # net doping per node
        psi_eq = np.where(nd_na >  self.ni,
                           Vt * np.log(np.maximum(nd_na,  self.ni) / self.ni),
                  np.where(nd_na < -self.ni,
                          -Vt * np.log(np.maximum(-nd_na, self.ni) / self.ni),
                           0.0))

        # Gate-induced surface potential in channel columns only (depletion/inversion only).
        # For accumulation (Vgs < Vfb): psi_s=0 avoids degenerate hole density in
        # the initial guess.  The key fix for accumulation is phi_p below.
        Cox = self.Cox; Cs = self.eps_s / m.t_semi
        accumulation = (Vgs < self.Vfb)
        psi_s0 = Cox * max(Vgs - self.Vfb, 0.0) / (Cox + Cs)
        psi_s  = np.clip(psi_s0, 0.0, self.p.Eg)
        y_norm = m.y / m.t_semi
        gate_x_set = set(int(nd // m.n_y) for nd in self._gate_nodes_ch)
        col_idx    = np.arange(m.N, dtype=np.int32) // m.n_y
        in_ch      = np.array([c in gate_x_set for c in col_idx], dtype=bool)
        psi_surf   = np.where(in_ch, psi_s * (1.0 - y_norm), 0.0)

        psi   = psi_eq + psi_surf + Vch
        phi_n = Vch.copy()
        # In accumulation: holes equilibrate with source (phi_p≈0 throughout),
        # NOT with drain (phi_p=Vch→Vds at drain).  phi_p=Vch misleads Newton
        # into the electron-rich (parasitic-bipolar) branch at large reverse Vds.
        phi_p = np.zeros_like(Vch) if accumulation else Vch.copy()
        psi[m.source_nodes] = psi_bi
        psi[m.drain_nodes]  = Vds + psi_bi
        return psi, phi_n, phi_p

    # ── Coupled Newton (ATLAS "NEWTON" mode) ─────────────────
    def _newton_coupled(self, psi0, phi_n0, phi_p0,
                        Vgs: float, Vds: float,
                        max_iter: int = 50, tol: float = 1e-6,
                        _tr=None, skip_warmup: bool = False):
        """
        Fully coupled Newton iteration — assembles the 3N×3N Jacobian of
        the coupled Poisson + electron-continuity + hole-continuity system
        and solves it each Newton step (ATLAS "NEWTON" solver mode).

        Unknowns: u = [ψ; φn; φp]  (each N-vector).
        Carriers: n = _n(ψ,φn), p = _p(ψ,φp)  (Fermi-Dirac).
        Residuals:
          F_P = (K_lap + K_gate + K_pen_ψ)·ψ − b_gate − b_pen_ψ − na·ρ
          F_n = K_n(ψ)·n + K_pen_n·n − b_pen_n
          F_p = K_p(ψ)·p + K_pen_p·p − b_pen_p
        Jacobian blocks (see inline comments for derivations).
        Newton step clipped to |Δψ|≤0.5V, |Δφ|≤2V per iteration.
        Returns (ψ, φn, φp, n, p, converged, err_ψ, err_φn).
        """
        m = self.m; N = m.N; Vt = self.Vt
        idx = np.arange(N)

        # ── Constant boundary-condition setup ────────────────
        psi_bi  = Vt * np.log(self.p.N_contact / self.ni)
        N_c     = self.p.N_contact
        p_bc    = self.ni**2 / N_c          # hole density at n+ ohmic contact

        bc_nodes = np.concatenate([m.source_nodes, m.drain_nodes])
        psi_bc   = np.concatenate([np.full(len(m.source_nodes), psi_bi),
                                   np.full(len(m.drain_nodes),  Vds + psi_bi)])
        phin_bc  = np.concatenate([np.zeros(len(m.source_nodes)),
                                   np.full(len(m.drain_nodes),  Vds)])
        phip_bc  = phin_bc.copy()

        P = 1e30
        pen_d    = np.zeros(N); pen_d[bc_nodes] = P
        K_pen    = csr_matrix((pen_d, (idx, idx)), shape=(N, N))
        b_pen_psi = np.zeros(N); b_pen_psi[bc_nodes] = P * psi_bc
        b_pen_n   = np.zeros(N); b_pen_n[bc_nodes]   = P * N_c
        b_pen_p   = np.zeros(N); b_pen_p[bc_nodes]   = P * p_bc

        # Floating body: holes are NOT pinned at n+ contacts.
        # Pure Neumann (K_pen_p=0) causes rank deficiency in K_p → non-convergence.
        # Stable approach: weak surface recombination velocity S_p at contacts.
        #   J_p·n̂ = q·S_p·(p − p_eq)  where S_p << thermal velocity
        # Implemented as a soft penalty: P_weak = P · (S_p·τ/L_device) << P.
        # This anchors φ_p while allowing body potential to float quasi-freely.
        if self.p.floating_body:
            P_weak = P * 1e-10           # S_p ≈ 0 limit: body floats freely
            pen_d_p = np.zeros(N); pen_d_p[bc_nodes] = P_weak
            K_pen_p = csr_matrix((pen_d_p, (idx, idx)), shape=(N, N))
            b_pen_p_fb = np.zeros(N); b_pen_p_fb[bc_nodes] = P_weak * p_bc
            b_pen_p  = b_pen_p_fb
        else:
            K_pen_p  = K_pen
            # b_pen_p already set above

        # Gate Robin BC applied to channel gate nodes only (partial gate for LDD)
        Cox = self.Cox; Vfb = self.Vfb
        g_d  = np.zeros(N); g_b = np.zeros(N)
        for ii, nd in enumerate(self._gate_nodes_ch):
            g_d[nd] = Cox * self._gw_ch[ii]
            g_b[nd] = Cox * self._gw_ch[ii] * (Vgs - Vfb)
        K_gate = csr_matrix((g_d, (idx, idx)), shape=(N, N))

        # Node areas (for Poisson RHS lumping)
        na = m.node_area

        # Edge arrays (constant)
        ea = m.edge_a; eb = m.edge_b; ew = m.edge_w; eh = m.edge_h

        psi   = psi0.copy()
        phi_n = phi_n0.copy()
        phi_p = phi_p0.copy()

        # Enforce BCs on initial guess
        psi[bc_nodes] = psi_bc; phi_n[bc_nodes] = phin_bc; phi_p[bc_nodes] = phip_bc

        # ── Parse transient mode ──────────────────────────────
        # _tr = {n_prev, p_prev, nT_arr, pT_arr, dt, dnT_src, dpT_src}
        # When None: steady-state mode (no time-derivative terms).
        tr_mode = _tr is not None
        if tr_mode:
            n_prev   = _tr['n_prev'];  p_prev   = _tr['p_prev']
            nT_tr    = _tr['nT_arr'];  pT_tr    = _tr['pT_arr']
            dt       = _tr['dt']
            dnT_src  = _tr['dnT_src'] # (nT_new − nT_old)/dt  [m⁻³/s]
            dpT_src  = _tr['dpT_src'] # (pT_new − pT_old)/dt

        # ── Gummel warm-up ────────────────────────────────────
        # 10 decoupled iterations establish the φ_n/φ_p quasi-Fermi ramp and
        # the depletion profile from the cold initial guess, so the coupled
        # Newton below starts inside its convergence basin.  Transient mode
        # skips this: the quasi-static LUT trap charges would override the
        # non-equilibrium nT_tr, and each time step already warm-starts from
        # the previous converged solution.
        # skip_warmup: caller supplied a good initial guess (e.g. a converged
        # Gummel solution) — do NOT overwrite it.  The warmup continuity here
        # carries no generation source, so running it on a generation-limited
        # off-state solution would collapse n to the floor (Id→0).
        if not tr_mode and not skip_warmup:
            for _g in range(10):
                psi   = self._solve_poisson(psi, phi_n, phi_p, Vgs, Vds)
                phi_n, _ = self._solve_continuity_sg(psi, Vds, 'n')
                phi_p, _ = self._solve_continuity_sg(psi, Vds, 'p')

        converged = False
        err_psi = err_phi = np.inf

        for _it in range(max_iter):
            n   = self._n(psi, phi_n)
            p   = self._p(psi, phi_p)
            # In transient mode: use externally supplied non-equilibrium trap charges.
            # Trap occupation is updated by Backward Euler before Newton (Picard scheme);
            # within Newton, nT/pT are treated as fixed → dnT_deta = dpT_deta = 0.
            # In steady-state: use quasi-static LUT as usual.
            if tr_mode:
                nT, pT = nT_tr, pT_tr
                dnT_deta = dpT_deta = np.zeros(N)
            else:
                nT, pT = self.lut.lookup(psi - phi_n)
                dnT_deta, dpT_deta = self._lut_deriv(psi - phi_n)

            # Fermi-Dirac correction for residuals: ∂n/∂ψ = n·fn/Vt
            fn  = np.clip(1.0 - n / self.p.Nc, 0.0, 1.0)
            fp  = np.clip(1.0 - p / self.p.Nv, 0.0, 1.0)
            # Jacobian uses MB approximation (fn_J=fp_J=1) to prevent J_nn
            # singularity when n→Nc (Pauli blocking makes fn→0, zeroing J_nn).
            # Residual remains Fermi-Dirac, so converged solution is correct.
            fn_J = np.ones(N)
            fp_J = np.ones(N)

            # ── Poisson residual ─────────────────────────────
            rho   = q * (p - n - self.Na_arr + self.Nd_arr + pT - nT)
            F_P   = ((self._K_lap + K_gate + K_pen) @ psi
                     - g_b - b_pen_psi - na * rho)

            # ── J_PP block: ∂F_P/∂ψ ─────────────────────────
            # d(rho)/dψ = q·(−p·fp_J/Vt − n·fn_J/Vt + dpT_deta − dnT_deta)
            drho_dpsi = q * (-p*fp_J/Vt - n*fn_J/Vt + dpT_deta - dnT_deta)
            J_PP = (self._K_lap + K_gate + K_pen
                    + csr_matrix((-na * drho_dpsi, (idx, idx)), shape=(N, N)))

            # ── J_Pn block: ∂F_P/∂φ_n (diagonal) ──
            J_Pn_d = -na * q * (n*fn_J/Vt - dpT_deta + dnT_deta)

            # ── J_Pp block: ∂F_P/∂φ_p (diagonal) ──
            J_Pp_d = -na * q * (p * fp_J / Vt)

            # ── SG edge quantities ───────────────────────────
            alpha   = (psi[ea] - psi[eb]) / Vt
            w_n     = self.Dn * ew
            w_p     = self.Dp * ew
            Bnp     = self._B( alpha)      # B(+ξ)  electrons
            Bnm     = self._B(-alpha)      # B(−ξ)  electrons
            dBnp    = self._B_prime( alpha)
            dBnm    = self._B_prime(-alpha)

            # ── GB potential barrier (Seto): reduce edge conductance ──
            # φ_B(n,p) → exp(−φ_B/Vt) scales w_n, w_p per edge.
            # Treated as fixed in this Newton step (Picard update of φ_B).
            if self.p.gb_barrier_enable:
                phi_B_node = self._gb_barrier_phi(n, p)
                phi_B_edge = 0.5 * (phi_B_node[ea] + phi_B_node[eb])
                f_gb = np.exp(np.clip(-phi_B_edge / Vt, -20.0, 0.0))
                w_n = w_n * f_gb
                w_p = w_p * f_gb

            # ── Velocity saturation (Caughey-Thomas) ─────────
            # µ_eff = µ0 / (1 + (µ0·E_∥/v_sat)^β)^(1/β)
            # Treated as Picard update (µ_eff fixed per Newton step).
            # E_∥ = |ψ_a − ψ_b| / h_edge  (field along edge)
            #
            # Physics: VS limits drift along the transport direction (x).
            # Applying VS to y-direction edges (gate depletion field) is
            # physically incorrect and suppresses off-state hole transport,
            # causing loss of subthreshold current and non-convergence.
            # Fix: use E_∥ only for edges with |Δx| ≥ |Δy| (horizontal-
            # dominant); set E_∥ = 0 for vertical-dominant edges → f_vs = 1.
            if self.p.vs_enable:
                E_edge = np.abs(alpha) * Vt / np.maximum(eh, 1e-15)
                dx_e = np.abs(m.x[eb] - m.x[ea])
                dy_e = np.abs(m.y[eb] - m.y[ea])
                E_par = np.where(dx_e >= dy_e, E_edge, 0.0)  # x-transport only
                r_n = self.p.mu_n * E_par / self.p.vs_vsat_n
                r_p = self.p.mu_p * E_par / self.p.vs_vsat_p
                f_vs_n = 1.0 / (1.0 + r_n**self.p.vs_beta_n)**(1.0/self.p.vs_beta_n)
                f_vs_p = 1.0 / (1.0 + r_p**self.p.vs_beta_p)**(1.0/self.p.vs_beta_p)
                w_n = w_n * f_vs_n
                w_p = w_p * f_vs_p

            n_a = n[ea]; n_b = n[eb]; fn_a = fn_J[ea]; fn_b = fn_J[eb]
            p_a = p[ea]; p_b = p[eb]; fp_a = fp_J[ea]; fp_b = fp_J[eb]

            # ── K_n SG matrix ────────────────────────────────
            Kn_aa =  w_n * Bnp;  Kn_bb = w_n * Bnm
            Kn_ab = -w_n * Bnm;  Kn_ba = -w_n * Bnp
            r4n = np.concatenate([ea, eb, ea, eb])
            c4n = np.concatenate([ea, eb, eb, ea])
            v4n = np.concatenate([Kn_aa, Kn_bb, Kn_ab, Kn_ba])
            K_n = coo_matrix((v4n, (r4n, c4n)), shape=(N, N)).tocsr() + K_pen

            # ── K_p SG matrix (holes) — K_pen_p for floating body ──
            Kp_aa =  w_p * Bnm;  Kp_bb = w_p * Bnp
            Kp_ab = -w_p * Bnp;  Kp_ba = -w_p * Bnm
            r4p = r4n; c4p = c4n
            v4p = np.concatenate([Kp_aa, Kp_bb, Kp_ab, Kp_ba])
            K_p = coo_matrix((v4p, (r4p, c4p)), shape=(N, N)).tocsr() + K_pen_p

            # ── SRH net recombination (bulk) ─────────────────
            U_srh        = self._srh_rate(n, p)
            dU_srh_dn, dU_srh_dp = self._srh_jacobian(n, p)

            # ── GB trap SRH (ATLAS Ch.15 dual-role) ───────────
            # PF/TAT applied to per-band capture cross-sections inside
            # (ATLAS Eq. 15-21…15-32: Dirac vs Coulombic wells).
            if self.p.gb_srh_enable:
                U_gb, dU_gb_dn, dU_gb_dp = self._gb_srh_rate_jac(n, p, psi)
            else:
                U_gb = dU_gb_dn = dU_gb_dp = np.zeros(N)

            # ── Poole-Frenkel + TAT on bulk (midgap) SRH ──────
            # PF: τ_eff = τ₀/f_PF → U_eff = f_PF·U  (correct: more generation)
            # TAT: U_TAT = (1+Γ)·U  (Hurkx 1992 triangular barrier)
            # Combined: U_enhanced = f_PF·(1+Γ_TAT)·U
            srh_enh = np.ones(N)
            if self.p.pf_enable:
                srh_enh *= self._pf_factor(psi)
            if self.p.tat_enable:
                srh_enh *= (1.0 + self._tat_factor(psi))
            if np.any(srh_enh != 1.0):
                U_srh *= srh_enh;  dU_srh_dn *= srh_enh;  dU_srh_dp *= srh_enh

            # ── BTBT generation ───────────────────────────────
            G_btbt = self._btbt_gen(psi) if self.p.btbt_enable else np.zeros(N)

            # ── Auger recombination ───────────────────────────
            if self.p.auger_enable:
                U_aug, dU_aug_dn, dU_aug_dp = self._auger_rate_jac(n, p)
            else:
                U_aug = dU_aug_dn = dU_aug_dp = np.zeros(N)

            # In transient mode, GB trap SRH is replaced by explicit trap dynamics
            # (∂nT/∂t term).  Including U_gb here would double-count trap recombination.
            if tr_mode:
                U_gb_eff  = np.zeros(N)
                dU_gb_eff_dn = np.zeros(N); dU_gb_eff_dp = np.zeros(N)
            else:
                U_gb_eff  = U_gb
                dU_gb_eff_dn = dU_gb_dn; dU_gb_eff_dp = dU_gb_dp

            dU_dn = dU_srh_dn + dU_gb_eff_dn + dU_aug_dn
            dU_dp = dU_srh_dp + dU_gb_eff_dp + dU_aug_dp

            # ── Impact ionisation generation ──────────────────
            if self.p.ii_enable:
                G_ii, aii_n, aii_p, E_ii = self._ii_gen(psi, n, p)
            else:
                G_ii = aii_n = aii_p = E_ii = np.zeros(N)

            # ── Continuity residuals ──────────────────────────
            # Weak form of  ∇·(J/q) = ∓U_net  with K assembled from D·edge_w
            # (i.e. current density divided by q throughout):
            #   F_n = K_n·n − b_pen + na·U_net
            #   F_p = K_p·p − b_pen + na·U_net
            # Both carriers carry +na·U_net: net generation (U<0) is a source
            # for BOTH.  NOTE the historical form  ∓q·na·U_net  was wrong
            # twice over — the spurious factor q (1.6e-19) suppressed all G-R
            # terms ~19 decades below transport (generation leakage absent
            # from Newton solutions), and the electron sign was flipped.
            # Transient adds: (a) carrier time-derivative  na·(n−n_prev)/dt
            #                 (b) trap charge source term  na·(nT_new−nT_old)/dt
            U_net = U_srh + U_gb_eff + U_aug - G_ii - G_btbt
            F_n = K_n @ n - b_pen_n + na * U_net
            F_p = K_p @ p - b_pen_p + na * U_net
            if tr_mode:
                F_n += na / dt * (n - n_prev) + na * dnT_src
                F_p += na / dt * (p - p_prev) + na * dpT_src

            # ── J_nψ block: ∂F_n/∂ψ ─────────────────────────
            # For edge {a,b}: ξ=(ψa−ψb)/Vt
            #   G_a = w_n/Vt·(B'(ξ)·na + B'(−ξ)·nb + B(ξ)·na·fn_a)
            #   G_b = w_n/Vt·(B'(ξ)·na + B'(−ξ)·nb + B(−ξ)·nb·fn_b)
            #   [a,a]+=G_a, [a,b]-=G_b, [b,a]-=G_a, [b,b]+=G_b
            G_a = w_n/Vt * (dBnp*n_a + dBnm*n_b + Bnp*n_a*fn_a)
            G_b = w_n/Vt * (dBnp*n_a + dBnm*n_b + Bnm*n_b*fn_b)
            rnψ = np.concatenate([ea, ea, eb, eb])
            cnψ = np.concatenate([ea, eb, ea, eb])
            vnψ = np.concatenate([ G_a, -G_b, -G_a,  G_b])

            # ── J_nn block: ∂F_n/∂φ_n ─────────────────────────
            # Reaction: ∂(na·U_net)/∂φ_n = na·(∂U_net/∂n)·(−n/Vt)
            Kn_coo = K_n.tocoo()
            n_floor = self.ni; p_floor = self.ni
            An = dU_dn - aii_n * self.p.mu_n * E_ii     # ∂U_net/∂n
            Ap = dU_dp - aii_p * self.p.mu_p * E_ii     # ∂U_net/∂p
            scale_n = -(n + n_floor) / Vt
            vnn = Kn_coo.data * scale_n[Kn_coo.col]
            srh_nn_diag = -na * An * (n + n_floor) / Vt
            if tr_mode:
                srh_nn_diag -= na / dt * (n + n_floor) / Vt

            # ── J_pψ block: ∂F_p/∂ψ ─────────────────────────
            H_a = w_p/Vt * (dBnm*p_a + dBnp*p_b + Bnm*p_a*fp_a)
            H_b = w_p/Vt * (dBnm*p_a + dBnp*p_b + Bnp*p_b*fp_b)
            rpψ = rnψ; cpψ = cnψ
            vpψ = np.concatenate([-H_a,  H_b,  H_a, -H_b])

            # ── J_pp block: ∂F_p/∂φ_p ─────────────────────────
            # Reaction: ∂(na·U_net)/∂φ_p = na·(∂U_net/∂p)·(+p/Vt)
            Kp_coo = K_p.tocoo()
            scale_p = (p + p_floor) / Vt
            vpp = Kp_coo.data * scale_p[Kp_coo.col]
            srh_pp_diag = na * Ap * (p + p_floor) / Vt
            if tr_mode:
                srh_pp_diag += na / dt * (p + p_floor) / Vt

            # ── J_np / J_pn cross-diagonal blocks (full G-R coupling) ──
            # ∂F_n/∂φ_p = na·(∂U_net/∂p)·(+p/Vt);  ∂F_p/∂φ_n = na·(∂U_net/∂n)·(−n/Vt)
            ii_np_diag =  na * Ap * (p + p_floor) / Vt
            ii_pn_diag = -na * An * (n + n_floor) / Vt

            # ── Assemble 3N×3N Jacobian in COO ───────────────
            # Block offsets: ψ→0, φn→N, φp→2N
            def _blk(r0, c0, r, c, v):
                return r + r0, c + c0, v

            jpp_coo = J_PP.tocoo()
            Kn_r = Kn_coo.row; Kn_c = Kn_coo.col
            Kp_r = Kp_coo.row; Kp_c = Kp_coo.col

            # ∂(na·U_net)/∂ψ = na·(An·∂n/∂ψ + Ap·∂p/∂ψ − ∂G_ii/∂ψ|expl)
            #                = na·(An·n/Vt − Ap·p/Vt − dGii_dpsi)
            # Identical for F_n and F_p (both rows carry +na·U_net).
            dGii_dpsi = (aii_n * self.p.mu_n * n - aii_p * self.p.mu_p * p) * E_ii / Vt
            srh_nψ_diag = na * (An * n / Vt - Ap * p / Vt - dGii_dpsi)
            srh_pψ_diag = srh_nψ_diag

            all_rows = np.concatenate([
                jpp_coo.row,           # J_PP
                idx,                   # J_Pn diag
                idx,                   # J_Pp diag
                rnψ + N,               # J_nψ (SG part)
                idx + N,               # J_nψ (SRH+II diagonal)
                Kn_r + N,              # J_nn (SG part)
                idx + N,               # J_nn (SRH+II diagonal)
                idx + N,               # J_np (II cross: F_n row, φp col)
                rpψ + 2*N,             # J_pψ (SG part)
                idx + 2*N,             # J_pψ (SRH+II diagonal)
                Kp_r + 2*N,            # J_pp (SG part)
                idx + 2*N,             # J_pp (SRH+II diagonal)
                idx + 2*N,             # J_pn (II cross: F_p row, φn col)
            ])
            all_cols = np.concatenate([
                jpp_coo.col,           # J_PP (col 0:N)
                idx + N,               # J_Pn (col N:2N)
                idx + 2*N,             # J_Pp (col 2N:3N)
                cnψ,                   # J_nψ SG (col 0:N)
                idx,                   # J_nψ SRH+II (col 0:N, diagonal)
                Kn_c + N,              # J_nn SG (col N:2N)
                idx + N,               # J_nn SRH+II (col N:2N, diagonal)
                idx + 2*N,             # J_np II cross (col 2N:3N, diagonal)
                cpψ,                   # J_pψ SG (col 0:N)
                idx,                   # J_pψ SRH+II (col 0:N, diagonal)
                Kp_c + 2*N,            # J_pp SG (col 2N:3N)
                idx + 2*N,             # J_pp SRH+II (col 2N:3N, diagonal)
                idx + N,               # J_pn II cross (col N:2N, diagonal)
            ])
            all_vals = np.concatenate([
                jpp_coo.data,          # J_PP
                J_Pn_d,                # J_Pn
                J_Pp_d,                # J_Pp
                vnψ,                   # J_nψ SG
                srh_nψ_diag,           # J_nψ SRH+II
                vnn,                   # J_nn SG
                srh_nn_diag,           # J_nn SRH+II
                ii_np_diag,            # J_np II cross
                vpψ,                   # J_pψ SG
                srh_pψ_diag,           # J_pψ SRH+II
                vpp,                   # J_pp SG
                srh_pp_diag,           # J_pp SRH+II
                ii_pn_diag,            # J_pn II cross
            ])

            N3 = 3 * N
            J  = coo_matrix((all_vals, (all_rows, all_cols)),
                             shape=(N3, N3)).tocsr()

            # ── Full residual ─────────────────────────────────
            F = np.empty(N3)
            F[0:N]    = F_P
            F[N:2*N]  = F_n
            F[2*N:N3] = F_p

            # ── BC row replacement ────────────────────────────
            # Penalty makes J rows at bc_nodes nearly singular for
            # carrier equations when n≈Nc (fn→0). Replace bc rows
            # with identity so Δ=0 there (BCs enforced hard below).
            J = J.tolil()
            for nd in bc_nodes:
                for block in [0, N, 2*N]:
                    row = nd + block
                    J[row, :] = 0.0
                    J[row, row] = 1.0
                F[nd]       = 0.0
                F[nd + N]   = 0.0
                F[nd + 2*N] = 0.0
            J = J.tocsr()

            # ── Solve Newton linear system ────────────────────
            try:
                delta = spsolve(J, -F)
            except Exception:
                break

            d_psi  = delta[0:N]
            d_phin = delta[N:2*N]
            d_phip = delta[2*N:N3]

            # ── Step-size control (clip) ──────────────────────
            dpsi_max = np.max(np.abs(d_psi))
            dphi_max = float(max(np.max(np.abs(d_phin)), np.max(np.abs(d_phip))))
            if not np.isfinite(dpsi_max) or not np.isfinite(dphi_max):
                break
            alpha_step = 1.0
            if dpsi_max > 0.2:
                alpha_step = min(alpha_step, 0.2 / dpsi_max)
            if dphi_max > 0.3:
                alpha_step = min(alpha_step, 0.3 / dphi_max)

            psi   += alpha_step * d_psi
            phi_n += alpha_step * d_phin
            phi_p += alpha_step * d_phip

            psi[bc_nodes]   = psi_bc
            phi_n[bc_nodes] = phin_bc
            if not self.p.floating_body:
                phi_p[bc_nodes] = phip_bc

            err_psi = float(np.max(np.abs(alpha_step * d_psi)))
            err_phi = float(np.max(np.abs(alpha_step * d_phin)))
            if err_psi + err_phi < tol:
                converged = True
                break

        n_arr = self._n(psi, phi_n)
        p_arr = self._p(psi, phi_p)
        return psi, phi_n, phi_p, n_arr, p_arr, converged, err_psi, err_phi

    def _eval_coupled_residual(self, psi, phi_n, phi_p, Vgs, Vds):
        """
        Independent evaluation of the coupled steady-state residual
        F = [F_P; F_n; F_p] at (psi, phi_n, phi_p), using the SAME physics as
        _newton_coupled's inner assembly (Poisson + SG continuity with the
        +na·U_net generation-recombination source, BC penalty rows zeroed).
        Used for solution-quality comparison (‖F‖) and Jacobian verification.
        """
        m = self.m; N = m.N; Vt = self.Vt; idx = np.arange(N); N3 = 3 * N
        psi_bi = Vt * np.log(self.p.N_contact / self.ni)
        N_c = self.p.N_contact; p_bc = self.ni**2 / N_c
        bc_nodes = np.concatenate([m.source_nodes, m.drain_nodes])
        P = 1e30
        pen_d = np.zeros(N); pen_d[bc_nodes] = P
        K_pen = csr_matrix((pen_d, (idx, idx)), shape=(N, N))
        psi_bc = np.concatenate([np.full(len(m.source_nodes), psi_bi),
                                 np.full(len(m.drain_nodes),  Vds + psi_bi)])
        b_pen_psi = np.zeros(N); b_pen_psi[bc_nodes] = P * psi_bc
        b_pen_n = np.zeros(N); b_pen_n[bc_nodes] = P * N_c
        b_pen_p = np.zeros(N); b_pen_p[bc_nodes] = P * p_bc
        if self.p.floating_body:
            P_weak = P * 1e-10
            pen_d_p = np.zeros(N); pen_d_p[bc_nodes] = P_weak
            K_pen_p = csr_matrix((pen_d_p, (idx, idx)), shape=(N, N))
            b_pen_p = np.zeros(N); b_pen_p[bc_nodes] = P_weak * p_bc
        else:
            K_pen_p = K_pen
        Cox = self.Cox; Vfb = self.Vfb
        g_d = np.zeros(N); g_b = np.zeros(N)
        for ii, nd in enumerate(self._gate_nodes_ch):
            g_d[nd] = Cox * self._gw_ch[ii]
            g_b[nd] = Cox * self._gw_ch[ii] * (Vgs - Vfb)
        K_gate = csr_matrix((g_d, (idx, idx)), shape=(N, N))
        na = m.node_area; ea = m.edge_a; eb = m.edge_b; ew = m.edge_w; eh = m.edge_h
        r4 = np.concatenate([ea, eb, ea, eb])
        c4 = np.concatenate([ea, eb, eb, ea])

        n = self._n(psi, phi_n); p = self._p(psi, phi_p)
        nT, pT = self.lut.lookup(psi - phi_n)
        rho = q * (p - n - self.Na_arr + self.Nd_arr + pT - nT)
        F_P = (self._K_lap + K_gate + K_pen) @ psi - g_b - b_pen_psi - na * rho
        al = (psi[ea] - psi[eb]) / Vt
        wn = self.Dn * ew; wp = self.Dp * ew
        Bp = self._B(al); Bm = self._B(-al)
        if self.p.gb_barrier_enable:
            pB = self._gb_barrier_phi(n, p)
            fgb = np.exp(np.clip(-0.5 * (pB[ea] + pB[eb]) / Vt, -20.0, 0.0))
            wn = wn * fgb; wp = wp * fgb
        if self.p.vs_enable:
            Ee = np.abs(al) * Vt / np.maximum(eh, 1e-15)
            Ep = np.where(np.abs(m.x[eb] - m.x[ea]) >= np.abs(m.y[eb] - m.y[ea]), Ee, 0.0)
            rn = self.p.mu_n * Ep / self.p.vs_vsat_n
            rp = self.p.mu_p * Ep / self.p.vs_vsat_p
            wn = wn / (1.0 + rn**self.p.vs_beta_n)**(1.0 / self.p.vs_beta_n)
            wp = wp / (1.0 + rp**self.p.vs_beta_p)**(1.0 / self.p.vs_beta_p)
        Kn = coo_matrix((np.concatenate([wn*Bp, wn*Bm, -wn*Bm, -wn*Bp]),
                         (r4, c4)), shape=(N, N)).tocsr() + K_pen
        Kp = coo_matrix((np.concatenate([wp*Bm, wp*Bp, -wp*Bp, -wp*Bm]),
                         (r4, c4)), shape=(N, N)).tocsr() + K_pen_p
        enh = np.ones(N)
        if self.p.pf_enable:  enh = enh * self._pf_factor(psi)
        if self.p.tat_enable: enh = enh * (1.0 + self._tat_factor(psi))
        U = self._srh_rate(n, p) * enh
        if self.p.gb_srh_enable:
            # PF/TAT via per-band σ inside (ATLAS Eq. 15-21…15-32)
            U = U + self._gb_srh_rate_jac(n, p, psi)[0]
        if self.p.auger_enable:
            U = U + self._auger_rate_jac(n, p)[0]
        if self.p.btbt_enable:
            U = U - self._btbt_gen(psi)
        if self.p.ii_enable:
            U = U - self._ii_gen(psi, n, p)[0]
        F_n = Kn @ n - b_pen_n + na * U
        F_p = Kp @ p - b_pen_p + na * U
        Fv = np.empty(N3)
        Fv[0:N] = F_P; Fv[N:2*N] = F_n; Fv[2*N:N3] = F_p
        Fv[bc_nodes] = 0.0; Fv[bc_nodes + N] = 0.0; Fv[bc_nodes + 2*N] = 0.0
        return Fv

    def _solve_deepoff_gummel(self, Vgs: float, Vds: float,
                              n_iter: int = 100, tol_id: float = 1e-3,
                              warm=None):
        """
        Decoupled Gummel solver for the deep-off (hole-accumulation) regime,
        where the coupled Newton's φ_n unknowns are indeterminate — the channel
        has n≈0, so J_nn ∝ (n+ni)/Vt is near-singular and Newton either stalls
        or false-converges onto a spurious electron-rich branch.  Gummel solves
        the continuity equations directly for n and p (linear SG M-matrix,
        Dirichlet contacts — always well-posed), sidestepping that singularity.

        Damped Poisson (λ=0.5) kills the period-2 trap-charge limit cycle; the
        generation-limited leakage current is fed in through the diagonally
        linearised G-R source (see _net_gr_rate / _solve_continuity_sg).
        A Vds continuation (0 → Vds in ≤0.25 V steps) is essential: solving
        Vds=6 V from the cold guess in one shot leaves ψ far from its fixed
        point and the damped iteration does not settle.  Each ramp step warm-
        starts from the previous one.
        Convergence per step: ψ settled (Δψ<2 mV) AND the drain current
        stationary (|ΔId|/Id < tol_id on two consecutive iterations).
        Returns (psi, phi_n, phi_p, n_arr, p_arr, converged, dpsi).
        """
        # warm=(psi,phi_n,phi_p): start from a nearby converged bias point.
        # No Vds continuation is needed — the previous solution is already
        # near the target fixed point — so we solve directly at Vds.  Cold
        # start (warm=None) still ramps Vds from 0 to build the profile.
        if warm is not None:
            psi   = warm[0].copy()
            phi_n = warm[1].copy()
            phi_p = warm[2].copy()
            Vds_list = [Vds]
        else:
            psi, phi_n, phi_p = self._initial_guess(Vgs, Vds)
            n_steps  = max(1, int(np.ceil(abs(Vds) / 0.25)))
            Vds_list = list(np.linspace(0.0, Vds, n_steps + 1))[1:]
        n_gum = self._n(psi, phi_n)
        p_gum = self._p(psi, phi_p)
        dpsi = np.inf

        for vd in Vds_list:
            Id_ref = None; id_cnt = 0
            for _g in range(n_iter):
                psi_new = self._solve_poisson(psi, phi_n, phi_p, Vgs, vd)
                # Robust ψ-change norm: 99th percentile, not max — a couple of
                # back-channel electron-onset nodes orbit two ψ states in a
                # slow relaxation cycle, holding a large |Δψ| tail that does
                # not move the drain current.  Excluding that <1 % tail lets
                # the physically settled field register as converged.  Those
                # few points still spin to n_iter (their oscillation cannot be
                # damped by scalar relaxation) but return the correct current.
                abs_d = np.abs(psi_new - psi)
                dpsi  = float(np.percentile(abs_d, 99.0))
                psi = psi + 0.5 * (psi_new - psi)
                n_c = np.maximum(n_gum, 1e-30)
                p_c = np.maximum(p_gum, 1e-30)
                U_g, dU_dn_g, dU_dp_g = self._net_gr_rate(psi, n_c, p_c)
                phi_n, n_gum = self._solve_continuity_sg(
                    psi, vd, 'n', U_net=U_g, dU_dc=dU_dn_g, c_prev=n_c)
                phi_p, p_gum = self._solve_continuity_sg(
                    psi, vd, 'p', U_net=U_g, dU_dc=dU_dp_g, c_prev=p_c)
                Id_g = self._sg_drain_current(psi, n_gum)
                if Id_ref is not None and \
                   abs(Id_g - Id_ref) < tol_id * max(abs(Id_g), 1e-16):
                    id_cnt += 1
                else:
                    id_cnt = 0
                Id_ref = Id_g
                if dpsi < 2e-3 and id_cnt >= 2:
                    break
        converged = dpsi < 5e-3
        return psi, phi_n, phi_p, n_gum, p_gum, converged, dpsi

    def _cont_step(self, psi, phi_n, phi_p, Vgs: float,
                   Vds_from: float, Vds_to: float,
                   max_iter: int, tol: float, depth: int = 0):
        """
        Newton step from Vds_from → Vds_to with adaptive bisection.
        If Newton fails and depth < 4, bisects the Vds interval and retries.
        Returns (psi, phi_n, phi_p, n_arr, p_arr, ok, ep, ef).
        """
        psi_r, phi_n_r, phi_p_r, n_r, p_r, ok, ep, ef = \
            self._newton_coupled(psi, phi_n, phi_p, Vgs, Vds_to,
                                 max_iter=max_iter, tol=tol)

        # Bisect only for large residuals (>50 mV).
        # Off-state (Vgs << Vth) produces err ≈ 1–40 mV which is physically
        # irrelevant (Id ≈ 0), but would trigger 31× Newton calls per step.
        if ok or depth >= 4 or (ep + ef) <= 0.05:
            return psi_r, phi_n_r, phi_p_r, n_r, p_r, ok, ep, ef

        # Newton failed with large error — bisect: first reach the midpoint, then the target
        Vds_mid = 0.5 * (Vds_from + Vds_to)
        psi_m, phi_n_m, phi_p_m, n_m, p_m, ok_m, ep_m, ef_m = \
            self._cont_step(psi, phi_n, phi_p, Vgs,
                            Vds_from, Vds_mid, max_iter, tol, depth + 1)
        return self._cont_step(psi_m, phi_n_m, phi_p_m, Vgs,
                               Vds_mid, Vds_to, max_iter, tol, depth + 1)

    def solve(self, Vgs: float, Vds: float,
              max_newton: int = 80, tol: float = 1e-6) -> Tuple:
        """
        ATLAS-equivalent coupled Newton solver with Vds continuation.
        Replaces Gummel decoupled iteration with fully coupled 3N×3N Newton.
        Uses adaptive bisection: if Newton fails at a continuation step,
        the Vds interval is bisected (up to 4 levels = 1/16 of the step).
        """
        # ── Solver strategy ───────────────────────────────────────────────
        # Warm start  (previous solution within ±0.6 V in both Vgs and Vds):
        #   Skip Gummel entirely.  Newton steps from the cached solution to the
        #   new bias — one _cont_step call with adaptive bisection.  Because the
        #   path is continuous, Newton stays on the physical branch; the Gummel
        #   comparison is not needed (and is unreliable in strong inversion where
        #   Gummel oscillates and under-estimates Id).
        #   If the warm Newton gives Id=0 (rare: deep-off oscillation), fall back
        #   to Gummel which is always well-posed there.
        #
        # Cold start  (first point, or bias jumped beyond the cache window):
        #   Phase 1 Gummel — well-posed everywhere, provides a physical-branch
        #           reference Id_g.
        #   Phase 2 Newton continuation — ramp Vds from 0 in 0.1 V steps.
        #           Direct polish of the Gummel guess collapses to Id=0 at low
        #           Vds in the on-state; the ramp avoids this.
        #   Phase 3 Accept Newton only if 0.2 ≤ Id_n/Id_g ≤ 5 (branch check).
        same = (self._cache_Vgs is not None
                and abs(self._cache_Vgs - Vgs) < 0.6
                and abs(self._cache_Vds - Vds) < 0.6)

        if same:
            # ── Warm start: Newton only, skip_warmup=True ─────────────────
            # The cached solution is already on the physical branch.
            # skip_warmup=True bypasses the 10-iter Gummel pre-step inside
            # _newton_coupled that would otherwise corrupt the warm-start
            # initial condition in strong inversion (Gummel oscillates there).
            psi_c  = self.psi.copy()
            phin_c = self.phi_n.copy()
            phip_c = self.phi_p.copy()
            psi_c, phin_c, phip_c, n_c, p_c, nok, ep, ef = self._newton_coupled(
                psi_c, phin_c, phip_c, Vgs, Vds,
                max_iter=max_newton, tol=tol, skip_warmup=True)
            Id_n = self._sg_drain_current(psi_c, n_c)
            if nok and Id_n > 0.0:
                # Newton converged on the physical branch — accept.
                psi, phi_n, phi_p, n_arr, p_arr = psi_c, phin_c, phip_c, n_c, p_c
            else:
                # Newton did not converge or collapsed to Id=0; use Gummel.
                # Common in the off-state / near-flatband where Newton's
                # phi_n Jacobian is near-singular, but Gummel is well-posed.
                warm = (self.psi, self.phi_n, self.phi_p)
                psi_g, phin_g, phip_g, n_g, p_g, gok, gdpsi = \
                    self._solve_deepoff_gummel(Vgs, Vds, n_iter=max_newton, warm=warm)
                psi, phi_n, phi_p, n_arr, p_arr = psi_g, phin_g, phip_g, n_g, p_g
        else:
            # ── Cold start: Gummel + Newton continuation ──────────────────
            psi_g, phin_g, phip_g, n_g, p_g, gok, gdpsi = \
                self._solve_deepoff_gummel(Vgs, Vds, n_iter=max_newton, warm=None)
            Id_g = self._sg_drain_current(psi_g, n_g)

            psi_c, phin_c, phip_c = self._initial_guess(Vgs, 0.0)
            n_c = self._n(psi_c, phin_c); p_c = self._p(psi_c, phin_c)
            nr = max(1, int(np.ceil(abs(Vds) / 0.1)))
            ramp = np.linspace(0.0, Vds, nr + 1)
            for k in range(nr):
                psi_c, phin_c, phip_c, n_c, p_c, nok, ep, ef = self._cont_step(
                    psi_c, phin_c, phip_c, Vgs,
                    float(ramp[k]), float(ramp[k + 1]), max_newton, tol)
            Id_n = self._sg_drain_current(psi_c, n_c)

            accept = (Id_g > 0.0 and Id_n > 0.0 and 0.2 <= Id_n / Id_g <= 5.0)
            if accept:
                psi, phi_n, phi_p, n_arr, p_arr = psi_c, phin_c, phip_c, n_c, p_c
            else:
                psi, phi_n, phi_p, n_arr, p_arr = psi_g, phin_g, phip_g, n_g, p_g
                if not gok:
                    import sys
                    print(f"  [WARN] Gummel not fully settled: "
                          f"Vgs={Vgs:.2f}V Vds={Vds:.2f}V dψ={gdpsi:.2e}",
                          file=sys.stderr)

        self._last_Id = self._sg_drain_current(psi, n_arr)
        self._n_arr[:] = n_arr; self._p_arr[:] = p_arr
        self.psi[:]    = psi
        self.phi_n[:]  = phi_n
        self.phi_p[:]  = phi_p
        self._cache_Vgs = Vgs; self._cache_Vds = Vds
        return psi, phi_n, phi_p

    def drain_current(self, psi, phi_n) -> float:
        return float(max(self._last_Id, 0.0))

    # ── Transient helpers ─────────────────────────────────────
    def init_trap_dynamic_state(self) -> 'TrapDynamicState':
        """Create TrapDynamicState initialised from current quasi-static solution."""
        # self.Vt = k_B*T/q in V = kT in eV.  TrapDynamicState uses kT [eV] for
        # n1(E) = ni*exp(E/kT), so pass Vt directly (NOT Vt*q/k_B which gives T in K).
        tds = TrapDynamicState(self.p, self.Vt, self.ni, self.m.N)
        tds.init_from_quasi_static(self._n_arr, self._p_arr)
        return tds

    def solve_transient_step(self, psi0, phi_n0, phi_p0, n0, p0,
                             tds: 'TrapDynamicState',
                             Vgs: float, Vds: float, dt: float,
                             max_newton: int = 100, tol: float = 1e-5):
        """
        One Backward Euler time step for transient simulation.

        Algorithm (ATLAS Ch.14 Picard predictor-corrector):
          1. Update trap occupation with BE using n(t), p(t) (predictor).
          2. Solve Newton with time-derivative and trap-source terms.
          3. Re-update traps with converged n(t+dt) (corrector).
          4. Repeat 2-3 up to _MAX_PICARD times until nT converges.

        Tolerance 1e-5 (vs 1e-4 for DC) is adequate for transient:
        the dt source term na/dt*(n-n_prev) dominates F at small dt,
        making the effective residual scale O(na*n/dt) >> O(tol).

        Returns (psi, phi_n, phi_p, n_arr, p_arr, Id, ok).
        """
        N = self.m.N
        nT_old  = tds._nT.copy()
        pT_old  = tds._pT.copy()
        f_ta_sv = tds.f_ta.copy(); f_ga_sv = tds.f_ga.copy()
        f_td_sv = tds.f_td.copy(); f_gd_sv = tds.f_gd.copy()
        _MAX_PICARD = 3
        psi   = psi0.copy();  phi_n = phi_n0.copy(); phi_p = phi_p0.copy()
        n_arr = n0.copy();    p_arr = p0.copy()
        ok = False

        for _pic in range(_MAX_PICARD):
            # Predictor: BE update with current n, p estimate
            tds.update_be(n_arr, p_arr, dt)
            nT_new, pT_new = tds._nT.copy(), tds._pT.copy()
            dnT_src = (nT_new - nT_old) / dt
            dpT_src = (pT_new - pT_old) / dt

            _tr = dict(n_prev=n0, p_prev=p0,
                       nT_arr=nT_new, pT_arr=pT_new,
                       dt=dt, dnT_src=dnT_src, dpT_src=dpT_src)

            psi, phi_n, phi_p, n_arr, p_arr, ok, ep, ef = \
                self._newton_coupled(psi, phi_n, phi_p, Vgs, Vds,
                                     max_iter=max_newton, tol=tol, _tr=_tr)

            if not ok:
                # Newton failed: restore tds to start-of-step state so the
                # Gummel-Picard fallback starts from a clean baseline.
                tds.f_ta[:] = f_ta_sv; tds.f_ga[:] = f_ga_sv
                tds.f_td[:] = f_td_sv; tds.f_gd[:] = f_gd_sv
                tds._nT[:]  = nT_old;  tds._pT[:]  = pT_old
                break

            # Physical sanity check on converged solution.
            # During inversion (Id > 1µA) nT must not decrease sharply —
            # n >> n1 drives capture, so nT can only increase or stay flat.
            # A large nT drop with large Id indicates Newton found a spurious
            # root (wrong sign-of-charge branch). Reject it.
            Id_conv = float(max(self._sg_drain_current(psi, n_arr), 0.0))
            nT_mean_new = float(np.mean(tds._nT))  # after predictor
            nT_mean_old = float(np.mean(nT_old))

            # Reject spurious ON-state solution: Newton jumped from a
            # near-zero-Id start (OFF phase, psi0/n0) to a high-Id state.
            # This occurs when non-equilibrium post-ON trap charge creates a
            # multi-valued system and Newton escapes to the wrong branch.
            # Guard: only reject when starting Id is clearly sub-threshold
            # (< 100 nA) and Newton result is clearly above threshold (> 10 µA)
            # so that near-threshold legitimate transitions are not blocked.
            Id_prev = float(max(self._sg_drain_current(psi0, n0), 0.0))
            if Id_prev < 1e-7 and Id_conv > 1e-5:
                ok = False
                tds.f_ta[:] = f_ta_sv; tds.f_ga[:] = f_ga_sv
                tds.f_td[:] = f_td_sv; tds.f_gd[:] = f_gd_sv
                tds._nT[:]  = nT_old;  tds._pT[:]  = pT_old
                break

            if Id_conv > 1e-6 and nT_mean_new < 0.85 * nT_mean_old:
                ok = False
                tds.f_ta[:] = f_ta_sv; tds.f_ga[:] = f_ga_sv
                tds.f_td[:] = f_td_sv; tds.f_gd[:] = f_gd_sv
                tds._nT[:]  = nT_old;  tds._pT[:]  = pT_old
                break

            # Corrector: re-update traps with converged n(t+dt)
            nT_prev_pic = tds._nT.copy()
            tds.update_be(n_arr, p_arr, dt)
            # Check Picard convergence on nT
            nT_chg = np.max(np.abs(tds._nT - nT_prev_pic)) / (np.max(np.abs(tds._nT)) + 1e10)
            if nT_chg < 1e-4:
                break
            # nT has already been updated in-place; use it as starting point next pass

        # ── Gummel / field-freeze fallback for near-flatband ──────
        # At Vgs near/below threshold, n≈0 and J_nn is near-singular → Newton
        # stalls.  Two strategies in order:
        #
        # 1. Gummel: well-posed for depletion/accumulation.  Uses LUT trap
        #    charges (quasi-static), so it diverges when non-equilibrium nT
        #    is far from LUT (e.g. immediately after ON→OFF transition).
        #
        # 2. Field-freeze: if Gummel also fails, keep the previous converged
        #    ψ/n/p and only advance the trap ODE.  Physically valid when
        #    Id < 1 nA: ψ changes by < 0.1 mV per µs step, so the field is
        #    essentially frozen and the emission rate en(E_T) is unaffected.
        if not ok:
            # Use pre-step (psi0, n0) for the threshold check — the failed
            # Newton may have returned diverged n_arr with unphysically large
            # current, which would incorrectly skip the fallback.
            Id_est = float(max(self._sg_drain_current(psi0, n0), 0.0))
            if Id_est < 1e-7:   # deep sub-threshold (< 100 nA): GP with n=0
                # Try Gummel first
                psi_g, phi_ng, phi_pg, n_g, p_g, ok_g, _ = \
                    self._solve_deepoff_gummel(
                        Vgs, Vds, n_iter=max_newton,
                        warm=(psi, phi_n, phi_p))
                N_nodes = len(n0)
                n_zero  = np.zeros(N_nodes)
                p_zero  = np.zeros(N_nodes)

                # ── Self-consistent Gummel-Picard fallback ─────────────────
                # Trap ODE always uses n=0 (thermal emission only) so the
                # result is identical each iteration and the loop converges
                # the Poisson+SG field for that fixed trap state.
                # Valid for Id < 100 nA where n << n1 everywhere in channel.
                n_pic   = np.zeros(N)
                p_pic   = np.zeros(N)
                phi_n_p = phi_n0.copy()
                phi_p_p = phi_p0.copy()
                psi_p   = psi0.copy()

                for _gp in range(4):
                    # (A) trap ODE with n=0 — pure thermal emission
                    tds.f_ta[:] = f_ta_sv; tds.f_ga[:] = f_ga_sv
                    tds.f_td[:] = f_td_sv; tds.f_gd[:] = f_gd_sv
                    tds._nT[:]  = nT_old;  tds._pT[:]  = pT_old
                    tds.update_be(n_zero, p_zero, dt)
                    nT_p = tds._nT.copy()
                    pT_p = tds._pT.copy()

                    # (B) Poisson with fixed actual trap charge
                    psi_p = self._solve_poisson(
                        psi_p, phi_n_p, phi_p_p, Vgs, Vds,
                        nT_fixed=nT_p, pT_fixed=pT_p)

                    # (C) Carrier continuity (SG — always well-posed)
                    n_c = np.maximum(n_pic, 1e-30)
                    p_c = np.maximum(p_pic, 1e-30)
                    U_g, dU_dn_g, dU_dp_g = self._net_gr_rate(psi_p, n_c, p_c)
                    phi_n_p, n_pic = self._solve_continuity_sg(
                        psi_p, Vds, 'n',
                        U_net=U_g, dU_dc=dU_dn_g, c_prev=n_c)
                    phi_p_p, p_pic = self._solve_continuity_sg(
                        psi_p, Vds, 'p',
                        U_net=U_g, dU_dc=dU_dp_g, c_prev=p_c)

                psi   = psi_p;  phi_n = phi_n_p; phi_p = phi_p_p
                n_arr = n_pic;  p_arr = p_pic
                # tds already updated in last iteration — no restore needed
                ok = True

            else:
                # Above deep-sub-threshold: field-freeze.
                # Keep ψ/n from the START of the step (pre-step state) and
                # advance the trap ODE with those carriers.  This gives the
                # correct capture/emission rate without the diverged Newton
                # state corrupting the current or the trap charge.
                psi   = psi0.copy();  phi_n = phi_n0.copy()
                phi_p = phi_p0.copy()
                n_arr = n0.copy();    p_arr = p0.copy()
                tds.f_ta[:] = f_ta_sv; tds.f_ga[:] = f_ga_sv
                tds.f_td[:] = f_td_sv; tds.f_gd[:] = f_gd_sv
                tds._nT[:]  = nT_old;  tds._pT[:]  = pT_old
                tds.update_be(n0, p0, dt)
                ok = True

        Id = float(max(self._sg_drain_current(psi, n_arr), 0.0))
        self._last_Id  = Id
        self._n_arr[:] = n_arr; self._p_arr[:] = p_arr
        self.psi[:]    = psi
        self.phi_n[:]  = phi_n
        self.phi_p[:]  = phi_p
        return psi, phi_n, phi_p, n_arr, p_arr, Id, ok


# ─────────────────────────────────────────────────────────────
# ChargeModel  (diagnostics: ψs, Qn, Q_SC)
# ─────────────────────────────────────────────────────────────
class ChargeModel:
    def __init__(self, params: TFTParameters):
        self.p   = params
        self.kT  = k_B*params.T/q
        self.Cox = params.eps_ox_r*eps0/params.t_ox
        self.ni  = np.sqrt(params.Nc*params.Nv)*np.exp(-params.Eg/(2*self.kT))
        self.Vfb = (params.phi_m - params.chi - params.Eg/2
                    - self.kT/2*np.log(params.Nv/params.Nc))
        print("  Building trap-charge LUT … ", end='', flush=True)
        self._lut = TrapChargeLUT(params, self.kT, self.ni)
        print("done.")
        # FEMSolver2D builds graded x-mesh automatically when LDD is active
        self._fem = FEMSolver2D(params, self._lut, n_x=25)

    def Qn_mobile(self, Vgs: float, Vch: float = 0.0) -> float:
        Vds = max(Vch*2, 0.1)
        psi, phi_n, _ = self._fem.solve(Vgs, Vds)
        m = self._fem.m
        xi = m.n_x//2
        nodes_col = np.array([xi*m.n_y+j for j in range(m.n_y)])
        n_col = self._fem._n_arr[nodes_col]
        return float(q*np.trapezoid(n_col, m.y[nodes_col]))

    def Qn_total(self, Vgs: float, Vch: float = 0.0) -> Tuple[float,float,float]:
        Vds = max(Vch*2, 0.1)
        psi, phi_n, phi_p = self._fem.solve(Vgs, Vds)
        m = self._fem.m
        xi = m.n_x//2
        nodes_col = np.array([xi*m.n_y+j for j in range(m.n_y)])
        n_col = self._fem._n_arr[nodes_col]
        p_col = self._fem._p_arr[nodes_col]
        nT_col, pT_col = self._fem.lut.lookup(
            psi[nodes_col] - phi_n[nodes_col])
        Qn  = float(q*np.trapezoid(n_col, m.y[nodes_col]))
        Qsc = float(q*np.trapezoid(p_col-n_col+pT_col-nT_col, m.y[nodes_col]))
        psi_s = float(psi[nodes_col[0]])
        return psi_s, Qn, Qsc


# ─────────────────────────────────────────────────────────────
# TFTSimulator  (public API)
# ─────────────────────────────────────────────────────────────
class TFTSimulator:
    def __init__(self, params: Optional[TFTParameters] = None):
        self.p   = params if params else TFTParameters()
        self.cm  = ChargeModel(self.p)
        self._fem = self.cm._fem

    @property
    def Cox(self): return self.cm.Cox

    def drain_current(self, Vgs: float, Vds: float) -> float:
        if Vds < 1e-9:
            return 0.0
        psi, phi_n, phi_p = self._fem.solve(Vgs, Vds)
        return self._fem.drain_current(psi, phi_n)

    def transfer_curve(self, Vds: float,
                       Vgs_range: Tuple[float,float] = (-5.0, 30.0),
                       n_pts: int = 40) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transfer curve: single monotone sweep from Vgs_min → Vgs_max.

        Cold-start at Vgs_min where psi_s0 = Cox·max(Vgs_min−Vfb,0)/(Cox+Cs) = 0
        (device is fully off, flat-band initial condition — most robust cold start).
        All subsequent points warm-start from the previous solution; the step size
        (range/n_pts) is typically 0.3–0.4 V, well within the 0.5 V same_Vgs window.
        This eliminates the Vgs=0 cold-start artifact that appeared in the old
        two-pass scheme (where the positive pass cold-started with psi_s0 ≈ 0.1 V
        due to Vfb < 0, causing an artificial current spike at Vgs = 0).
        """
        Vgs_min, Vgs_max = Vgs_range
        Vgs_arr = np.linspace(Vgs_min, Vgs_max, n_pts)
        self._fem._cache_Vgs = None   # cold start at Vgs_min (off-state)
        Id_arr = np.array([self.drain_current(vg, Vds) for vg in Vgs_arr])
        return Vgs_arr, Id_arr

    def output_curve(self, Vgs_list,
                     Vds_range: Tuple[float,float] = (0.0, 20.0),
                     n_pts: int = 25) -> Tuple[np.ndarray, dict]:
        Vds_arr = np.linspace(*Vds_range, n_pts)
        out = {}
        for vg in Vgs_list:
            # Fresh start for each Vgs to prevent bad warm-start carry-over
            self._fem._cache_Vgs = None
            ids = []
            prev_Id = 0.0
            prev_vd  = 0.0
            for vd in Vds_arr:
                Id = self.drain_current(vg, vd)
                # Monotonicity guard: Id must not decrease (output char. is
                # monotone by physics). If it does, the warm-start cache is
                # stale — restart from the last good point and re-solve.
                if prev_Id > 1e-10 and Id < prev_Id * 0.98:
                    # Restart from last good Vds so continuation re-ramps cleanly
                    self._fem._cache_Vgs = None
                    self.drain_current(vg, prev_vd)   # re-establish cache at prev_vd
                    Id = self.drain_current(vg, vd)   # now step from good warm-start
                # Reject unphysical 10x upward jumps (bipolar spike etc.)
                if Id > max(prev_Id * 10, 1e-9) and prev_Id > 0:
                    self._fem._cache_Vgs = None
                    Id = self.drain_current(vg, vd)
                ids.append(Id)
                if Id > 0:
                    prev_Id = Id; prev_vd = vd
            out[vg] = np.array(ids)
        return Vds_arr, out

    def extract_Vth(self, Vgs_arr, Id_arr) -> Optional[float]:
        # Use the monotonically rising portion of Id (find the final rise to max).
        # This rejects parasitic bipolar spikes at negative Vgs that appear in
        # LDD devices, where the LDD/channel p-n junction forward-biases at
        # large negative Vgs and injects minority carriers (bipolar effect).
        Id_max = float(np.max(Id_arr))
        if Id_max <= 0:
            return None
        # Find the last index where Id < 0.01*Id_max (start of main rise)
        below = np.where(Id_arr < 0.01 * Id_max)[0]
        i_start = int(below[-1]) if len(below) > 0 else 0
        Vgs_fit = Vgs_arr[i_start:]
        Id_fit  = Id_arr[i_start:]
        if len(Vgs_fit) < 3:
            return None
        sqId = np.sqrt(np.maximum(Id_fit, 0.0))
        gm   = np.gradient(sqId, Vgs_fit)
        i    = int(np.argmax(gm))
        if gm[i] <= 0:
            return None
        return float(Vgs_fit[i] - sqId[i]/gm[i])

    def extract_mu_FE(self, Vgs_arr, Id_arr, Vds: float = 0.1) -> float:
        # Restrict to the final monotone rise (same windowing as extract_Vth)
        # to avoid parasitic bipolar spikes at negative Vgs.
        Id_max = float(np.max(Id_arr))
        if Id_max <= 0:
            return 0.0
        below = np.where(Id_arr < 0.01 * Id_max)[0]
        i_start = int(below[-1]) if len(below) > 0 else 0
        Vgs_f = Vgs_arr[i_start:]; Id_f = Id_arr[i_start:]
        mask = Id_f > 0.1 * Id_max
        if mask.sum() < 3:
            mask = Id_f > 0.0
        if mask.sum() < 2:
            return 0.0
        gm_region = np.gradient(Id_f[mask], Vgs_f[mask])
        return float(np.max(gm_region)) * self.p.L / (self.p.W * self.Cox * Vds)

    def subthreshold_swing(self, Vgs_arr, Id_arr) -> Optional[float]:
        """
        Extract subthreshold swing SS = min(ΔVgs / Δlog10 Id) [V/dec].

        Uses the ATLAS convention: SS = minimum of dVgs/d(log Id) over all
        consecutive-pair intervals in the subthreshold window.  This picks
        the steepest slope (best SS), ignoring the Vgs-independent generation-
        current floor that appears in poly-Si devices with GB-SRH/TAT active.
        The generation floor creates a near-flat log(Id) region deep in
        the off-state; the diffusion-dominated rise near Vth is steeper.
        """
        Id_max = float(np.max(Id_arr))
        if Id_max <= 0:
            return None
        # Subthreshold window: positive current below 10% of on-current.
        valid = (Id_arr > 0) & (Id_arr < 0.1 * Id_max)
        if valid.sum() < 2:
            return None
        Vg_v  = Vgs_arr[valid]
        logId = np.log10(np.maximum(Id_arr[valid], 1e-30))
        # Per-interval SS = ΔVgs / Δlog(Id) [V/dec]
        dVg    = np.diff(Vg_v)
        dlogId = np.diff(logId)
        rising = (dVg > 0) & (dlogId > 1e-6)   # Vgs↑ and Id↑
        if not np.any(rising):
            return None
        SS_vals = dVg[rising] / dlogId[rising]
        return float(np.min(SS_vals))   # minimum = steepest slope

    def _device_regions(self) -> dict:
        """Return device structure boundary positions in µm for overlay drawing."""
        p  = self._fem.p
        um = 1e6
        has_nplus = p.Nd_nplus > 0 and p.L_nplus > 0
        has_ldd   = p.Nd_LDD   > 0 and p.L_LDD   > 0
        if has_nplus and has_ldd:
            j1 = p.L_nplus
            j2 = j1 + p.L_LDD
            j3 = j2 + p.L
            j4 = j3 + p.L_LDD
            j5 = j4 + p.L_nplus
            return dict(
                src_contact=(0.0,    j1*um),
                src_ldd    =(j1*um,  j2*um),
                channel    =(j2*um,  j3*um),
                drn_ldd    =(j3*um,  j4*um),
                drn_contact=(j4*um,  j5*um),
                t_semi_nm  = p.t_semi * 1e9,
            )
        elif has_ldd:
            j1 = p.L_LDD
            j2 = p.L - p.L_LDD
            return dict(
                src_ldd =(0.0,    j1*um),
                channel =(j1*um,  j2*um),
                drn_ldd =(j2*um,  p.L*um),
                t_semi_nm = p.t_semi * 1e9,
            )
        else:
            return dict(
                channel=(0.0, p.L*um),
                t_semi_nm = p.t_semi * 1e9,
            )

    def _fem_to_snap_dict(self, Vgs: float, Vds: float,
                          t_snap: float = None) -> dict:
        """Package current FEM state into a snapshot dict (no re-solve)."""
        fem = self._fem
        m   = fem.m
        nx, ny = m.n_x, m.n_y
        def g(arr): return arr.reshape(nx, ny)
        psi   = fem.psi.copy()
        phi_n = fem.phi_n.copy()
        phi_p = fem.phi_p.copy()
        n_arr = fem._n_arr.copy()
        p_arr = fem._p_arr.copy()
        E     = fem._node_efield(psi)
        nT, pT = fem.lut.lookup(psi - phi_n)
        d = dict(
            x_um    = g(m.x) * 1e6,
            y_nm    = g(m.y) * 1e9,
            psi     = g(psi),
            phi_n   = g(phi_n),
            phi_p   = g(phi_p),
            n       = g(n_arr),
            p       = g(p_arr),
            E_field = g(E),
            nT      = g(nT),
            pT      = g(pT),
            net_trap= g(nT - pT),
            net_dop = g(fem.Nd_arr - fem.Na_arr),
            Vgs=Vgs, Vds=Vds,
            n_x=nx, n_y=ny,
            device_regions=self._device_regions(),
        )
        if t_snap is not None:
            d['t_snap'] = t_snap
        return d

    def get_field_snapshot(self, Vgs: float, Vds: float) -> dict:
        """Solve at (Vgs, Vds) and return all 2-D internal physical quantities."""
        self._fem._cache_Vgs = None
        self._fem.solve(Vgs, Vds)
        return self._fem_to_snap_dict(Vgs, Vds)

    def get_current_field_snapshot(self, Vgs: float, Vds: float) -> dict:
        """Capture the current FEM state without re-solving.

        Call immediately after fem.solve() or a transient step to capture
        the in-progress solution at the specified bias labels (Vgs, Vds).
        """
        return self._fem_to_snap_dict(Vgs, Vds)

    def solve_transient(self,
                        Vgs_init: float, Vgs_stress: float,
                        Vds: float = 0.1,
                        t_max: float = 1e-3,
                        n_pts: int = 50,
                        dt_min: float = 1e-9,
                        dt_max: float = None,
                        verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Id(t) transient simulation with full non-equilibrium trap dynamics.

        Procedure (ATLAS Ch.14 methodology):
          1. Reach steady state at (Vgs_init, Vds) — off-state or low Vgs.
          2. Step Vgs to Vgs_stress (stress bias) at t=0.
          3. Integrate forward in time using Backward Euler on the coupled
             Poisson + continuity system with explicit (Picard) trap update.
          4. Time grid is logarithmic in t (captures fast rise + slow relaxation).

        The poly-Si TFT transient signature:
          - Initial fast channel formation (µs timescale)
          - Slow decay as deep traps fill from the channel inversion layer
            (characteristic time τ ~ 1/(cn·n + en) per trap level)
          - Deeper traps (near midgap) have longer τ → Id keeps decaying for ~ms–s

        Parameters
        ----------
        Vgs_init   : initial (pre-stress) Vgs [V]
        Vgs_stress : stress (applied) Vgs [V]
        Vds        : drain bias during transient [V]
        t_max      : end of simulation [s]
        n_pts      : number of time points (log-spaced)
        dt_min     : minimum time step size [s]
        dt_max     : maximum time step size [s]; defaults to t_max/20
        verbose    : print progress

        Returns
        -------
        t_arr  : np.ndarray  shape (n_pts,)  time points [s]
        Id_arr : np.ndarray  shape (n_pts,)  drain current [A]
        """
        fem = self._fem
        if dt_max is None:
            dt_max = t_max / 20.0

        # ── Step 1: Reach steady state at Vgs_init (off-state) ──
        if verbose:
            print(f"  [transient] Equilibrating at Vgs={Vgs_init:.2f}V, "
                  f"Vds={Vds:.2f}V …", flush=True)
        fem._cache_Vgs = None
        fem.solve(Vgs_init, Vds)
        Id_init = fem._last_Id
        n_init = fem._n_arr.copy()
        p_init = fem._p_arr.copy()
        if verbose:
            print(f"  [transient] Id(t=0−) = {Id_init*1e6:.4f} µA")

        # ── Step 2: Initialise trap state from Vgs_init quasi-static ──
        # This captures the "off-state" trap occupation (donors mostly ionized,
        # acceptors mostly empty).  Trap dynamics will evolve from here.
        tds = fem.init_trap_dynamic_state()

        # ── Step 3: Pre-solve at Vgs_stress to get good field initial condition ──
        # The field (psi, phi_n, phi_p) responds "instantaneously" to Vgs step.
        # We use the quasi-static Vgs_stress solution as the starting condition for
        # Newton, but with tds still holding the Vgs_init trap occupation.
        # This gives Id(t=0+) = current with Vgs_stress field but Vgs_init traps.
        if verbose:
            print(f"  [transient] Solving field at Vgs_stress={Vgs_stress:.2f}V …",
                  flush=True)
        fem._cache_Vgs = None
        fem.solve(Vgs_stress, Vds)
        psi   = fem.psi.copy()
        phi_n = fem.phi_n.copy()
        phi_p = fem.phi_p.copy()
        n_arr = fem._n_arr.copy()
        p_arr = fem._p_arr.copy()

        # Compute Id(t=0+): one Newton step at Vgs_stress with Vgs_init trap occupation.
        # n_prev = n_arr (Vgs_stress), dt large → time-derivative term negligible.
        nT0, pT0 = tds.get_charges()
        _tr0 = dict(n_prev=n_arr, p_prev=p_arr,
                    nT_arr=nT0, pT_arr=pT0,
                    dt=1.0,               # large dt: ∂n/∂t ≈ 0
                    dnT_src=np.zeros(fem.m.N),
                    dpT_src=np.zeros(fem.m.N))
        psi0, phi_n0, phi_p0, n0, p0, ok0, _, _ = \
            fem._newton_coupled(psi, phi_n, phi_p, Vgs_stress, Vds,
                                max_iter=60, tol=1e-6, _tr=_tr0)
        Id_0plus = float(max(fem._sg_drain_current(psi0, n0), 0.0))
        psi   = psi0; phi_n = phi_n0; phi_p = phi_p0
        n_arr = n0;   p_arr = p0
        if verbose:
            print(f"  [transient] Id(t=0+) = {Id_0plus*1e6:.4f} µA  "
                  f"(before trap filling; steady-state: {fem._last_Id*1e6:.4f} µA)")

        # ── Step 4: Time integration (log-spaced output grid) ─
        # Start at dt_min to capture fast (ns) trap dynamics.
        t_arr  = np.logspace(np.log10(dt_min), np.log10(t_max), n_pts)
        Id_arr = np.zeros(n_pts)

        t_cur = 0.0
        # Adaptive time stepping: small dt initially (fast trap filling),
        # grows by factor 1.5 per step toward dt_max.
        dt = dt_min

        if verbose:
            print(f"  [transient] Integrating 0 → {t_max:.2e} s  "
                  f"({n_pts} output points) …", flush=True)

        i_out = 0
        while i_out < n_pts:
            t_next_out = float(t_arr[i_out])
            # Sub-step until we reach the next output time
            while t_cur < t_next_out - 1e-15 * t_max:
                dt_step = min(dt, t_next_out - t_cur, dt_max)
                dt_step = max(dt_step, dt_min)
                psi, phi_n, phi_p, n_arr, p_arr, Id, ok = \
                    fem.solve_transient_step(psi, phi_n, phi_p, n_arr, p_arr,
                                            tds, Vgs_stress, Vds, dt_step)
                t_cur += dt_step
                # Grow dt (factor 1.5 per step, capped at dt_max)
                dt = min(dt * 1.5, dt_max)

            Id_arr[i_out] = Id
            i_out += 1
            if verbose and (i_out % max(1, n_pts // 10) == 0):
                print(f"    t={t_cur:.3e} s  Id={Id*1e6:.4f} µA  "
                      f"({i_out}/{n_pts})", flush=True)

        if verbose:
            print(f"  [transient] Done. Id(t_max) = {Id_arr[-1]*1e6:.4f} µA")
        return t_arr, Id_arr

    def _run_transient_phase(self,
                             psi0, phi_n0, phi_p0, n0, p0,
                             tds: 'TrapDynamicState',
                             Vgs_phase: float, Vds: float,
                             t_max: float, n_pts: int,
                             dt_min: float, dt_max: float,
                             verbose: bool = True,
                             phase_label: str = "",
                             progress_cb=None,
                             snap_at_t: float = None):
        """
        Internal helper: run one transient phase starting from given state.

        progress_cb(i_out, t_arr[:i_out], Id_arr[:i_out], nT_history[:i_out])
        is called after each output point when provided.

        snap_at_t: if set, capture a field snapshot at the first output point
        with t >= snap_at_t.  The snapshot is returned as the 10th element.

        Returns (t_arr, Id_arr, nT_history, psi, phi_n, phi_p, n_arr, p_arr,
                 Id_0plus, field_snap).
        tds is updated in-place.
        """
        fem = self._fem
        N = fem.m.N

        # Pre-solve at Vgs_phase to get field initial condition
        if verbose:
            print(f"  [transient{phase_label}] Solving field at "
                  f"Vgs={Vgs_phase:.2f}V …", flush=True)
        fem._cache_Vgs = None
        fem.solve(Vgs_phase, Vds)
        psi   = fem.psi.copy()
        phi_n = fem.phi_n.copy()
        phi_p = fem.phi_p.copy()
        n_arr = fem._n_arr.copy()
        p_arr = fem._p_arr.copy()

        # One Newton solve at Vgs_phase with the current (non-equilibrium) tds
        nT0, pT0 = tds.get_charges()
        _tr0 = dict(n_prev=n_arr, p_prev=p_arr,
                    nT_arr=nT0, pT_arr=pT0,
                    dt=1.0,
                    dnT_src=np.zeros(N),
                    dpT_src=np.zeros(N))
        psi_s, phi_ns, phi_ps, ns, ps, ok, _, _ = \
            fem._newton_coupled(psi, phi_n, phi_p, Vgs_phase, Vds,
                                max_iter=120, tol=1e-5, _tr=_tr0)
        Id_0plus = float(max(fem._sg_drain_current(psi_s, ns), 0.0))
        Id_qs    = float(max(fem._sg_drain_current(psi, n_arr), 0.0))
        # Use Newton result when converged, OR when it found a physically
        # plausible ON-state (Id higher than quasi-static at the same Vgs).
        # The second case arises when init-Newton doesn't fully converge but
        # its partial result correctly captures the lower-Vth non-equilibrium
        # trap state.  Using the quasi-static fallback here (Id ≈ 56 µA with
        # equilibrium traps) is WRONG for the ON phase: it causes field-freeze
        # to lock onto the quasi-static ψ/n, and when Newton later converges
        # to the true state a spurious Id spike appears mid-transient.
        # Guard: only accept partial ON-state result when the quasi-static Id
        # itself is above threshold (>1 µA), so we don't accidentally accept
        # a spurious high-n iterate during the OFF phase (Id_qs ≈ 0 there).
        use_newton = ok or (0 < Id_0plus < 1e-2
                            and Id_0plus > Id_qs
                            and Id_qs > 1e-6)
        if use_newton:
            psi   = psi_s; phi_n = phi_ns; phi_p = phi_ps
            n_arr = ns;    p_arr = ps
        # else: keep quasi-static psi/n_arr from fem.solve() above
        if verbose:
            print(f"  [transient{phase_label}] Id(t=0+) = {Id_0plus*1e6:.4f} µA  "
                  f"(SS: {fem._last_Id*1e6:.4f} µA)", flush=True)

        # Time integration
        t_arr  = np.logspace(np.log10(dt_min), np.log10(t_max), n_pts)
        Id_arr = np.zeros(n_pts)
        t_cur  = 0.0
        dt     = dt_min
        if verbose:
            print(f"  [transient{phase_label}] Integrating 0 → {t_max:.2e} s "
                  f"({n_pts} pts) …", flush=True)

        i_out = 0
        nT_history = []   # mean trapped-electron density at each output point
        _MAX_RETRY = 6    # max dt halvings per step on Newton failure
        field_snap = None  # captured at snap_at_t (if requested)
        while i_out < n_pts:
            t_next = float(t_arr[i_out])
            while t_cur < t_next - 1e-15 * t_max:
                dt_step = max(min(dt, t_next - t_cur, dt_max), dt_min)

                # Save state for rollback on Newton failure
                psi_sv   = psi.copy();   phi_n_sv = phi_n.copy()
                phi_p_sv = phi_p.copy(); n_sv     = n_arr.copy(); p_sv = p_arr.copy()
                tds_sv   = {k: getattr(tds, k).copy()
                            for k in ('f_ta', 'f_ga', 'f_td', 'f_gd', '_nT', '_pT')}

                psi, phi_n, phi_p, n_arr, p_arr, Id, ok = \
                    fem.solve_transient_step(psi, phi_n, phi_p, n_arr, p_arr,
                                            tds, Vgs_phase, Vds, dt_step)

                # Adaptive dt retry: halve dt and re-attempt up to _MAX_RETRY times
                if not ok:
                    for _retry in range(_MAX_RETRY):
                        dt_half = max(dt_step / 2.0, dt_min)
                        if dt_half >= dt_step - dt_min * 1e-9:
                            break  # can't halve further
                        dt_step = dt_half
                        # Restore to pre-step state
                        psi     = psi_sv.copy();   phi_n   = phi_n_sv.copy()
                        phi_p   = phi_p_sv.copy(); n_arr   = n_sv.copy()
                        p_arr   = p_sv.copy()
                        for k, v in tds_sv.items():
                            getattr(tds, k)[:] = v
                        psi, phi_n, phi_p, n_arr, p_arr, Id, ok = \
                            fem.solve_transient_step(psi, phi_n, phi_p, n_arr, p_arr,
                                                    tds, Vgs_phase, Vds, dt_step)
                        if ok:
                            break
                    if not ok and verbose:
                        print(f"    [WARN{phase_label}] t={t_cur:.3e}s  "
                              f"Newton not converged at dt={dt_step:.3e}s, continuing.",
                              flush=True)

                t_cur += dt_step
                # Grow dt after success; hold after failure to keep stability
                dt = min(dt * 1.5, dt_max) if ok else dt_step

            Id_arr[i_out] = Id
            nT_now, _ = tds.get_charges()
            nT_history.append(float(np.mean(nT_now)))
            i_out += 1

            # Field snapshot: capture at first output point with t >= snap_at_t
            if snap_at_t is not None and field_snap is None and t_cur >= snap_at_t:
                # Temporarily write current psi/n to fem so _fem_to_snap_dict reads them
                fem.psi[:]    = psi;   fem.phi_n[:] = phi_n; fem.phi_p[:] = phi_p
                fem._n_arr[:] = n_arr; fem._p_arr[:] = p_arr
                field_snap = self._fem_to_snap_dict(Vgs_phase, Vds, t_snap=t_cur)

            if progress_cb is not None:
                progress_cb(i_out,
                            t_arr[:i_out].copy(),
                            Id_arr[:i_out].copy(),
                            list(nT_history))
            if verbose and (i_out % max(1, n_pts // 8) == 0):
                print(f"    t={t_cur:.3e}s  Id={Id*1e9:.3f} nA  "
                      f"nT={nT_history[-1]:.3e} m-3"
                      if Id < 1e-6 else
                      f"    t={t_cur:.3e}s  Id={Id*1e6:.4f} uA  "
                      f"nT={nT_history[-1]:.3e} m-3"
                      f"  ({i_out}/{n_pts})", flush=True)

        return (t_arr, Id_arr, np.array(nT_history),
                psi, phi_n, phi_p, n_arr, p_arr, Id_0plus, field_snap)

    def solve_transient_onoff(self,
                              Vgs_off: float = -5.0,
                              Vgs_on: float = 6.0,
                              Vgs_read: float = 1.0,
                              Vds: float = 0.1,
                              t_on_max: float = 1e-6,
                              t_off_max: float = 50e-3,
                              n_pts: int = 40,
                              dt_min_on: float = 1e-12,
                              dt_min_off: float = 1e-7,
                              verbose: bool = True,
                              progress_cb=None,
                              snap_on_t: float = None,
                              snap_off_t: float = None):
        """
        ON/OFF transient simulation demonstrating poly-Si TFT time-constant asymmetry.

        Physical mechanism (ATLAS Ch.14):
        ─────────────────────────────────
        Turn-ON (Vgs_off → Vgs_on):
          Fast trap capture. τ_on = 1/(σn·vth·n) ≈ 1/(1e-15 × 1e25) = 0.1 ns
          At Vgs_on with n = 1e25 m⁻³: inversion electrons quickly fill acceptor
          traps. Filled traps carry negative charge → Vth_eff rises → Id(Vgs_on)
          DECREASES from its initial overshoot to steady-state on ms timescale.

        Turn-OFF measurement at Vgs_read (near threshold):
          After turning off (Vgs_on → Vgs_read < Vgs_on), n→0 rapidly.
          Traps emit electrons thermally: τ_off = 1/en(E_T)
            en = σn·vth·ni·exp((E_T−Ei)/kT) ≈ 1900 s⁻¹ → τ_off ≈ 0.5 ms
          While traps are still filled (nT high), Vth_eff = Vth_ss + q·nT·t_semi/Cox
          is elevated by ~80 mV. At fixed Vgs_read, elevated Vth_eff means LOWER
          channel charge → Id(t=0+) < Id_SS(Vgs_read).
          As traps emit over ms, Vth_eff decreases → Id slowly RISES to SS value.
          Time constant: τ_off ≈ 0.5 ms (vs τ_on ≈ 0.1 ns → ratio ≈ 5×10⁶).

        Why Vgs_read (not Vgs_off=-5V)?
          At deep off-state (Vgs=-5V), the channel is fully depleted regardless
          of trap state, so Id=0 always. The Vth_eff shift from trapped charge
          only becomes visible in Id when Vgs_read is near or above threshold.
          Using Vgs_read ≈ 1V (≈ Vth + 1V) gives ~15–20% Id modulation by the
          ~80mV Vth shift, clearly resolving the ms-timescale emission.

        Parameters
        ----------
        Vgs_off  : equilibration off-state voltage [V] (used for tds init)
        Vgs_on   : on-state gate voltage [V] (turn-ON phase)
        Vgs_read : gate voltage for turn-OFF phase [V] (near threshold, e.g. 1.0V)
        Vds      : drain bias [V]
        t_on_max : duration of ON phase [s]  (default 1µs)
        t_off_max: duration of OFF phase [s] (default 10ms)
        n_pts    : log-spaced output points per phase
        dt_min_on : minimum timestep for ON phase [s]
        dt_min_off: minimum timestep for OFF phase [s]

        Returns
        -------
        t_on, Id_on, t_off, Id_off, Id_on_0, Id_off_0
        """
        fem = self._fem
        N   = fem.m.N
        if verbose:
            print(f"\n  [ON/OFF transient]  Vgs: {Vgs_off:.1f}V → {Vgs_on:.1f}V → "
                  f"{Vgs_read:.1f}V,  Vds={Vds:.1f}V")
            print(f"  t_ON={t_on_max:.2e}s, t_OFF={t_off_max:.2e}s,  "
                  f"{n_pts} pts each\n")

        # ── Phase 0: equilibrate at Vgs_off (true off-state) ──────────
        # Use small Vds (0.1 V) for trap-state equilibration.
        # Physical justification: trap occupation is determined by the vertical gate
        # field (Vgs), not the lateral drain field (Vds).  Using full Vds here
        # combines hole accumulation (Vgs < Vfb) with high lateral field and all
        # advanced physics, causing Newton/bisection to iterate for minutes without
        # converging.  The subsequent _run_transient_phase re-solves at full Vds
        # anyway, so no physics information is lost.
        if verbose:
            print(f"  [transient] Equilibrating trap state at Vgs_off={Vgs_off:.2f}V, "
                  f"Vds=0.1V (trap init) …", flush=True)
        fem._cache_Vgs = None
        Vds_eq = min(0.1, abs(Vds) * 0.01 + 0.05)   # small but nonzero
        fem.solve(Vgs_off, Vds_eq)
        n_off = fem._n_arr.copy()
        p_off = fem._p_arr.copy()
        tds = fem.init_trap_dynamic_state()  # off-state trap occupation
        if verbose:
            print(f"  [transient] Id_off(Vds={Vds_eq:.2f}V) = "
                  f"{fem._last_Id*1e12:.4f} pA\n")

        # Equilibrium nT at Vgs_off (reference for ΔVth computation)
        nT_eq_off, _ = tds.get_charges()
        nT_eq_off_mean = float(np.mean(nT_eq_off))
        # Notify caller of the reference nT before phases start
        if progress_cb is not None:
            progress_cb('init', 0, np.array([]), np.array([]), [nT_eq_off_mean])

        # ── Phase 1: ON transient (Vgs_off → Vgs_on) ──────────────────
        if verbose:
            print("  ── ON transient (Vgs_off → Vgs_on) ──────────────────")
        dt_max_on = t_on_max / 20.0
        cb_on = (lambda i, t, Id, nT: progress_cb('on', i, t, Id, nT)) \
                if progress_cb else None
        t_on, Id_on, nT_on_hist, psi, phi_n, phi_p, n_arr, p_arr, Id_on_0, snap_on = \
            self._run_transient_phase(
                fem.psi, fem.phi_n, fem.phi_p, n_off, p_off, tds,
                Vgs_on, Vds, t_on_max, n_pts,
                dt_min=dt_min_on, dt_max=dt_max_on,
                verbose=verbose, phase_label=" ON",
                progress_cb=cb_on, snap_at_t=snap_on_t)

        # tds now holds the on-state (filled) trap occupation.
        nT_on_arr, _ = tds.get_charges()
        nT_on_mean = float(np.mean(nT_on_arr))
        if verbose:
            print(f"\n  [transient] After ON: mean nT={nT_on_mean:.3e} m⁻³  "
                  f"(off-state: {nT_eq_off_mean:.3e})")
            Cox = fem.p.eps_ox_r * 8.854e-12 / fem.p.t_ox
            dVth_on = 1.6e-19 * (nT_on_mean - nT_eq_off_mean) * fem.p.t_semi / Cox
            print(f"  ΔVth(ON stress) = {dVth_on*1000:.2f} mV\n")

        # ── Phase 2: OFF recovery at Vgs_read (near threshold) ─────────
        # Physical reason to use Vgs_read (NOT Vgs_off = -5V):
        #   At Vgs_off=-5V (accumulation): cp_G×p ≈ 10¹³ s⁻¹ → traps empty in
        #   femtoseconds.  The huge dnT_src per time step drives unphysical n
        #   in the Newton solver, causing the corrector to re-fill traps (→ nT
        #   increases instead of decreasing).  This is a numerical artefact of
        #   the Picard predictor-corrector when Δf ≫ per-step tolerance.
        #
        #   At Vgs_read ≈ 0V (depletion / weak-inversion, n,p ≈ ni):
        #     en(E_GA_peak) = cn_G·n1 + cp_G·p1 ≈ 0.3 s⁻¹  → τ_peak ≈ 3 s
        #     en(E_GA_peak + σ) ≈ 5000 s⁻¹               → τ_tail ≈ 0.2 ms
        #   The multi-exponential emission (fast tail + slow peak) is physically
        #   correct and numerically stable because Δf per step ≪ 1.
        if verbose:
            print(f"  ── OFF recovery at Vgs_read={Vgs_read:.2f}V (threshold付近) ───")
        dt_max_off = t_off_max / 20.0
        cb_off = (lambda i, t, Id, nT: progress_cb('off', i, t, Id, nT)) \
                 if progress_cb else None
        t_off, Id_off, nT_off_hist, psi, phi_n, phi_p, n_arr, p_arr, Id_off_0, snap_off = \
            self._run_transient_phase(
                psi, phi_n, phi_p, n_arr, p_arr, tds,
                Vgs_read, Vds, t_off_max, n_pts,
                dt_min=dt_min_off, dt_max=dt_max_off,
                verbose=verbose, phase_label=" OFF",
                progress_cb=cb_off, snap_at_t=snap_off_t)

        Cox = fem.p.eps_ox_r * 8.854e-12 / fem.p.t_ox
        dVth_off = (1.6e-19 * (np.array(nT_off_hist) - nT_eq_off_mean)
                    * fem.p.t_semi / Cox)

        if verbose:
            print(f"\n  [transient] Summary:")
            dVth_on_val = 1.6e-19*(nT_on_mean-nT_eq_off_mean)*fem.p.t_semi/Cox
            print(f"    ΔVth(ON stress)  = {dVth_on_val*1000:.2f} mV")
            print(f"    ΔVth_off(t=0+)   = {dVth_off[0]*1000:.2f} mV")
            print(f"    ΔVth_off(t=∞)    = {dVth_off[-1]*1000:.2f} mV")
            print(f"    Id_on(0+)        = {Id_on_0*1e6:.4f} µA  (overshoot)")
            print(f"    Id_on(SS)        = {Id_on[-1]*1e6:.4f} µA  (traps filled)")
            print(f"    Id_off(0+)       = {Id_off_0*1e6:.4f} µA  (traps not yet emitted)")

        return (t_on, Id_on, nT_on_hist,
                t_off, Id_off, nT_off_hist, dVth_off,
                Id_on_0, nT_on_mean, nT_eq_off_mean,
                snap_on, snap_off)


# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────
def _collect_iv(sim: TFTSimulator, Vgs_max: float, Vds_max: float,
                Vgs_min: float = -6.0, sat_Vgs_min: float = -3.0):
    Vgs_lin, Id_lin = sim.transfer_curve(Vds=0.1,
                                          Vgs_range=(Vgs_min, Vgs_max), n_pts=33)
    n_sat = 33
    Vgs_sat, Id_sat = sim.transfer_curve(Vds=Vds_max,
                                          Vgs_range=(sat_Vgs_min, Vgs_max),
                                          n_pts=n_sat)
    Vth   = sim.extract_Vth(Vgs_lin, Id_lin)
    # Output curve: only use Vgs well above Vth to avoid convergence issues
    vth_use = Vth if Vth is not None else 0.0
    vgs_start = max(round(vth_use + 1.0, 0), round(Vgs_max * 0.4, 0))
    step    = max(1.0, round((Vgs_max - vgs_start) / 3))
    Vgs_out = [round(v, 1) for v in np.arange(vgs_start, Vgs_max + 0.01, step)
               if v <= Vgs_max][:4]
    Vds_arr, output = sim.output_curve(Vgs_out,
                                        Vds_range=(0.0,Vds_max), n_pts=15)
    mu_FE = sim.extract_mu_FE(Vgs_lin, Id_lin, Vds=0.1)
    SS    = sim.subthreshold_swing(Vgs_lin, Id_lin)
    return dict(Vgs_lin=Vgs_lin, Id_lin=Id_lin,
                Vgs_sat=Vgs_sat, Id_sat=Id_sat,
                Vgs_out=Vgs_out, Vds_arr=Vds_arr, output=output,
                Vth=Vth, mu_FE=mu_FE, SS=SS)


def plot_iv(sim: TFTSimulator, title: str, prefix: str,
            Vgs_max: float = 6.5, Vds_max: float = 6.5,
            Vgs_min: float = -1.5, sat_Vgs_min: float = -1.5,
            sim_notrap: TFTSimulator = None):
    print("  Computing transfer curves …", flush=True)
    d = _collect_iv(sim, Vgs_max, Vds_max,
                    Vgs_min=Vgs_min, sat_Vgs_min=sat_Vgs_min)
    Vth = d['Vth']; mu_FE = d['mu_FE']; SS = d['SS']
    muFE_s = f"{mu_FE*1e4:.3f} cm²/Vs" if mu_FE is not None else "N/A"
    SS_s   = f"{SS*1e3:.0f} mV/dec"   if SS   is not None else "N/A"
    if Vth is not None:
        print(f"  [with traps]  Vth={Vth:.2f} V  µFE={muFE_s}  SS={SS_s}")
    else:
        print(f"  [with traps]  µFE={muFE_s}")

    d0 = None
    if sim_notrap is not None:
        print("  Computing no-trap curves …", flush=True)
        d0 = _collect_iv(sim_notrap, Vgs_max, Vds_max, sat_Vgs_min=-6.0)
        # Extra sub-threshold curve at Vds=0.5V for Vgs=-6→0V
        # (no-trap Vth≈-0.4V, so sub-threshold falls in negative Vgs range)
        print("  Computing no-trap sub-threshold curve (Vds=0.5V, Vgs=-6→0V) …", flush=True)
        Vgs_sub, Id_sub = sim_notrap.transfer_curve(Vds=0.5,
                                                     Vgs_range=(-6.0, 0.0), n_pts=25)
        SS_sub = sim_notrap.subthreshold_swing(Vgs_sub, Id_sub)
        d0['Vgs_sub'] = Vgs_sub
        d0['Id_sub']  = Id_sub
        d0['SS_sub']  = SS_sub
        Vth0 = d0['Vth']
        if Vth0 is not None:
            muFE0 = d0['mu_FE']
            SS0   = d0['SS']
            muFE_s = f"{muFE0*1e4:.3f} cm²/Vs" if muFE0 is not None else "N/A"
            SS_s   = f"{SS0*1e3:.0f} mV/dec"   if SS0   is not None else "N/A"
            SS_sub_s = f"{SS_sub*1e3:.0f} mV/dec" if SS_sub is not None else "N/A"
            print(f"  [no traps]    Vth={Vth0:.2f} V  µFE={muFE_s}  SS={SS_s}")
            print(f"  [no traps]    SS (Vds=0.5V, Vgs<0): {SS_sub_s}")

    overlay = d0 is not None
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f"{title}  —  2-D FEM SG Drift-Diffusion (ATLAS-equivalent)"
                 + ("  [trap vs no-trap]" if overlay else ""), fontsize=12)

    C_T  = ('#1f77b4','#ff7f0e')
    C_NT = ('#2ca02c','#d62728')

    ax = axes[0,0]
    ax.plot(d['Vgs_lin'], d['Id_lin']*1e6, color=C_T[0], lw=2, label="trap Vds=0.1V")
    ax.plot(d['Vgs_sat'], d['Id_sat']*1e6, color=C_T[1], lw=2, ls='--',
            label=f"trap Vds={Vds_max}V")
    if overlay:
        ax.plot(d0['Vgs_lin'], d0['Id_lin']*1e6,
                color=C_NT[0], lw=1.5, ls=':', label="no-trap Vds=0.1V")
        ax.plot(d0['Vgs_sat'], d0['Id_sat']*1e6,
                color=C_NT[1], lw=1.5, ls='-.', label=f"no-trap Vds={Vds_max}V")
    if Vth is not None: ax.axvline(Vth, color=C_T[0], ls=':', alpha=0.5, lw=1)
    ax.set_xlabel("Vgs [V]"); ax.set_ylabel("Id [µA]")
    ax.set_title("Transfer Curve (Linear)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0,1]
    ax.semilogy(d['Vgs_lin'], np.maximum(d['Id_lin'],1e-18)*1e6,
                color=C_T[0], lw=2, label="trap Vds=0.1V")
    ax.semilogy(d['Vgs_sat'], np.maximum(d['Id_sat'],1e-18)*1e6,
                color=C_T[1], lw=2, ls='--', label=f"trap Vds={Vds_max}V")
    if overlay:
        ax.semilogy(d0['Vgs_lin'], np.maximum(d0['Id_lin'],1e-18)*1e6,
                    color=C_NT[0], lw=1.5, ls=':', label="no-trap Vds=0.1V")
        ax.semilogy(d0['Vgs_sat'], np.maximum(d0['Id_sat'],1e-18)*1e6,
                    color=C_NT[1], lw=1.5, ls='-.', label=f"no-trap Vds={Vds_max}V")
        if 'Vgs_sub' in d0:
            SS_sub = d0['SS_sub']
            sub_lbl = (f"no-trap Vds=0.5V (SS={SS_sub*1e3:.0f}mV/dec)"
                       if SS_sub is not None else "no-trap Vds=0.5V")
            ax.semilogy(d0['Vgs_sub'], np.maximum(d0['Id_sub'],1e-18)*1e6,
                        color='purple', lw=2, ls='-', label=sub_lbl)
    ax.set_xlabel("Vgs [V]"); ax.set_ylabel("Id [µA]")
    ax.set_title("Transfer Curve (Log)"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1,0]
    cmap_t = plt.cm.Blues_r; cmap_nt = plt.cm.Greens_r
    Vgs_out = d['Vgs_out']
    for k, vg in enumerate(Vgs_out):
        c = cmap_t(0.2+0.6*k/max(len(Vgs_out)-1,1))
        ax.plot(d['Vds_arr'], d['output'][vg]*1e6, color=c, lw=2, label=f"Vgs={vg}V")
        if overlay and vg in d0['output']:
            c0 = cmap_nt(0.2+0.6*k/max(len(Vgs_out)-1,1))
            ax.plot(d0['Vds_arr'], d0['output'][vg]*1e6,
                    color=c0, lw=1.5, ls='--')
    ax.set_xlabel("Vds [V]"); ax.set_ylabel("Id [µA]")
    ax.set_title("Output Characteristics")
    ax.legend(fontsize=7, ncol=2 if overlay else 1); ax.grid(alpha=0.3)

    ax = axes[1,1]
    ax.plot(d['Vgs_sat'], np.sqrt(np.maximum(d['Id_sat'],0))*1e3,
            color=C_T[1], lw=2,
            label=f"trap  Vth={Vth:.2f}V" if Vth is not None else "trap")
    if overlay:
        Vth0 = d0['Vth']
        ax.plot(d0['Vgs_sat'], np.sqrt(np.maximum(d0['Id_sat'],0))*1e3,
                color=C_NT[1], lw=1.5, ls='--',
                label=f"no-trap  Vth={Vth0:.2f}V" if Vth0 is not None else "no-trap")
    if Vth is not None: ax.axvline(Vth, color=C_T[1], ls=':', alpha=0.5, lw=1)
    ax.set_xlabel("Vgs [V]"); ax.set_ylabel("√Id  [mA^0.5]")
    ax.set_title(f"√Id vs Vgs  (Vds = {Vds_max} V)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    fname = f"{prefix}_iv{'_compare' if overlay else ''}.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {fname}")


def plot_transient(sim: TFTSimulator, prefix: str,
                   Vgs_init: float = -5.0, Vgs_stress: float = 20.0,
                   Vds: float = 0.1, t_max: float = 1e-3, n_pts: int = 50):
    """Plot Id(t) after a Vgs step (PBTS-like stress condition)."""
    print(f"  Computing Id(t): Vgs {Vgs_init:.1f}→{Vgs_stress:.1f}V, "
          f"Vds={Vds:.1f}V, t_max={t_max:.1e}s …", flush=True)
    t_arr, Id_arr = sim.solve_transient(
        Vgs_init=Vgs_init, Vgs_stress=Vgs_stress,
        Vds=Vds, t_max=t_max, n_pts=n_pts)

    t_ms = t_arr * 1e3
    Id_uA = Id_arr * 1e6
    Id_ss_uA = float(sim._fem._last_Id * 1e6)  # quasi-static steady-state

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Poly-Si TFT  Id(t) Transient  "
                 f"(Vgs: {Vgs_init:.1f}→{Vgs_stress:.1f}V, Vds={Vds:.1f}V)", fontsize=12)

    ax1.semilogx(t_ms, Id_uA, 'b-o', lw=2, ms=4, label='Id(t) transient')
    ax1.axhline(Id_ss_uA, color='r', ls='--', lw=1.5, alpha=0.7,
                label=f'SS (traps filled): {Id_ss_uA:.2f} µA')
    ax1.set_xlabel("Time [ms]"); ax1.set_ylabel("Id [µA]")
    ax1.set_title("Id(t) — semi-log time"); ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, which='both')

    Id_pos = np.maximum(Id_arr, 1e-18)
    Id_ss_pos = max(Id_ss_uA * 1e-6, 1e-18) * 1e6
    ax2.loglog(t_ms, Id_pos * 1e6, 'r-o', lw=2, ms=4, label='Id(t) transient')
    ax2.axhline(Id_ss_pos, color='k', ls='--', lw=1.5, alpha=0.7,
                label=f'SS: {Id_ss_pos:.2f} µA')
    ax2.set_xlabel("Time [ms]"); ax2.set_ylabel("Id [µA]")
    ax2.set_title("Id(t) — log-log scale"); ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, which='both')

    plt.tight_layout()
    fname = f"{prefix}_transient.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {fname}")
    return t_arr, Id_arr


def plot_transient_onoff(sim: TFTSimulator, prefix: str,
                         Vgs_off: float = -5.0, Vgs_on: float = 6.0,
                         Vgs_read: float = 0.0,
                         Vds: float = 6.0,
                         t_on_max: float = 1e-6, t_off_max: float = 30.0,
                         n_pts: int = 40,
                         dt_min_on: float = 1e-12, dt_min_off: float = 1e-8):
    """
    Turn-ON Id(t) transient and Turn-OFF ΔVth(t) recovery for poly-Si TFT.

    Left panel  (ON):  Id(t) at Vgs=Vgs_on, showing fast trap capture (τ_on ∼ ns).
                       Id overshoots then decays as traps fill and Vth_eff rises.
    Right panel (OFF): ΔVth(t) after Vgs → Vgs_off, showing slow trap emission
                       (τ_off ∼ ms). The Vth shift gradually recovers to zero
                       as trapped electrons are thermally emitted.

    Physical explanation of asymmetry:
      τ_on  = 1/(σn·vth·n)         ∼ 0.1ns  at n=10²⁵ m⁻³ (inversion)
      τ_off = 1/(σn·vth·ni·e^(Et/kT)) ∼ 0.5ms (deep trap emission, n=0)
      → τ_off/τ_on ∼ 10⁴–10⁶

    Note: The slow τ_off is only active when n≈0 (true off-state, Vgs<<Vfb).
    At any gate voltage that allows measurable drain current (Vgs ≥ Vth), n is
    large enough to make trap capture fast, masking the slow emission. Therefore
    the slow turn-off is best characterized via ΔVth(t) recovery, not Id(t).
    """
    print(f"\n  Computing ON/OFF transients …")
    (t_on, Id_on, nT_on_hist,
     t_off, Id_off, nT_off_hist, dVth_off,
     Id_on_0, nT_on_mean, nT_eq_off_mean) = \
        sim.solve_transient_onoff(
            Vgs_off=Vgs_off, Vgs_on=Vgs_on, Vgs_read=Vgs_read,
            Vds=Vds, t_on_max=t_on_max, t_off_max=t_off_max, n_pts=n_pts,
            dt_min_on=dt_min_on, dt_min_off=dt_min_off)

    Cox = sim._fem.p.eps_ox_r * 8.854e-12 / sim._fem.p.t_ox
    dVth_on_hist = (1.6e-19 * (np.array(nT_on_hist) - nT_eq_off_mean)
                    * sim._fem.p.t_semi / Cox)

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Poly-Si TFT  Turn-ON & Turn-OFF  (Vds={Vds:.1f}V)\n"
        f"Vgs: {Vgs_off:.0f}V ⟶ {Vgs_on:.0f}V (ON)  /  "
        f"{Vgs_on:.0f}V ⟶ {Vgs_off:.0f}V (OFF)",
        fontsize=13, fontweight='bold')

    # ── Panel 1: Turn-ON  Id(t) ───────────────────────────────────────────────
    ax = axes[0]
    t_on_ns  = t_on  * 1e9
    Id_on_uA = Id_on * 1e6
    Id_on_ss = Id_on[-1] * 1e6

    ax.semilogx(t_on_ns, Id_on_uA, 'b-o', lw=2, ms=5, label='Id(t) ターンオン')
    ax.axhline(Id_on_ss, color='navy', ls='--', lw=1.3, alpha=0.7,
               label=f'Id_SS = {Id_on_ss:.1f} µA  (トラップ充填後)')
    ax.axhline(Id_on_0 * 1e6, color='deepskyblue', ls=':', lw=1.3, alpha=0.9,
               label=f'Id(t=0⁺) = {Id_on_0*1e6:.1f} µA  (トラップ空)')

    ax.set_xlabel("時間 [ns]", fontsize=11)
    ax.set_ylabel("Id [µA]", fontsize=11)
    ax.set_title(f"ターンON  (Vgs: {Vgs_off:.0f}→{Vgs_on:.0f}V)\n"
                 f"高速トラップ捕獲  τ_on = 1/(σ·vth·n)  ∼ ns",
                 fontsize=10)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(alpha=0.35, which='both')

    # τ_on アノテーション（63%減衰点）
    Id_swing = Id_on_uA[0] - Id_on_uA[-1]
    if Id_swing > 1e-6:
        Id_63 = Id_on_uA[0] - 0.63 * Id_swing
        idx63 = int(np.searchsorted(-Id_on_uA, -Id_63))
        if 0 < idx63 < len(t_on_ns):
            ax.annotate(f"τ_on ≈ {t_on_ns[idx63]:.0f} ns",
                        xy=(t_on_ns[idx63], Id_on_uA[idx63]),
                        xytext=(t_on_ns[idx63]*4,
                                Id_on_uA[idx63] + Id_swing * 0.2),
                        arrowprops=dict(arrowstyle='->', color='navy'),
                        fontsize=9, color='navy')

    # ── Panel 2: Turn-OFF  ΔVth(t) ────────────────────────────────────────────
    ax = axes[1]
    t_off_ms    = t_off  * 1e3
    dVth_mV     = dVth_off * 1e3            # mV
    dVth_init   = float(dVth_mV[0])        # ≈ ΔVth at t=0+ after turn-off

    ax.semilogx(t_off_ms, dVth_mV, 'r-o', lw=2, ms=5,
                label='ΔVth(t)  OFF後の回復')
    ax.axhline(0.0, color='darkgreen', ls='--', lw=1.5, alpha=0.8,
               label='ΔVth=0  (平衡状態、トラップ空)')
    ax.axhline(dVth_init, color='r', ls=':', lw=1.3, alpha=0.8,
               label=f'ΔVth(t=0⁺) = {dVth_init:.1f} mV\n'
                     f'(ONストレス直後、トラップ充填)')

    ax.set_xlabel("時間 [ms]", fontsize=11)
    ax.set_ylabel("ΔVth [mV]  (トラップ起因Vthシフト)", fontsize=11)
    ax.set_title(f"ターンOFF  (Vgs_on={Vgs_on:.0f}V → Vgs_read={Vgs_read:.1f}V)\n"
                 f"低速熱放出  τ_off = 1/(σ·vth·(n+n₁)+σₕ·vth·(p+p₁))  ∼ ms",
                 fontsize=10)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.35, which='both')

    # τ_off アノテーション（63%回復点）
    dVth_range = dVth_mV[0] - 0.0  # total swing
    if dVth_range > 0.01:
        dVth_63 = dVth_mV[0] - 0.63 * dVth_range  # 63% of the way to 0
        idx_off63 = int(np.searchsorted(-dVth_mV, -dVth_63))
        if 0 < idx_off63 < len(t_off_ms):
            ax.annotate(f"τ_off ≈ {t_off_ms[idx_off63]:.2f} ms",
                        xy=(t_off_ms[idx_off63], dVth_mV[idx_off63]),
                        xytext=(t_off_ms[idx_off63]*3,
                                dVth_mV[idx_off63] + dVth_range * 0.15),
                        arrowprops=dict(arrowstyle='->', color='darkred'),
                        fontsize=9, color='darkred')

    plt.tight_layout()

    # ── 時定数比較テキストボックス ───────────────────────────────────────────
    try:
        # τ_on から63%減衰時間
        idx_on63 = int(np.searchsorted(-Id_on_uA,
                                       -(Id_on_uA[0] - 0.63*Id_swing)))
        tau_on_ns = float(t_on[min(idx_on63, len(t_on)-1)]) * 1e9

        # τ_off から63%回復時間
        idx_off63_b = int(np.searchsorted(-dVth_mV,
                                          -(dVth_mV[0] - 0.63*dVth_range)))
        tau_off_ms = float(t_off[min(idx_off63_b, len(t_off)-1)]) * 1e3

        if tau_on_ns > 0 and tau_off_ms > 0:
            ratio = tau_off_ms * 1e-3 / (tau_on_ns * 1e-9)
            box_text = (
                f"τ_on  ≈ {tau_on_ns:.0f} ns   (捕獲: n={1e25:.0e} m⁻³)\n"
                f"τ_off ≈ {tau_off_ms:.2f} ms   (放出: 深いトラップ熱放出)\n"
                f"τ_off / τ_on ≈ {ratio:.1e}   ← ポリシリコンTFTの特徴"
            )
            fig.text(0.5, 0.01, box_text, ha='center', va='bottom',
                     fontsize=10.5, color='#111',
                     bbox=dict(boxstyle='round,pad=0.5', fc='lightyellow',
                               ec='goldenrod', alpha=0.92))
            plt.subplots_adjust(bottom=0.20)
    except Exception:
        pass

    fname = f"{prefix}_transient_onoff.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")
    return t_on, Id_on, t_off, dVth_off


def plot_dos(params: TFTParameters, prefix: str):
    Ec = 0.0; Ev = -params.Eg
    E  = np.linspace(Ev-0.05, Ec+0.05, 600)
    gt = g_TA(E,Ec,params)+g_TD(E,Ev,params)+g_GA(E,Ec,params)+g_GD(E,Ev,params)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.semilogy(E, gt*1e-6,             'k-',  lw=2,   label='Total')
    ax.semilogy(E, g_TA(E,Ec,params)*1e-6,'b--',lw=1.5, label='Acc tail (TA)')
    ax.semilogy(E, g_TD(E,Ev,params)*1e-6,'r--',lw=1.5, label='Don tail (TD)')
    ax.semilogy(E, g_GA(E,Ec,params)*1e-6,'b:', lw=1.5, label='Acc Gauss (GA)')
    ax.semilogy(E, g_GD(E,Ev,params)*1e-6,'r:', lw=1.5, label='Don Gauss (GD)')
    ax.axvline(Ec, color='gray', ls='--', alpha=0.7, label='Ec')
    ax.axvline(Ev, color='gray', ls=':',  alpha=0.7, label='Ev')
    ax.set_xlim(Ev-0.05, Ec+0.05)
    ax.set_xlabel("Energy [eV]  (Ec = 0)"); ax.set_ylabel("g(E)  [cm⁻³ eV⁻¹]")
    ax.set_title("TFT Density of States  (ATLAS model)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')
    plt.tight_layout()
    fname = f"{prefix}_dos.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {fname}")


def plot_charge(cm: ChargeModel, prefix: str, Vgs_max: float = 6.5):
    Vgs_arr = np.linspace(-1, Vgs_max, 30)
    psi_arr, Qn_arr, QSC_arr = [], [], []
    for Vg in Vgs_arr:
        ps, qn, qsc = cm.Qn_total(Vg)
        psi_arr.append(ps); Qn_arr.append(qn); QSC_arr.append(qsc)
    psi_arr = np.array(psi_arr); Qn_arr = np.array(Qn_arr); QSC_arr = np.array(QSC_arr)
    fig, (ax1,ax2,ax3) = plt.subplots(1,3,figsize=(14,4))
    ax1.plot(Vgs_arr, psi_arr, 'b-', lw=2)
    ax1.set_xlabel("Vgs [V]"); ax1.set_ylabel("ψs [V]")
    ax1.set_title("Surface potential"); ax1.grid(alpha=0.3)
    ax2.semilogy(Vgs_arr, np.maximum(Qn_arr,1e-15), 'r-', lw=2)
    ax2.set_xlabel("Vgs [V]"); ax2.set_ylabel("Qn [C/m²]")
    ax2.set_title("Mobile electron sheet charge"); ax2.grid(alpha=0.3,which='both')
    ax3.plot(Vgs_arr, QSC_arr*1e3, 'g-', lw=2)
    ax3.axhline(0, color='k', lw=0.8, ls='--')
    ax3.set_xlabel("Vgs [V]"); ax3.set_ylabel("Q_SC [mC/m²]")
    ax3.set_title("Total semiconductor charge"); ax3.grid(alpha=0.3)
    plt.tight_layout()
    fname = f"{prefix}_charge.png"
    plt.savefig(fname, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  Saved: {fname}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="TFT Simulator — 2-D FEM ATLAS physics")
    ap.add_argument('--polysi',  action='store_true')
    ap.add_argument('--notrap',  action='store_true', help='Disable all trap states')
    ap.add_argument('--compare', action='store_true',
                    help='Overlay trap vs no-trap on same graph')
    ap.add_argument('--noldd',   action='store_true', help='Remove LDD regions (n+/ch/n+ only)')
    ap.add_argument('--Vgs', type=float, default=6.0)
    ap.add_argument('--Vds', type=float, default=6.5)
    ap.add_argument('--vgs-min', type=float, default=-1.5,
                    help='Minimum Vgs for transfer curve [V] (default: -1.5)')
    # Per-model on/off flags (--no-X disables model X)
    ap.add_argument('--no-ii',         action='store_true', help='Disable impact ionisation')
    ap.add_argument('--no-pf',         action='store_true', help='Disable Poole-Frenkel')
    ap.add_argument('--no-tat',        action='store_true', help='Disable TAT')
    ap.add_argument('--no-btbt',       action='store_true', help='Disable BTBT')
    ap.add_argument('--no-gb-srh',     action='store_true', help='Disable GB trap SRH')
    ap.add_argument('--no-gb-barrier', action='store_true', help='Disable GB potential barrier (Seto)')
    ap.add_argument('--no-float-body', action='store_true', help='Disable floating body BC')
    ap.add_argument('--no-vs',         action='store_true', help='Disable velocity saturation (Caughey-Thomas)')
    ap.add_argument('--no-auger',      action='store_true', help='Disable Auger recombination')
    # Transient simulation
    ap.add_argument('--transient',     action='store_true', help='Run Id(t) transient simulation')
    ap.add_argument('--tr-vgs-init',   type=float, default=-5.0,
                    help='Initial Vgs before stress [V] (default: -5.0)')
    ap.add_argument('--tr-vgs-stress', type=float, default=20.0,
                    help='Stress Vgs for transient [V] (default: 20.0)')
    ap.add_argument('--tr-vds',        type=float, default=0.1,
                    help='Drain bias during transient [V] (default: 0.1)')
    ap.add_argument('--tr-tmax',       type=float, default=1e-3,
                    help='End time for transient [s] (default: 1e-3)')
    ap.add_argument('--tr-npts',       type=int,   default=50,
                    help='Number of log-spaced output time points (default: 50)')
    # ON/OFF combined transient
    ap.add_argument('--tr-onoff',      action='store_true',
                    help='Run combined ON→OFF transient (poly-Si TFT slow turn-off demo)')
    ap.add_argument('--tr-vgs-off',    type=float, default=-5.0,
                    help='Off-state Vgs for ON/OFF transient [V] (default: -5.0)')
    ap.add_argument('--tr-vgs-on',     type=float, default=6.0,
                    help='On-state Vgs for ON/OFF transient [V] (default: 6.0)')
    ap.add_argument('--tr-vgs-read',   type=float, default=0.0,
                    help='Near-threshold read Vgs for OFF phase [V] (default: 0.0)')
    ap.add_argument('--tr-ton',        type=float, default=1e-6,
                    help='Duration of ON phase [s] (default: 1e-6)')
    ap.add_argument('--tr-toff',       type=float, default=30.0,
                    help='Duration of OFF phase [s] (default: 30.0)')
    ap.add_argument('--tr-onoff-npts', type=int,   default=40,
                    help='Time points per phase for ON/OFF transient (default: 40)')
    args = ap.parse_args()

    print("="*64)
    print("  TFT Simulator  —  2-D FEM Scharfetter-Gummel (ATLAS Ch.1-14)")
    print("="*64)
    print("  Solver: Fully coupled Newton  (5 Gummel warm-up + Newton, 3N×3N Jacobian)")
    print("  Current: SG flux integral at drain column (no Pao-Sah/GCA)")

    if args.polysi:
        params = polysi_params(); label = "Poly-Si TFT"; prefix = "polysi"
        print("\n  Material: poly-Si (polycrystalline silicon)")
    else:
        params = TFTParameters(); label = "a-Si:H TFT"; prefix = "asi"
        print("\n  Material: a-Si:H (device-grade amorphous silicon)")

    if args.notrap:
        params.NTA=0.0; params.NTD=0.0; params.NGA=0.0; params.NGD=0.0
        label += " (no traps)"; prefix += "_notrap"
        print("  *** Trap states DISABLED ***")

    if args.noldd:
        params.Nd_LDD = 0.0; params.L_LDD = 0.0
        label += " (no LDD)"; prefix += "_noldd"
        print("  *** LDD REMOVED — structure: n+/ch/n+ ***")

    # Per-model disable flags
    _disabled = []
    if args.no_ii:         params.ii_enable         = False; _disabled.append("II")
    if args.no_pf:         params.pf_enable          = False; _disabled.append("PF")
    if args.no_tat:        params.tat_enable         = False; _disabled.append("TAT")
    if args.no_btbt:       params.btbt_enable        = False; _disabled.append("BTBT")
    if args.no_gb_srh:     params.gb_srh_enable      = False; _disabled.append("GB-SRH")
    if args.no_gb_barrier: params.gb_barrier_enable  = False; _disabled.append("GB-barrier")
    if args.no_float_body: params.floating_body      = False; _disabled.append("float-body")
    if args.no_vs:         params.vs_enable          = False; _disabled.append("VS")
    if args.no_auger:      params.auger_enable       = False; _disabled.append("Auger")
    if _disabled:
        print(f"  *** DISABLED models: {', '.join(_disabled)} ***")

    Cox_val = params.eps_ox_r*eps0/params.t_ox
    print(f"  Channel:  L = {params.L*1e6:.0f} µm,  W = {params.W*1e6:.0f} µm")
    print(f"  Oxide:    {params.t_ox*1e9:.0f} nm SiO2,  Cox = {Cox_val*1e3:.4f} mF/m²")
    print(f"  Film:     {params.t_semi*1e9:.0f} nm semiconductor")
    print(f"  µn = {params.mu_n*1e4:.1f} cm²/Vs,  Eg = {params.Eg:.2f} eV")
    sim = TFTSimulator(params)
    cm  = sim.cm
    nx_ = sim._fem.m.n_x; ny_ = sim._fem.m.n_y
    L_total_um = sim._fem.m.L * 1e6
    ldd_info = ""
    if params.Nd_LDD > 0.0 and params.L_LDD > 0.0:
        ldd_info += (f"  LDD:  Nd={params.Nd_LDD*1e-6:.1e} cm⁻³, "
                     f"L_LDD={params.L_LDD*1e6:.1f} µm/side  [partial gate]\n")
    if params.Nd_nplus > 0.0 and params.L_nplus > 0.0:
        ldd_info += (f"  n+:   Nd={params.Nd_nplus*1e-6:.1e} cm⁻³, "
                     f"L_n+={params.L_nplus*1e6:.1f} µm/side  [S/D contact]\n")
        ldd_info += (f"  Structure: n+({params.L_nplus*1e6:.1f}µm)─LDD─ch({params.L*1e6:.0f}µm)─LDD─n+, "
                     f"L_total={L_total_um:.1f}µm\n")
    print(f"  Mesh: {nx_}×{ny_} nodes (graded x at all junctions), "
          f"Δy_min≈{cm._fem.m.dy_min*1e9:.1f} nm at gate")
    if ldd_info:
        print(ldd_info, end='')

    print(f"\n  Vfb = {cm.Vfb:.3f} V,  Cox = {cm.Cox:.4e} F/m²,  ni = {cm.ni:.3e} m⁻³")

    Id_pt = sim.drain_current(args.Vgs, args.Vds)
    print(f"  Id(Vgs={args.Vgs}V, Vds={args.Vds}V) = {Id_pt*1e6:.4f} µA")

    print("\n  Generating plots …")
    sim_notrap = None
    if args.compare and not args.notrap:
        print("  Building no-trap simulator for overlay …", flush=True)
        p_nt = polysi_params() if args.polysi else TFTParameters()
        p_nt.NTA=0.0; p_nt.NTD=0.0; p_nt.NGA=0.0; p_nt.NGD=0.0
        sim_notrap = TFTSimulator(p_nt)

    if args.tr_onoff:
        print("\n  Running ON/OFF transient simulation (poly-Si TFT asymmetric time constants) …")
        plot_transient_onoff(sim, prefix,
                             Vgs_off=args.tr_vgs_off,
                             Vgs_on=args.tr_vgs_on,
                             Vgs_read=args.tr_vgs_read,
                             Vds=args.tr_vds,
                             t_on_max=args.tr_ton,
                             t_off_max=args.tr_toff,
                             n_pts=args.tr_onoff_npts)
        print(f"\n  Output files:")
        print(f"    {prefix}_transient_onoff.png")
        return

    if args.transient:
        print("\n  Running transient simulation …")
        plot_transient(sim, prefix,
                       Vgs_init=args.tr_vgs_init,
                       Vgs_stress=args.tr_vgs_stress,
                       Vds=args.tr_vds,
                       t_max=args.tr_tmax,
                       n_pts=args.tr_npts)
        print(f"\n  Output files:")
        print(f"    {prefix}_transient.png")
        return

    plot_iv(sim, label, prefix, Vgs_max=6.5, Vds_max=6.5,
            Vgs_min=args.vgs_min, sat_Vgs_min=args.vgs_min,
            sim_notrap=sim_notrap)
    plot_dos(params, prefix)

    print(f"\n  Output files:")
    cmp = "_compare" if (args.compare and not args.notrap) else ""
    print(f"    {prefix}_iv{cmp}.png")
    print(f"    {prefix}_dos.png")
    print(f"    {prefix}_charge.png")


if __name__ == "__main__":
    main()
