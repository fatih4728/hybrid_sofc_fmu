"""
SOFC Dynamic Simulation with Hydrogen Recirculation
=====================================================

System description:
  - Fresh H2 fed at a controlled molar flow rate (n_dot_h2_fresh)
  - Anode volume holds a H2/H2O mixture
  - Electrochemical reaction: H2 + 0.5 O2 -> H2O  (anode side: H2 -> H2O + 2e-)
  - Reaction rate set by current I (or equivalently, utilization factor U_f)
  - Exhaust (anode off-gas) is partially recirculated back to the anode inlet
    via a recirculation factor R_f  (0 = no recirculation, 1 = full recirculation)

State variables:
  y[0] = n_H2   [mol]  -- moles of H2 in anode volume
  y[1] = n_H2O  [mol]  -- moles of H2O in anode volume

Key equations:
  n_dot_rxn    = I / (2 * F)                  # reaction rate [mol/s]
  n_dot_exhaust = n_dot_h2_fresh / (1 - R_f)  # total flow leaving anode (simplified)
  n_dot_recirc  = R_f * n_dot_exhaust         # recirculated fraction

  dn_H2/dt  = n_dot_h2_in  - n_dot_rxn  - n_dot_H2_out
  dn_H2O/dt = n_dot_h2o_in - n_dot_h2o_out + n_dot_rxn

  where n_dot_h2_in  = n_dot_h2_fresh  + R_f * n_dot_H2_exhaust
        n_dot_h2o_in = n_dot_h2o_fresh + R_f * n_dot_H2O_exhaust

Usage:
  python sofc_simulation.py
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Physical constants ─────────────────────────────────────────────────────────
F = 96485.0          # Faraday constant [C/mol]
R_gas = 8.314        # universal gas constant [J/mol/K]

# ── System parameters ──────────────────────────────────────────────────────────
T_anode   = 1073.0   # anode temperature [K] (800 °C typical SOFC)
p_anode   = 101325.0 # anode pressure [Pa]
V_anode   = 1.0e-4   # anode gas volume [m³]

# ── Operating inputs (can be made time-varying) ────────────────────────────────
N_CELLS   = 1        # number of cells in stack
A_cell    = 100e-4   # cell active area [m²]  (100 cm²)

# ─────────────────────────────────────────────────────────────────────────────
# Helper: mole fractions from state
# ─────────────────────────────────────────────────────────────────────────────
def mole_fractions(n_H2, n_H2O):
    """Return x_H2, x_H2O (clipped to avoid /0)."""
    n_total = max(n_H2 + n_H2O, 1e-12)
    return n_H2 / n_total, n_H2O / n_total


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Nernst voltage (anode side contribution only, for reference)
# ─────────────────────────────────────────────────────────────────────────────
def nernst_voltage(x_H2, x_H2O, T=T_anode, p=p_anode, p_ref=101325.0):
    """
    E = E0 + (RT/2F) * ln( x_H2 * sqrt(p/p_ref) / x_H2O )
    E0 at 800°C ≈ 0.90 V  (temperature-corrected from 1.23 V at 25°C)
    """
    E0 = 1.253 - 2.4516e-4 * T      # linear fit for H2/O2 SOFC [V]
    x_H2   = max(x_H2,   1e-9)
    x_H2O  = max(x_H2O,  1e-9)
    E = E0 + (R_gas * T) / (2 * F) * np.log(x_H2 * np.sqrt(p / p_ref) / x_H2O)
    return E


# ─────────────────────────────────────────────────────────────────────────────
# ODE right-hand side
# ─────────────────────────────────────────────────────────────────────────────
def sofc_odes(t, state, params):
    """
    state = [n_H2, n_H2O]
    params = dict with keys:
        n_dot_h2_fresh  [mol/s]  -- fresh H2 feed rate
        n_dot_h2o_fresh [mol/s]  -- fresh H2O feed rate (usually 0 or small)
        I               [A]      -- stack current
        R_f             [-]      -- recirculation factor  0..1
        tau             [s]      -- anode residence time  (V / Q_total)
    """
    n_H2, n_H2O = state
    n_H2  = max(n_H2,  0.0)   # prevent negative moles
    n_H2O = max(n_H2O, 0.0)

    n_dot_h2_fresh  = params['n_dot_h2_fresh']
    n_dot_h2o_fresh = params.get('n_dot_h2o_fresh', 0.0)
    I    = params['I']
    R_f  = params['R_f']

    # ── Electrochemical reaction rate ──────────────────────────────────────
    n_dot_rxn = I / (2.0 * F)   # mol/s of H2 consumed

    # ── Anode total moles and mole fractions ──────────────────────────────
    n_total = max(n_H2 + n_H2O, 1e-12)
    x_H2    = n_H2  / n_total
    x_H2O   = n_H2O / n_total

    # ── Exhaust flow (total molar flow leaving the anode volume) ──────────
    # The anode volume is modelled as a CSTR.  The total inlet molar flow
    # (fresh + recirculated) drives a proportional outlet flow to keep
    # the volume at steady pressure.
    #
    # Let Q_in_total be the total inlet flow (fresh feed / (1-R_f)):
    #   n_dot_total_in  = n_dot_h2_fresh / (1 - R_f)   [mol/s total, at inlet]
    # The recirculated stream has the same composition as the anode outlet.
    # Fresh feed is pure H2 (plus optional H2O).

    safe_Rf = min(R_f, 0.95)   # avoid /0 at R_f=1
    n_dot_total_inlet = (n_dot_h2_fresh + n_dot_h2o_fresh) / max(1.0 - safe_Rf, 0.05)

    # Recirculated molar flows (same composition as anode contents)
    n_dot_recirc_H2  = safe_Rf * n_dot_total_inlet * x_H2
    n_dot_recirc_H2O = safe_Rf * n_dot_total_inlet * x_H2O

    # Total inlet flows to anode
    n_dot_in_H2  = n_dot_h2_fresh  + n_dot_recirc_H2
    n_dot_in_H2O = n_dot_h2o_fresh + n_dot_recirc_H2O

    # Outlet flow: same total as inlet (quasi-steady pressure)
    n_dot_out_total = n_dot_total_inlet
    n_dot_out_H2    = n_dot_out_total * x_H2
    n_dot_out_H2O   = n_dot_out_total * x_H2O

    # ── State derivatives ─────────────────────────────────────────────────
    dn_H2_dt  = n_dot_in_H2  - n_dot_rxn - n_dot_out_H2
    dn_H2O_dt = n_dot_in_H2O + n_dot_rxn - n_dot_out_H2O

    return [dn_H2_dt, dn_H2O_dt]


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: derived outputs from solution
# ─────────────────────────────────────────────────────────────────────────────
def compute_outputs(sol, params_func):
    """Compute Nernst voltage, utilization, EGR rate over time."""
    t  = sol.t
    n_H2  = sol.y[0]
    n_H2O = sol.y[1]

    E_nernst = np.zeros_like(t)
    U_f      = np.zeros_like(t)   # fuel utilization = n_rxn / n_in_H2
    egr_pct  = np.zeros_like(t)

    for k, tk in enumerate(t):
        p = params_func(tk)
        x_H2, x_H2O = mole_fractions(n_H2[k], n_H2O[k])
        E_nernst[k] = nernst_voltage(x_H2, x_H2O)

        I   = p['I']
        R_f = p['R_f']
        n_dot_rxn = I / (2.0 * F)

        safe_Rf = min(R_f, 0.95)
        n_total_in = (p['n_dot_h2_fresh'] + p.get('n_dot_h2o_fresh', 0)) \
                     / max(1 - safe_Rf, 0.05)
        n_in_H2 = p['n_dot_h2_fresh'] + safe_Rf * n_total_in * x_H2
        U_f[k]  = n_dot_rxn / max(n_in_H2, 1e-12)
        egr_pct[k] = safe_Rf * 100.0

    return E_nernst, U_f, egr_pct


# ─────────────────────────────────────────────────────────────────────────────
# Scenario: step changes in current and recirculation factor
# ─────────────────────────────────────────────────────────────────────────────
def run_scenario():
    """
    Timeline:
      0–10 s  : low load,  I = 20 A,  R_f = 0.0  (no recirculation)
     10–30 s  : mid load,  I = 60 A,  R_f = 0.3
     30–60 s  : high load, I = 100 A, R_f = 0.5
     60–90 s  : high load, I = 100 A, R_f = 0.7  (more recirculation)
    """
    # Steady fresh H2 feed [mol/s] — sized to supply ~100 A continuously
    n_dot_h2_fresh = 100.0 / (2.0 * F) * 2.0   # 2× stoichiometric at full load

    def params_func(t):
        if t < 10:
            I, R_f = 20.0, 0.0
        elif t < 30:
            I, R_f = 60.0, 0.3
        elif t < 60:
            I, R_f = 100.0, 0.5
        else:
            I, R_f = 100.0, 0.7
        return {
            'n_dot_h2_fresh':  n_dot_h2_fresh,
            'n_dot_h2o_fresh': 0.0,
            'I':  I,
            'R_f': R_f,
        }

    # Initial conditions: anode filled with H2 at operating pressure
    n_total_0 = p_anode * V_anode / (R_gas * T_anode)
    state0 = [n_total_0 * 0.99, n_total_0 * 0.01]   # 99% H2, 1% H2O

    # Solve in segments (parameter jumps at 10, 30, 60 s)
    breakpoints = [0, 10, 30, 60, 90]
    segments = []
    y0 = state0

    for i in range(len(breakpoints) - 1):
        t_start = breakpoints[i]
        t_end   = breakpoints[i + 1]
        p_mid   = params_func((t_start + t_end) / 2)

        seg = solve_ivp(
            lambda t, y, p=p_mid: sofc_odes(t, y, p),
            (t_start, t_end),
            y0,
            method='RK45',
            t_eval=np.linspace(t_start, t_end, 500),
            rtol=1e-7,
            atol=1e-12,
        )
        segments.append(seg)
        y0 = [seg.y[0][-1], seg.y[1][-1]]

    # Concatenate
    t_all    = np.concatenate([s.t    for s in segments])
    n_H2_all = np.concatenate([s.y[0] for s in segments])
    n_H2O_all= np.concatenate([s.y[1] for s in segments])

    class FakeSol:
        pass
    sol = FakeSol()
    sol.t = t_all
    sol.y = np.vstack([n_H2_all, n_H2O_all])

    E_nernst, U_f, egr_pct = compute_outputs(sol, params_func)

    # Mole fractions
    n_total  = n_H2_all + n_H2O_all
    x_H2_all = n_H2_all / n_total
    x_H2O_all= n_H2O_all / n_total

    # Current profile
    I_all = np.array([params_func(t)['I'] for t in t_all])
    Rf_all= np.array([params_func(t)['R_f'] for t in t_all])

    return sol.t, n_H2_all, n_H2O_all, x_H2_all, x_H2O_all, \
           E_nernst, U_f, I_all, Rf_all


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_results(t, n_H2, n_H2O, x_H2, x_H2O, E_nernst, U_f, I, Rf):
    fig = plt.figure(figsize=(12, 9))
    fig.suptitle('SOFC Dynamic Simulation — H₂/H₂O Anode with Recirculation',
                 fontsize=13, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(3, 2, hspace=0.45, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[2, 0])
    ax6 = fig.add_subplot(gs[2, 1])

    kw = dict(linewidth=1.8)

    # 1 – Stack current & recirculation factor
    ax1b = ax1.twinx()
    ax1.step(t, I,    color='#1f77b4', where='post', label='Current [A]', **kw)
    ax1b.step(t, Rf,  color='#ff7f0e', where='post', linestyle='--', label='R_f [-]', **kw)
    ax1.set_ylabel('Current [A]', color='#1f77b4')
    ax1b.set_ylabel('Recirculation R_f', color='#ff7f0e')
    ax1.set_title('Inputs')
    ax1.legend(loc='upper left', fontsize=8)
    ax1b.legend(loc='lower right', fontsize=8)

    # 2 – Moles in anode
    ax2.plot(t, n_H2  * 1e3, color='#2ca02c', label='n(H₂) [mmol]', **kw)
    ax2.plot(t, n_H2O * 1e3, color='#d62728', label='n(H₂O) [mmol]', **kw)
    ax2.set_ylabel('Moles [mmol]')
    ax2.set_title('Anode gas inventory')
    ax2.legend(fontsize=8)

    # 3 – Mole fractions
    ax3.plot(t, x_H2  * 100, color='#2ca02c', label='x(H₂) [%]', **kw)
    ax3.plot(t, x_H2O * 100, color='#d62728', label='x(H₂O) [%]', **kw)
    ax3.set_ylabel('Mole fraction [%]')
    ax3.set_title('Anode composition')
    ax3.legend(fontsize=8)
    ax3.set_ylim([0, 105])

    # 4 – Nernst voltage
    ax4.plot(t, E_nernst, color='#9467bd', **kw)
    ax4.set_ylabel('Nernst voltage [V]')
    ax4.set_title('Open-circuit voltage (Nernst)')
    ax4.set_ylim([0.8, 1.2])

    # 5 – Fuel utilization
    ax5.plot(t, U_f * 100, color='#8c564b', **kw)
    ax5.axhline(85, color='#8c564b', linestyle=':', linewidth=1,
                label='85% safe limit')
    ax5.set_ylabel('Fuel utilization [%]')
    ax5.set_title('Fuel utilization U_f')
    ax5.set_xlabel('Time [s]')
    ax5.legend(fontsize=8)
    ax5.set_ylim([0, 105])

    # 6 – H2 reaction rate
    n_dot_rxn = I / (2.0 * F) * 1e3   # mmol/s
    ax6.plot(t, n_dot_rxn, color='#e377c2', **kw)
    ax6.set_ylabel('Reaction rate [mmol/s]')
    ax6.set_title('H₂ consumption rate')
    ax6.set_xlabel('Time [s]')

    # Shade the four operating regions
    regions = [(0, 10), (10, 30), (30, 60), (60, 90)]
    colors  = ['#eaf4fb', '#fef9e7', '#fdfefe', '#fef5fb']
    labels  = ['Low load\nno recirc', 'Mid load\nR_f=0.3',
               'High load\nR_f=0.5', 'High load\nR_f=0.7']
    for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
        for (t0, t1), c in zip(regions, colors):
            ax.axvspan(t0, t1, color=c, alpha=0.5, zorder=0)
        ax.set_xlim([0, 90])

    # Region labels only on top row
    for ax in [ax1, ax2]:
        for (t0, t1), lbl in zip(regions, labels):
            ax.text((t0 + t1) / 2, ax.get_ylim()[1] * 0.92, lbl,
                    ha='center', va='top', fontsize=6.5, color='#444',
                    linespacing=1.3)

    # plt.savefig('/mnt/user-data/outputs/sofc_results.png', dpi=150,
    #             bbox_inches='tight')
    # print("Plot saved to sofc_results.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    results = run_scenario()
    plot_results(*results)

    # ── Print steady-state summary at end of each segment ──────────────────
    t, n_H2, n_H2O, x_H2, x_H2O, E_nernst, U_f, I, Rf = results
    print("\n── Segment summary (end of each phase) ───────────────────────")
    print(f"{'Time':>6}  {'I [A]':>7}  {'R_f':>5}  {'x_H2':>7}  "
          f"{'x_H2O':>7}  {'E_N [V]':>8}  {'U_f [%]':>8}")
    for t_check in [9.9, 29.9, 59.9, 89.9]:
        idx = np.argmin(np.abs(t - t_check))
        print(f"{t[idx]:6.1f}  {I[idx]:7.1f}  {Rf[idx]:5.2f}  "
              f"{x_H2[idx]:7.4f}  {x_H2O[idx]:7.4f}  "
              f"{E_nernst[idx]:8.4f}  {U_f[idx]*100:8.2f}")
