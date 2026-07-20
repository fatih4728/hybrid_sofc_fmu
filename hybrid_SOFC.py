# -*- coding: utf-8 -*-
"""
Refactored Hybrid_SOFC FMU-Adapter
Aligned with MockLEEOptimizationFMU interface guidelines without Q_I.csv dependency.
"""

import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


class Hybrid_SOFC:
    """A simulation model for a Hybrid Solid Oxide Fuel Cell (SOFC) and Micro Gas Turbine (MGT) system.

    Exposes an FMU-compliant interface matching MockLEEOptimizationFMU.
    """

    def __init__(self, params: dict = None):
        """Initializes the Hybrid SOFC simulator with design parameters from config."""
        self.p = dict(params) if params is not None else {}

        # Target Inputs / Operational Variables
        self.P_el_soll = 0.0  # W
        self.Q_soll = 0.0     # W
        self.temp = 293.15    # Ambient start (20°C) [K]
        self.P_el = 0.0       # Current actual electrical power [W]
        self.Q_ab = 0.0       # Current actual heat output extracted [W]
        self.time = 0.0       # Cumulative simulation time [s]
        self.fuel = 0.0       # Fuel mass flow rate [kg/s]

        # Thermal Fluid Circuit Boundaries
        self.mdot_H2O = 1.0                # Water mass flow rate [kg/s]
        self.T_vor = 80.0 + 273.15         # Supply temperature [K] (353.15 K)
        self.T_ruck = 90.0 + 273.15        # Return temperature [K] (363.15 K)
        self.time_stamp_load_change = -7200.0  # Allows immediate first setpoint change
        self.stop_time = -1e6

        # Operational Mode Flags
        self.status = False
        self.warming_up = False
        self.stopping = False
        self.ramp = False

        # Constant Thresholds & Defaults
        self.T_min = 1073.15      # 800°C threshold [K]
        self.heat_rate = 0.013     # K/s
        self.ramp_rate = 129.69    # W/s
        self.max_P_el = 500e3      # Default max power limit [W] before maps load

        # Dynamic Interpolators (loaded via load_maps)
        self.ramp_Pel_SOC_t = None
        self.ramp_Pel_MGT_t = None
        self.ramp_temp = None
        self.ramp_mdot = None
        self.time_to_start = 0.0

    def load_maps(
        self,
        path_to_ramp: str = "ramp.csv",
    ):
        """Loads transient preheating ramp data and sets plant boundaries."""
        try:
            df_ramp = pd.read_csv(path_to_ramp)
            self.time_to_start = float(np.array(df_ramp["time"])[-1])

            P_el_ramp_SOFC = np.array(df_ramp["P_el_SOFC"]) * 1e3
            P_el_ramp_MGT = np.array(df_ramp["P_el_MGT"]) * 1e3
            temp_ramp = np.array(df_ramp["temp"]) + 273.15
            fuel_ramp = np.array(df_ramp["mdot_NG"])
            time_ramp = np.array(df_ramp["time"])

            self.ramp_Pel_SOC_t = interp1d(time_ramp, P_el_ramp_SOFC, kind="linear", fill_value="extrapolate")
            self.ramp_Pel_MGT_t = interp1d(time_ramp, P_el_ramp_MGT, kind="linear", fill_value="extrapolate")
            self.ramp_temp = interp1d(time_ramp, temp_ramp, kind="linear", fill_value="extrapolate")
            self.ramp_mdot = interp1d(time_ramp, fuel_ramp, kind="linear", fill_value="extrapolate")

            self.max_P_el = float(max(P_el_ramp_SOFC) + max(P_el_ramp_MGT) - 40e3)
        except FileNotFoundError:
            # Fallback profiles for warming up if CSV is missing
            self.time_to_start = float(self.p.get("warmup_time_s", 600))
            self.ramp_Pel_SOC_t = lambda t: 0.0
            self.ramp_Pel_MGT_t = lambda t: 0.0
            self.ramp_temp = lambda t: 293.15 + (1100.0 - 293.15) * (t / max(self.time_to_start, 1.0))
            self.ramp_mdot = lambda t: 0.001

    def initialize(self, inputs: dict = None) -> dict:
        """FMU initialization entry point matching MockLEEOptimizationFMU."""
        if inputs is None:
            inputs = {}

        self.load_maps()

        # Handle initial thermal / fluid boundaries if provided
        self.T_vor = float(inputs.get("T_vor", self.T_vor))
        self.mdot_H2O = float(inputs.get("mdot_H2O", self.mdot_H2O))

        chp_on = inputs.get("chp_on", False)
        if chp_on:
            self.start_soc()

        return {
            "chp_enable": int(self.status or self.warming_up),
            "p_el_set_kw": round(self.P_el * 1e-3, 4),
            "q_th_set_kw": round(self.Q_ab * 1e-3, 4),
            "P_el_soll_kw": round(self.P_el_soll * 1e-3, 4),
            "Q_th_soll_kw": round(self.Q_soll * 1e-3, 4),
            "X_soll": int(self.status or self.warming_up),
            "mock_fmu_name": "Hybrid_SOFC",
            "debug_code": 0,
        }

    def set_P_el(self, P_el: float):
        """Enforces strict 2-hour localized cycling constraints for setpoint updates."""
        time_since_call = self.time - self.time_stamp_load_change
        if time_since_call >= 7200.0:
            self.time_stamp_load_change = self.time
            self.ramp = True
            P_el_safe = max(120e3, P_el)
            self.P_el_soll = min(P_el_safe, self.max_P_el)
        else:
            time_to_go = (7200.0 - time_since_call) / 3600.0
            print(f"Load change can only occur every 2 hours. Try again in {time_to_go:.2f} h")

    def start_soc(self):
        """Evaluates conditions to safely trigger preheating routines."""
        t_diff = abs(self.time - self.stop_time)
        if self.temp < self.T_min and t_diff > 6 * 3600:
            self.warming_up = True
            self.status = False

    def shutdown(self):
        """Triggers a controlled shutdown sequence."""
        self.stopping = True
        self.status = False
        self.warming_up = False
        self.stop_time = self.time

    def calc_load_change(self, t: float, P_start: float, P_end: float, c: float = 23.00, d: float = 0.1549) -> float:
        """Calculates dynamic power translation profiles via clamped logistic sigmoid expressions."""
        exp_term = c * (t - d)
        safe_exp_term = np.clip(exp_term, -700, 700)
        return P_end + np.divide(P_start - P_end, 1 + np.exp(safe_exp_term))

    def calc_fuel_consumption_stable(self, P_el: float) -> float:
        """Determines natural gas fuel consumption using a 3rd-order polynomial fit."""
        coefficients = [np.exp(-40.9518), -7.001e-13, 1.101e-7, 0.0017]
        return float(np.polyval(coefficients, P_el))

    def calc_Q_ab(self):
        """Calculates thermal heat output dynamically from system state variables."""
        cp_NG = 4778.0
        cp_H2O = 4200.0
        cp_air = 1097.09
        mdot_air = 0.35

        Q_ab_fuel = cp_NG * (self.temp - self.T_vor - 10.0) * self.fuel * 0.0
        Q_ab_air = cp_air * (300.0 + 273.15 - self.T_vor - 15.0) * mdot_air * 0.8
        self.Q_ab = Q_ab_fuel + Q_ab_air

        if self.mdot_H2O > 0:
            self.T_ruck = (self.Q_ab / (cp_H2O * self.mdot_H2O)) + self.T_vor

    def do_step(self, t: float, dt: float, inputs: dict = None) -> dict:
        """Executes a single simulation step forward by time `t` with resolution `dt`."""
        if inputs is None:
            inputs = {}

        dt = max(float(dt), 1.0)
        t = max(float(t), dt)

        # ------------------------------------------------------------------
        # 1. Process Input Commands and Restrictions
        # ------------------------------------------------------------------
        restriction = int(inputs.get("X_restriction", 0))
        chp_on = inputs.get("chp_on", inputs.get("chp_enable", False))

        # Check explicit setpoints provided in kW or W
        p_req_kw = inputs.get("P_el_soll_kw", inputs.get("p_el_set_kw", None))
        if p_req_kw is not None:
            p_req_w = float(p_req_kw) * 1e3
            if p_req_w != self.P_el_soll:
                self.set_P_el(p_req_w)

        if restriction:
            self.shutdown()
            debug_override = 190
        elif chp_on and not (self.status or self.warming_up):
            self.start_soc()
            debug_override = 0
        else:
            debug_override = 0

        # ------------------------------------------------------------------
        # 2. Advance Internal Thermodynamics Step-by-Step
        # ------------------------------------------------------------------
        for t_x in np.arange(0, t, dt):
            # Case A: Stable Power Generation Mode Active
            if self.status:
                self.P_el = self.calc_load_change(t_x, P_start=self.P_el, P_end=self.P_el_soll)
                self.fuel = self.calc_fuel_consumption_stable(self.P_el)
                self.calc_Q_ab()
                self.temp = 1100.0

            # Case B: Pre-heating Phase Active
            elif self.warming_up:
                self.P_el = float(self.ramp_Pel_SOC_t(t_x) + self.ramp_Pel_MGT_t(t_x))
                self.P_el = min(self.P_el, self.max_P_el)
                self.temp = float(self.ramp_temp(t_x))
                self.fuel = float(self.ramp_mdot(t_x))
                self.calc_Q_ab()
                if t_x >= self.time_to_start - dt:
                    self.warming_up = False
                    self.status = True
                    self.P_el_soll = self.P_el

            # Case C: Controlled Safety Cool-down Active
            elif self.stopping:
                if self.P_el > 0.0:
                    self.P_el = max(0.0, self.P_el - 7.67 * dt)
                if self.temp > 293.15:
                    self.temp = max(293.15, self.temp - (1.0 / 60.0) * dt)
                self.fuel = 0.0
                self.calc_Q_ab()

        self.time += t

        # ------------------------------------------------------------------
        # 3. Construct Output Dict Matching Mock Interface
        # ------------------------------------------------------------------
        p_el_kw = round(self.P_el * 1e-3, 4)
        q_th_kw = round(self.Q_ab * 1e-3, 4)
        chp_active = 1 if (self.status or self.warming_up) else 0

        return {
            # Partner-style key names
            "P_el_soll_kw": round(self.P_el_soll * 1e-3, 4),
            "Q_th_soll_kw": round(self.Q_soll * 1e-3, 4),
            "X_soll": chp_active,

            # Legacy key names
            "p_el_set_kw": p_el_kw,
            "q_th_set_kw": q_th_kw,
            "chp_enable": chp_active,

            # State & Physical outputs
            "T_SOFC": round(self.temp, 2),
            "mdot_NG": round(self.fuel, 6),
            "T_ruck": round(self.T_ruck, 2),

            # Diagnostics
            "debug_code": debug_override,
            "backend_id": 1,
            "lee_mock_active": 1,
        }


# =============================================================================
# INTEGRATION TESTING SUITE
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("--- Starting Hybrid_SOFC FMU Adapter Test ---")

    # Mock parameters matching config.py structure
    test_params = {
        "p_el_nom_kw": 300.0,
        "warmup_time_s": 600,
    }

    # 1. Instantiate module
    sofc = Hybrid_SOFC(params=test_params)

    # 2. Initialize module
    init_out = sofc.initialize(inputs={"chp_on": True, "T_vor": 353.15, "mdot_H2O": 1.0})
    print(f"Initialization Output: {init_out}")

    # Simulation setup
    dt = 60.0        # 1-minute steps
    step_time = 60.0 # Call step every 60 seconds
    total_hours = 10
    time_steps = int((total_hours * 3600) / step_time)

    # Arrays to store historical data for plotting
    time_hrs = []
    p_el_history = []
    q_th_history = []
    temp_history = []
    fuel_history = []

    # 3. Step Loop Execution
    for step in range(time_steps):
        current_time_s = step * step_time

        # Test setpoint update at 3 hours
        inputs = {"chp_on": True}
        if current_time_s == 3 * 3600:
            inputs["P_el_soll_kw"] = 250.0

        # Run step
        res = sofc.do_step(t=step_time, dt=dt, inputs=inputs)

        # Record metrics
        time_hrs.append(sofc.time / 3600.0)
        p_el_history.append(res["p_el_set_kw"])
        q_th_history.append(res["q_th_set_kw"])
        temp_history.append(res["T_SOFC"])
        fuel_history.append(res["mdot_NG"])

    print("--- Simulation Complete ---")

    # 4. Plot Results
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    axs[0].plot(time_hrs, p_el_history, label="P_el [kW]", color="tab:blue")
    axs[0].plot(time_hrs, q_th_history, label="Q_th [kW]", color="tab:orange")
    axs[0].set_ylabel("Power [kW]")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(time_hrs, np.array(temp_history) - 273.15, label="T_SOFC [°C]", color="tab:red")
    axs[1].set_ylabel("Temp [°C]")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(time_hrs, fuel_history, label="Fuel Mass Flow [kg/s]", color="tab:green")
    axs[2].set_ylabel("mdot [kg/s]")
    axs[2].set_xlabel("Time [h]")
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()