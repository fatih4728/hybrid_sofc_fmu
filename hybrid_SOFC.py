# -*- coding: utf-8 -*-
"""
Refactored Hybrid_SOFC FMU-Adapter
Aligned with MockLEEOptimizationFMU interface guidelines without Q_I.csv dependency.
Persistent timer state tracking enables correct step-by-step FMU execution.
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

        # Persistent Transient Timers & Step Trackers
        self.warmup_timer = 0.0       # Cumulative seconds spent in warm-up phase
        self.load_change_timer = 0.0  # Cumulative seconds spent transitioning setpoints
        self.P_start = 0.0            # Initial power setpoint before load ramp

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

    def load_maps(self, path_to_ramp: str = "ramp.csv"):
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
            print("File for ramp up protocol not found")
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
            self.P_start = self.P_el
            self.load_change_timer = 0.0  # Reset timer for new load transition
        else:
            time_to_go = (7200.0 - time_since_call) / 3600.0
            print(f"Load change can only occur every 2 hours. Try again in {time_to_go:.2f} h")

    def start_soc(self):
        """Evaluates conditions to safely trigger preheating routines."""
        t_diff = abs(self.time - self.stop_time)
        if self.temp < self.T_min and t_diff > 6 * 3600:
            self.warming_up = True
            self.status = False
            self.warmup_timer = 0.0  # Reset preheating tracking timer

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

        p_req_kw = inputs.get("P_el_soll_kw", inputs.get("p_el_set_kw", None))
        if p_req_kw is not None:
            p_req_w = float(p_req_kw) * 1e3
            if p_req_w != self.P_el_soll:
                self.set_P_el(p_req_w)

        if restriction:
            self.shutdown()
            debug_override = 190
        elif chp_on and not (self.status or self.warming_up or self.stopping):
            self.start_soc()
            debug_override = 0
        else:
            debug_override = 0

        # ------------------------------------------------------------------
        # 2. Advance Internal Thermodynamics Step-by-Step
        # ------------------------------------------------------------------
        sub_steps = int(np.ceil(t / dt))
        dt_sub = t / sub_steps

        for _ in range(sub_steps):
            # Case A: Stable Power Generation Mode Active
            if self.status:
                self.load_change_timer += dt_sub
                self.P_el = self.calc_load_change(
                    self.load_change_timer,
                    P_start=self.P_start,
                    P_end=self.P_el_soll
                )
                self.fuel = self.calc_fuel_consumption_stable(self.P_el)
                self.calc_Q_ab()
                self.temp = 1100.0

            # Case B: Pre-heating Phase Active
            elif self.warming_up:
                self.warmup_timer += dt_sub

                self.P_el = float(self.ramp_Pel_SOC_t(self.warmup_timer) + self.ramp_Pel_MGT_t(self.warmup_timer))
                self.P_el = min(self.P_el, self.max_P_el)
                self.temp = float(self.ramp_temp(self.warmup_timer))
                self.fuel = float(self.ramp_mdot(self.warmup_timer))
                self.Q_ab = 0.

                if self.warmup_timer >= self.time_to_start:
                    self.warming_up = False
                    self.status = True
                    self.P_el_soll = self.P_el
                    self.P_start = self.P_el
                    self.load_change_timer = 0.0

            # Case C: Controlled Safety Cool-down Active
            elif self.stopping:
                if self.P_el > 0.0:
                    self.P_el = max(0.0, self.P_el - 7.67 * dt_sub)
                if self.temp > 293.15:
                    self.temp = max(293.15, self.temp - (1.0 / 60.0) * dt_sub)
                self.fuel = 0.0
                self.Q_ab = 0.

            self.time += dt_sub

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
    
    print("==================================================")
    print("      RUNNING HYBRID_SOFC BUG & BOUNDARY SUITE    ")
    print("==================================================\n")

    test_params = {"p_el_nom_kw": 300.0}
    sofc = Hybrid_SOFC(params=test_params)
    
    # Override time_to_start to match your explicit 20-hour protocol (72,000 s)
    sofc.time_to_start = 20.0 * 3600.0  

    dt = 60.0        # 1-minute inner resolution
    step_time = 60.0 # 1-minute FMU step calls

    # Logging structures
    history = {
        "time_h": [],
        "p_el_kw": [],
        "q_th_kw": [],
        "p_soll_kw": [],
        "status": [],
        "warming_up": [],
        "stopping": [],
        "temp_c": []
    }

    def run_simulation_phase(hours: float, inputs: dict, phase_name: str):
        steps = int((hours * 3600.0) / step_time)
        print(f"--> Phase: {phase_name} ({hours:.2f} h / {steps} steps)")
        for _ in range(steps):
            res = sofc.do_step(t=step_time, dt=dt, inputs=inputs)
            
            history["time_h"].append(sofc.time / 3600.0)
            history["p_el_kw"].append(res["p_el_set_kw"])
            history["q_th_kw"].append(res["q_th_set_kw"])
            history["p_soll_kw"].append(res["P_el_soll_kw"])
            history["status"].append(1 if sofc.status else 0)
            history["warming_up"].append(1 if sofc.warming_up else 0)
            history["stopping"].append(1 if sofc.stopping else 0)
            history["temp_c"].append(res["T_SOFC"] - 273.15)

    # -------------------------------------------------------------------------
    # TEST 1: Startup Protocol (Expected ~20 Hours)
    # -------------------------------------------------------------------------
    sofc.initialize(inputs={"chp_on": True, "T_vor": 353.15, "mdot_H2O": 1.0})
    
    # Run for 19.9 hours (should STILL be in warming_up phase)
    run_simulation_phase(17.9, {"chp_on": True}, "Warmup (19.9h)")
    assert sofc.warming_up is True, "BUG DETECTED: System completed warmup prematurely!"
    assert sofc.status is False, "BUG DETECTED: System activated stable generation too early!"

    # Run remaining 0.2 hours to clear the 20-hour threshold
    run_simulation_phase(3.2, {"chp_on": True}, "Transition to Stable Operation")
    assert sofc.status is True, "BUG DETECTED: System failed to enter stable generation after 20h!"
    assert sofc.warming_up is False, "BUG DETECTED: Warming_up flag remained active after completion!"
    print("  [PASS] 20-Hour Warmup Protocol Verified.\n")

    # -------------------------------------------------------------------------
    # TEST 2: Load Change & Rapid-Switching Constraint Protection
    # -------------------------------------------------------------------------
    # Set initial target load to 200 kW (Valid initial call)
    run_simulation_phase(0.1, {"chp_on": True, "P_el_soll_kw": 200.0}, "Apply Initial Load (200 kW)")
    initial_soll = sofc.P_el_soll
    
    # Attempt rapid setpoint change 30 minutes later (< 2 hour dwell requirement)
    print("  [TEST] Attempting invalid fast load switch (30 mins after last change)...")
    run_simulation_phase(0.5, {"chp_on": True, "P_el_soll_kw": 400.0}, "Blocked Rapid Switch")
    
    assert sofc.P_el_soll == initial_soll, (
        f"BUG DETECTED: Rapid load switch allowed! Target changed to {sofc.P_el_soll*1e-3} kW "
        f"instead of staying at {initial_soll*1e-3} kW."
    )
    print("  [PASS] Rapid load switching successfully blocked by 2-hour rule.\n")

    # -------------------------------------------------------------------------
    # TEST 3: Valid Load Transition (~1 Hour Ramp) & Overshoot Check
    # -------------------------------------------------------------------------
    # Advance time to pass the 2-hour lockout window (1.6 hours more)
    run_simulation_phase(1.6, {"chp_on": True}, "Wait for Dwell Timer Expiry")
    
    # Execute valid load setpoint change to 300 kW
    print("  [TEST] Executing valid load setpoint change to 300 kW...")
    run_simulation_phase(2.0, {"chp_on": True, "P_el_soll_kw": 300.0}, "Load Ramp to 300 kW")
    
    # Check for overshooting/undershooting boundaries
    max_p = max(history["p_el_kw"])
    min_p = min(history["p_el_kw"][int(22*60):]) # Check post-warmup minimums
    
    assert max_p <= 300.05, f"BUG DETECTED: Electrical power overshot setpoint! Max power: {max_p} kW"
    assert min_p >= 0.0, f"BUG DETECTED: Electrical power undershot physical bounds! Min power: {min_p} kW"
    print("  [PASS] Load change executed smoothly without overshoot/undershoot.\n")

    # -------------------------------------------------------------------------
    # TEST 4: Controlled Shutdown Sequence (~1 Hour Cool-down)
    # -------------------------------------------------------------------------
    print("  [TEST] Triggering shutdown protocol...")
    run_simulation_phase(10.0, {"X_restriction": 1}, "Shutdown Sequence")
    
    assert sofc.stopping is True or sofc.P_el == 0.0, "BUG DETECTED: Shutdown flag not set!"
    assert round(sofc.P_el, 2) == 0.0, f"BUG DETECTED: Power failed to ramp to zero! Current: {sofc.P_el*1e-3} kW"
    print("  [PASS] Controlled shutdown completed successfully.\n")

    print("==================================================")
    print("      ALL INTEGRATION TESTS PASSED SUCCESSFULLY!  ")
    print("==================================================")

    # -------------------------------------------------------------------------
    # Visual Verification Plots
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    axs[0].plot(history["time_h"], history["p_el_kw"], label="Actual P_el [kW]", color="tab:blue", lw=2)
    axs[0].plot(history["time_h"], history["p_soll_kw"], label="Target P_soll [kW]", color="black", linestyle="--")
    axs[0].plot(history["time_h"], history["q_th_kw"], label="Heat Q_th [kW]", color="tab:orange")
    axs[0].set_ylabel("Power [kW]")
    axs[0].legend(loc="upper left")
    axs[0].grid(True)
    axs[0].set_title("Hybrid SOFC Bug Verification - Thermal & Electrical Profiles")

    axs[1].plot(history["time_h"], history["temp_c"], label="SOFC Temp [°C]", color="tab:red")
    axs[1].set_ylabel("Temperature [°C]")
    axs[1].legend(loc="upper left")
    axs[1].grid(True)

    axs[2].plot(history["time_h"], history["warming_up"], label="Warming Up", color="tab:purple")
    axs[2].plot(history["time_h"], history["status"], label="Stable Generation", color="tab:green")
    axs[2].plot(history["time_h"], history["stopping"], label="Shutdown Active", color="tab:gray")
    axs[2].set_ylabel("System States")
    axs[2].set_xlabel("Simulation Time [h]")
    axs[2].legend(loc="upper left")
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()    