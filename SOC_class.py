

class SocPythonSlave:
    """
    Reversible Solid Oxide Cell (rSOC) FMU — Fuel Cell mode only.

    Inputs
    ------
    P_el            : float  [W]    Demanded electrical output power (0 – 300 kW)

    Outputs
    -------
    P_el            : float  [W]    Actual electrical output power (ramp-limited)
    m_H2_consumed   : float  [kg/s] Hydrogen mass-flow consumed
    """

    author      = "Fatih Durmus"
    description = "rSOC – reversible Solid Oxide Cell, fuel-cell operating mode"

    # ------------------------------------------------------------------ #
    # Physical constants                                                 #
    # ------------------------------------------------------------------ #
    LHV_H2     = 120.0e6   # J/kg  Lower Heating Value of hydrogen
    R          = 8.314     # J/(mol·K)
    F          = 96485.0   # C/mol  Farday constant
    n_e        = 2         # electrons transferred per H2 molecule

    def __init__(self, 
                 P_el_setpoint, 
                 T_rucklauf, **kwargs):

        # ── Settable parameters ──────────────────────────────────────── #
        self.P_max      = 300.e3          # W
        self.ramp_rate  = 1000.0 / 60.0    # W/s  (1 kW/min)
        self.eta_el     = 0.55               # –
        self.n_cells    = 80                 # –
        self.cell_area  = 0.01              # m²
        self.T_min      = 1073.15            # K  (800 °C)
        self.T_ambient  = 293.15             # K  (20 °C)
        self.heat_rate  = 1.0                # K/s

        # ── Cleaned Inputs ───────────────────────────────────────────── #
        self.P_el_setpoint = P_el_setpoint    # W (Demanded input power)
        self.T_rucklauf = T_rucklauf

        # ── Cleaned Outputs ──────────────────────────────────────────── #
        self.P_el = 0.0                     # W (Actual tracked power output)

        self.m_H2_consumed = 0.0            # kg/s

        # ── Internal States (Unregistered from FMI) ──────────────────── #
        self.voltage    = 0.0               # V
        self.current    = 0.0               # A
        self.temp       = self.T_ambient    # K
        self.status     = False             # operational flag
        self.warming_up = False             # cold-start flag

    # We use a custom property so the FMI environment can write to 
    # the 'P_el' input variable without overwriting our 'P_el' output.
    def P_el_in(self):
        return self.P_el_setpoint


    # ------------------------------------------------------------------ #
    # Cold-start sequence                                                #
    # ------------------------------------------------------------------ #
    def start_soc(self):
        if self.temp < self.T_min:
            self.warming_up = True
            self.status     = False

    # ------------------------------------------------------------------ #
    # Electrochemical helpers                                            #
    # ------------------------------------------------------------------ #
    def _nernst_voltage(self) -> float:
        import math
        E0     = 1.229              # V  standard potential at 25 °C
        dE_dT  = -0.000846          # V/K  temperature coefficient (approximate)
        E_rev  = E0 + dE_dT * (self.temp - 298.15)

        p_H2   = 1.0
        p_O2   = 0.21
        p_H2O  = 0.03
        E_nernst = E_rev + (self.R * self.temp) / (self.n_e * self.F) \
                   * math.log(p_H2 * math.sqrt(p_O2) / p_H2O)
        return E_nernst

    def _stack_voltage(self, current: float) -> float:
        E_nernst   = self._nernst_voltage()
        R_ohmic    = 0.05           # Ω·cm²
        j          = current / (self.cell_area * 1e4)   # A/cm²
        eta_ohmic  = j * R_ohmic
        eta_act    = 0.05 * j       

        V_cell     = max(0.0, E_nernst - eta_ohmic - eta_act)
        return V_cell * self.n_cells

    def _compute_electrical_state(self, P_actual: float):
        if P_actual <= 0.0:
            self.voltage  = self._stack_voltage(0.0)
            self.current  = 0.0
            self.m_H2_consumed  = 0.0
            return

        # Bisection: find I such that V(I)*I == P_actual
        I_lo, I_hi = 0.0, P_actual / 0.5     
        for _ in range(40):
            I_mid = 0.5 * (I_lo + I_hi)
            V_mid = self._stack_voltage(I_mid)
            if V_mid * I_mid < P_actual:
                I_lo = I_mid
            else:
                I_hi = I_mid

        self.current  = 0.5 * (I_lo + I_hi)
        self.voltage  = self._stack_voltage(self.current)

        # Hydrogen consumption from Faraday's law
        M_H2          = 2.016e-3    # kg/mol
        I_per_cell    = self.current  
        mol_H2_s      = I_per_cell * self.n_cells / (self.n_e * self.F)
        self.m_H2_consumed  = mol_H2_s * M_H2


    def do_step(self, current_time: float, step_size: float) -> bool:
        dt = step_size

        # ── 1. Cold-start heating ──────────────────────────────────────
        if self.warming_up:
            self.temp += self.heat_rate * dt
            if self.temp >= self.T_min:
                self.temp       = self.T_min
                self.warming_up = False
                self.status     = True
            # No power output while heating
            self.P_el      = 0.0
            self.m_H2_consumed   = 0.0
            self.current   = 0.0
            self.voltage   = 0.0
            return True

        # ── 2. Guard: only operate above T_min ────────────────────────
        if self.temp < self.T_min:
            self.status  = False
            self.P_el    = 0.0
            self.m_H2_consumed = 0.0
            return True

        self.status = True

        # ── 3. Clamp and ramp-limit the setpoint ──────────────────────
        P_setpoint_clamped = max(0.0, min(self.P_el_setpoint, self.P_max))

        delta_max = self.ramp_rate * dt
        delta     = P_setpoint_clamped - self.P_el
        delta     = max(-delta_max, min(delta, delta_max))   
        self.P_el += delta

        # Safety clamp after ramp
        self.P_el = max(0.0, min(self.P_el, self.P_max))

        # ── 4. Electrical & hydrogen state ────────────────────────────
        self._compute_electrical_state(self.P_el)

        # ── 5. Simple thermal model ───────────────────────────────────
        T_steady = self.T_min + 30.0 * (self.P_el / self.P_max)  
        tau_th   = 600.0                                          
        self.temp += (T_steady - self.temp) / tau_th * dt

        return True
    
        
    
if __name__ == "__main__":
    
    P_el_setpoint = 150e3
    T_ruck = 80 + 273.15
    P_el_t = []
    soc = SocPythonSlave(P_el_setpoint = P_el_setpoint,
                              T_rucklauf = T_ruck)
    P_el_t.append(soc.P_el)
    soc.start_soc()
    
    
    
    
    soc.do_step(10000, 10)
    P_el_t.append(soc.P_el)
