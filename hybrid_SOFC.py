# -*- coding: utf-8 -*-
"""
Created on Thu Jun 11 20:48:02 2026

@author: smfadurm
"""

import pandas as pd

class Hybrid_SOFC:
    
    def __init__(self):
        
        # input
        self.P_el_soll = 0.
        self.Q_soll = 0.
        self.T_vor = 0.
        
        # init
        self.temp = 293.15
        self.P_el = 0.
        self.Q_ab = 0.
        self.time = 0.
        self.T_vor = 60 + 273.15
        self.T_ruck = 60 + 273.15
        self.time_stamp_load_change = 0.
        
        
        # definitions
        self.status = False
        self.warming_up = True
        self.stopping = False
        self.T_min = 1073.15
        self.heat_rate  = 0.013                # K/s
        self.ramp_rate  = 129.69    # W/s  (1 kW/min)
    

        # save results
        self.P_el_arr = []
        self.mdot_H2_arr = []
        self.Q_ab_arr = []
        self.T_sofc_arr = []
        self.fuel_consumption_arr = []
        self.T_ruck_arr = []
        

    def load_maps(self, 
                  path_to_P_el = "P_I.csv",
                  path_to_Q_ab = "Q_I.csv"):
        
        M_H2 = 0.002
        M_H2O = 0.018        
        faraday = 96485.33212331001

        P_el, current = np.loadtxt(path_to_P_el)
        Q_ab, current = np.loadtxt(path_to_Q_ab)

        J_H2 = - current / faraday / 2  # check
        mdot_H2_reac = J_H2 / M_H2
        mdot_H2_consumed = abs(mdot_H2_reac)
        # J_H2O = current / faraday / 2 
        # mdot_H2O_reac = J_H2O / M_H2O
        # u_f = 0.5
        # mdot_H2_out = mdot_H2_fresh * (1-u_f)

        self.P_el_from_Q_ab = interp1d(Q_ab, P_el,   
                                    kind='cubic')

        # read max P_el from here
        
        
        # read ramp up
        df_ramp = pd.read_csv("ramp.csv")
        self.time_to_start = np.array(df_ramp["time"])[-1]
        P_el_ramp_SOFC = np.array(df_ramp["P_el_SOFC"])*1e3
        P_el_ramp_MGT = np.array(df_ramp["P_el_MGT"])*1e3
        temp_ramp = np.array(df_ramp["temp"])+273.15
        temp_ramp = np.array(df_ramp["temp"])+273.15
        fuel_ramp = np.array(df_ramp["mdot_NG"])
        time_ramp = np.array(df_ramp["time"])
        # create maps
        self.ramp_Pel_SOC_t = interp1d(time_ramp, P_el_ramp_SOFC,   
                                    kind='linear')
        self.ramp_Pel_MGT_t = interp1d(time_ramp, P_el_ramp_MGT,   
                                    kind='linear')
        self.ramp_temp = interp1d(time_ramp, temp_ramp,   
                                    kind='linear')
        self.ramp_mdot = interp1d(time_ramp, fuel_ramp,   
                                    kind='linear')
        
        # self.ramp_Pel_SOC_t = interp1d(P_el, mdot_H2_consumed,  
                                    # kind='cubic')  
        self.max_P_el = max(P_el_ramp_SOFC) + max(P_el_ramp_MGT)
        
    def set_P_el(self, P_el):
        time_since_call = self.time - self.time_stamp_load_change 
        if  time_since_call > 140.:
            self.time_stamp_load_change = self.time
            self.ramp = True
            P_el_safe = max(120e3, P_el)
            self.P_el_soll = min(P_el_safe, self.max_P_el)
        else: 
            print("Load change can only occur every 2 hours")
            time_to_go = (120 - time_since_call) / 60
            print(f"Try again in {time_to_go} h")
            self.P_el_soll = self.P_el_soll
            self.ramp = True

            
    def init_heating(self, T_vor, mdot_H2O):
        self.T_vor = T_vor
        self.mdot_H2O = mdot_H2O
    
    def set_Q_ab(self, Q_ab):
        Q_ab_safe = min(Q_ab, 300e3)
        self.Q_ab = max(Q_ab_safe, 0)
        self.P_el_soll = self.P_el_from_Q_ab(self.Q_ab)
        
    def set_T_vor(self, T_vor):
        self.T_vor = T_vor
        

    def start_soc(self):
        self.load_maps()
        if self.temp < self.T_min:
            self.warming_up = True
            self.status     = False
            
    def shutdown(self):
        self.stopping = True
        self.status = False
        self.warming_up = False

    def calc_load_change(self, t, P_start, P_end, c=23.00, d=0.1549):
        exp_term = c*(t-d)
        return P_end + np.divide(P_start-P_end,1 + np.exp(exp_term))

    def calc_fuel_consumption(self, P_el,
                              a = -40.9518, b=-7.001e-13, c = 1.101e-7, d=2.389e-20):
       # return np.exp(a)*P_el**3. + b*P_el**2 + c*P_el + d
        P_el = np.array(P_el)
        return np.exp(a)*P_el**3 + b*P_el**2 + c*P_el + d


    def calc_Q_ab(self):
        cp_NG = 4778.
        cp_H2O = 4200.
        cp_air = 1097.09
        mdot_air = 0.35
        Q_ab_fuel = cp_NG * (self.temp - self.T_vor - 10) * self.fuel *0.
        Q_ab_air = cp_air * (300+273 - self.T_vor - 15) * mdot_air * 0.8
        self.Q_ab = Q_ab_fuel + Q_ab_air
        
        self.T_ruck = self.Q_ab/cp_H2O/self.mdot_H2O + self.T_vor

    def do_step(self, t, dt):
        
        self.time += t
        dt = max(dt, 0)
        
        if t < dt:
            t == dt
            
        # while self.time < t:
        dt_sim = dt
        for t_x in np.arange(0, t, dt_sim):
            # operation, if turned on and warmed up
            if self.status:
                self.P_el = self.calc_load_change(t_x, P_start=self.P_el,
                                                  P_end=self.P_el_soll)
                self.fuel = self.calc_fuel_consumption(self.P_el)    
                self.calc_Q_ab()
                self.temp = 1100.
            
            if self.warming_up:
                # self.temp += self.heat_rate
                self.P_el = self.ramp_Pel_SOC_t(t_x) + self.ramp_Pel_MGT_t(t_x)
                self.temp = self.ramp_temp(t_x)
                self.fuel = self.ramp_mdot(t_x)    
                if t_x >= self.time_to_start - dt_sim:
                    self.warming_up = False
                    self.status     = True
                    self.P_el_soll = self.P_el
                
            if self.stopping:
                if self.P_el > 0.:
                    self.P_el -= 7.67 * dt
                if self.temp > 293.:
                    self.temp -= 1/60 * dt
            
            if t_x % dt == 0:
                self.fuel_consumption_arr.append(self.fuel)
                self.P_el_arr.append(self.P_el)
                self.Q_ab_arr.append(self.Q_ab)
                self.T_sofc_arr.append(self.temp)
                self.T_ruck_arr.append(self.T_ruck)
                

        self.results = {"P_el":self.P_el_arr,
               "mdot_H2":self.mdot_H2_arr,
               "Q_ab":self.Q_ab_arr,
               "T_SOFC":self.T_sofc_arr,
               "mdot_NG":self.fuel_consumption_arr,
               "T_ruck":self.T_ruck_arr
               }
        return self.results
        

if __name__=="__main__":
    
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.interpolate import interp1d

    t_sim_step = 20 * 3600
    t_sim_start = 20 * 3600
    dt_min = 1 * 60
    
    # define the object. Only do once.
    Hybrid_SOFC = Hybrid_SOFC()
    
    # start the SOFC. 
    Hybrid_SOFC.start_soc()
    Hybrid_SOFC.init_heating(60+273.15, 1.)
    
    # run the sim and increase the power
    Hybrid_SOFC.do_step(t_sim_start, dt_min)

    # Hybrid_SOFC.set_P_el(180e3)
    Hybrid_SOFC.set_P_el(300e3)
    Hybrid_SOFC.do_step(t_sim_step, dt_min)
    # Hybrid_SOFC.set_P_el(100e3)
    # Hybrid_SOFC.do_step(t_sim_step, dt_min)
    Hybrid_SOFC.shutdown()
    Hybrid_SOFC.do_step(t_sim_step, dt_min)
    # Hybrid_SOFC.set_P_el(100e3)
    # res = Hybrid_SOFC.do_step(120, dt_min)
    # Hybrid_SOFC.set_P_el(300e3)
    # res = Hybrid_SOFC.do_step(120, dt_min)

    res = Hybrid_SOFC.results
    time_arr = np.arange(0, Hybrid_SOFC.time, dt_min)
    plt.plot(time_arr/3600, np.array(res["P_el"])*1e-3, '-s', label="P_el")
    plt.plot(time_arr/3600, np.array(res["Q_ab"])*1e-3, '-s', label="Q_ab")
    plt.legend()
    plt.xlabel("time / h")
    plt.ylabel("P_el / kW")

    # plt.figure()
    # plt.plot(time_arr/3600, np.array(res["T_ruck"])-273.15, '-s', label="P_el")
    # plt.legend()
    # plt.xlabel("time / h")
    # plt.ylabel("Temp / °C")


# %% fuel consumption
    # plt.figure()
    # plt.plot(time_arr/3600, res["mdot_NG"], '-s', label="NG")
    # plt.legend()
    # plt.ylim(bottom=0)
    # plt.xlim(left=0)
    # plt.xlabel("time / h")
    # plt.ylabel("mdot / kg/s")

# %% Temp
    plt.figure()
    plt.plot(time_arr/3600, np.array(res["T_SOFC"]) - 273.15, '-s')
    plt.legend()
    plt.xlabel("time / h")
    plt.ylabel("Temp / °C")

   

# %% Mdot
    # plt.figure()
    # plt.plot(abs(mdot_H2_reac/3600), P_el*1e-3, label="P_el")
    # plt.plot(abs(mdot_H2_reac/3600), Q_ab*1e-3, label="Q_ab")
    # plt.xlabel(r"$m_{H_2}$ / kgh$^{-1}$")
    # plt.ylabel(r"P / kW")






























