# -*- coding: utf-8 -*-
"""
Created on Thu May 21 15:49:02 2026

@author: smfadurm
"""


import numpy as np
import matplotlib.pyplot as plt
import cantera as ct
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.interpolate import interp1d

P_el, m_H2 = np.loadtxt("P_mH2.csv")
map_Pel_mH2 = interp1d(P_el, m_H2, kind='cubic')  
# def map_Pel_mH2()

Q_ab, m_H2 = np.loadtxt("Q_mH2.csv")
map_Qab_mH2 = interp1d(Q_ab, m_H2, kind='cubic')  


P_test = np.linspace(0., 220e3)
Q_test = np.linspace(0., 150e3)

plt.plot(m_H2 * 3600, P_el *1e-3)
plt.plot(map_Pel_mH2(P_test)*3600, P_test*1e-3, '--')
plt.plot(map_Qab_mH2(Q_test)*3600, Q_test*1e-3, '--')


def m_res_fc(mdot_H2_rxn, u_f, x_H2):
    M_H2 = 0.002
    M_H2O = 0.018
    
    u_f_safe = max(u_f, 0.1)
    u_f_safe = min(u_f_safe, 1.0)
    mdot_H2_fresh = mdot_H2_rxn
    mdot_H2_out = mdot_H2_fresh * (1-u_f_safe)
    mdot_H2O_rxn = mdot_H2_rxn / M_H2 * M_H2O
        
    return np.array([mdot_H2_fresh,
                     mdot_H2_out,
                     mdot_H2O_rxn])


def solve_m_recir_fc(x, mdot_H2_rxn, u_f, x_H2):
    M_H2 = 0.002
    M_H2O = 0.018
        
    (mdot_H2_fresh,
     mdot_H2_out,
     mdot_H2O_rxn
     ) = m_res_fc(mdot_H2_rxn,u_f, x_H2)
    
    mdot_H2_cycle, mdot_H2O_out = x
    mdot_H2O_cycle = mdot_H2_cycle * (1-x_H2) * M_H2O / M_H2
    
    f1 = mdot_H2_fresh - mdot_H2_rxn - mdot_H2_out + mdot_H2_cycle
    f2 = - mdot_H2O_cycle + mdot_H2O_rxn - mdot_H2O_out
    
    return np.array([f1, f2])


P_op = 100e3
x0 = [0.1*1e-3, 0.1*1e-3]
u_f = 0.3
x_H2 = 0.9
res = fsolve(solve_m_recir_fc, x0, args=(map_Pel_mH2(P_op),u_f, x_H2))
recy_rate = res[0] / map_Pel_mH2(P_op)

m_all = m_res_fc(map_Pel_mH2(P_op),u_f, x_H2)


print(f"The hydrogen mass flow from the reaction is {map_Pel_mH2(P_op)*3600:.3}")
print(f"The water mass flow from the reaction is {m_all[2]*3600:.3}")

print(f"The hydrogen mass flow from the recirculation is {res[0]*3600:.3}")

print(f"The water mass flow exiting is {res[1]*3600:.3}")
print(f"The hydrogen mass flow entering is {m_all[0]*3600:.3}")
print(f"The hydrogen mass flow exiting is {m_all[1]*3600:.3}")

print(f"The recirculation rate is {recy_rate*100:.1f} %")







