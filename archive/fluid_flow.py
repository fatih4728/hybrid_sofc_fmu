# -*- coding: utf-8 -*-
"""
Created on Thu May 21 11:08:39 2026

@author: smfadurm
"""


import numpy as np
import matplotlib.pyplot as plt
import cantera as ct
from scipy.integrate import solve_ivp



P_el = 100e3

def sofc_ode(t, state, params):
    
    ndot_H2_fresh  = params[0]
    R_f = params[1]
    I = params[2]
    safe_Rf = min(R_f, 0.95)   # avoid /0 at R_f=1

    ndot_H2_recirc  = safe_Rf * ndot_H2_fresh
    ndot_H2_in = ndot_H2_fresh  + ndot_H2_recirc
    ndot_H2_rxn = I / (2.0 * ct.faraday*1e-3)   # mol/s of H2 consumed
    ndot_H2_out = ndot_H2_in - ndot_H2_recirc
    
    dn_H2_dt = ndot_H2_in - ndot_H2_rxn - ndot_H2_out
    return np.array(dn_H2_dt)


u_f = 0.5
r_rec = 0.5
ndot_H2_fresh = 0.01
I = 1e4
params = np.array([ndot_H2_fresh, r_rec, I])
t0 = 0.
t1 = 3600.
t_arr = np.linspace(t0, t1)
res = solve_ivp(sofc_ode, [t0, t1], [0.1], args=(params, ),
                t_eval=t_arr)

n_H2_an = res.y[0]

plt.plot(t_arr, n_H2_an)
plt.xlabel('time / s')
plt.ylabel('n / mol')





























