# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 14:39:10 2026

@author: smfadurm
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

load_switch = pd.read_excel("exp_data.xlsx", sheet_name="Hybrid100to50",
                            header=0, skiprows=[1])

time = np.array(load_switch["time"])
P_el_SOFC = np.array(load_switch["SOFC DC power"])
P_el_MGT = np.array(load_switch["MGT net power"])
mdot_NG = np.array(load_switch["total fuel"])
time_sec = time*3600.
dt = time[1:] - time[0:-1]
total_time = len(time)*np.average(dt)
time_corr = np.linspace(0, total_time, len(time))


load_change_start = 122
load_change_end = 137
load_change_Pel = P_el_SOFC[load_change_start:load_change_end]
load_change_time = time_corr[load_change_start:load_change_end]
plt.figure()
plt.plot(load_change_time, load_change_Pel, label='exp')
plt.legend()


def fit_load_change(t, a = 200, b=300, c=23.00, d=0.1549):
    return a + np.divide(b-a,1 + np.exp(c*(t-d)))

popt, pcov = curve_fit(fit_load_change, 
                       time, 
                       P_el_SOFC)

def fit_mdot_NG(t, a, b, c, d):
    # return a*t**3 + b*t**2 + c*t + d
    # return a*np.sin(t*b) + c*t + d
    return a + np.divide(b-a,1 + np.exp(c*(t-d)))

popt2, pcov2 = curve_fit(fit_mdot_NG, 
                       time, 
                       mdot_NG)
a, b, c, d = popt2
fitted_mdot_NG = fit_mdot_NG(time, a, b, c, d)

# plt.plot(load_change_time,
#          fit_load_change(load_change_time, popt[0], popt[1]),
#          label="sim")

print(f"The load change rate is {popt[0]} kW/h")
print(f"or {popt[0]/3600:.5f} kW/s")


df = pd.DataFrame({
    "time": time,
    "P_el_SOFC": P_el_SOFC,
    "P_el_MGT": P_el_MGT,
    "mdot_NG":fitted_mdot_NG
})

df.to_csv("load.csv", index=False)


# %%
# power plots over time

# plt.figure()
# plt.plot(time_corr, P_el_SOFC, label="SOFC")
# plt.plot(time_corr, fit_load_change(time),
#          '--')
# plt.plot(time_corr, P_el_MGT, label="MGT")
# plt.legend()
# plt.xlabel("time / h")
# plt.ylabel("P_el / kW")
# plt.xlim([0, 1500])



# %%
fig, ax1 = plt.subplots()


ax1.plot(time, P_el_SOFC, label="SOFC")

ax1.plot(time, P_el_SOFC, label="SOFC")
ax1.plot(time, P_el_MGT, label="MGT")
ax1.set_xlabel("time / h")
ax1.set_ylabel("P_el / kW")

ax2 = ax1.twinx()
# ax2.plot(time, mdot_NG, label="mdot_NG", color="grey")
ax2.plot(time, fitted_mdot_NG, label="mdot_NG", color="k")
fitted_mdot_NG
ax2.set_ylabel("kg/s")
ax2.set_ylim([0, 0.01])

# Combine legends from both axes into one
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

# %%

plt.figure()
P_el_tot = (P_el_SOFC+P_el_MGT)*1e3
P_el_tot[0] = 0.
fitted_mdot_NG[0] = 0.
plt.plot(P_el_tot, fitted_mdot_NG, "^")
plt.ylabel("mdot NG / kg/s")
plt.xlabel("P_el / kW")

def fuel_consumption(P_el, 
                     a = -40.9518, b=-7.001e-13, c = 1.101e-7, d=2.389e-20):
    # return np.exp(a)*P_el**3. + b*P_el**2 + c*P_el + d
    return np.exp(a)*P_el**3. + b*P_el**2 + c*P_el + d


popt3, pcov3 = curve_fit(fuel_consumption, P_el_tot, fitted_mdot_NG)


P_el_plot = np.linspace(0, 230e3, 25)
fuel_cons_curvefit = fuel_consumption(P_el_plot, popt3[0], popt3[1],popt3[2],popt3[3])
plt.plot(P_el_plot, fuel_cons_curvefit,
         "s")
plt.plot(P_el_tot, 
         fitted_mdot_NG,
         "^")
plt.xlim([200e3, 250e3])
plt.ylim(bottom=0.)



