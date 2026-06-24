# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 14:39:10 2026

@author: smfadurm
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

load_switch = pd.read_excel("exp_data.xlsx", sheet_name="Hybrid Startup",
                            header=0, skiprows=[1], nrows=1164)

time = np.array(load_switch["time"])
mdot_NG = np.array(load_switch["total fuel mass"])
P_el_SOFC = np.array(load_switch["SOFC DC power"])
P_el_MGT = np.array(load_switch["MGT net power"])
temp = np.array(load_switch["Stack Temperature (center)"])
time *= 3600.

# np.savetxt("ramp_Pel_SOFC.csv", [time, P_el_SOFC],
#            header=["time\n P_el"])
# np.savetxt("ramp_mdot_NG.csv", [time, mdot_NG])
# np.savetxt("ramp_P_el_MGT.csv", [time, P_el_MGT])


df = pd.DataFrame({
    "time": time,
    "P_el_SOFC": P_el_SOFC,
    "P_el_MGT": P_el_MGT,
    "mdot_NG":mdot_NG,
    "temp":temp
})

df.to_csv("ramp.csv", index=False)

    
test_file = pd.read_csv("ramp.csv")

time_to_ramp_SOFC = time[972]
time_to_ramp_MGT_5kW = time[83]
time_to_ramp_MGT_30kW = time[360] 
time_to_full_load = time[1163]

# def fit_load_change(t, m, b):
#     return m*t + b

# popt, pcov = curve_fit(fit_load_change, 
#                        load_change_time, 
#                        load_change_Pel)

# plt.plot(load_change_time,
#          fit_load_change(load_change_time, popt[0], popt[1]),
#          label="sim")

# print(f"The load change rate is {popt[0]} kW/h")
# print(f"or {popt[0]/3600:.5f} kW/s")


# %%
# power plots over time

fig, ax1 = plt.subplots()

# ax1.plot(time, P_el_SOFC, label="SOFC")
ax1.plot(time, P_el_SOFC, label="SOFC")
ax1.plot(time, P_el_MGT, label="MGT")
ax1.set_xlabel("time / h")
ax1.set_ylabel("P_el / kW")

ax2 = ax1.twinx()
# ax2.plot(time, test_file["mdot_NG"], label="mdot_NG", color="grey")
# ax2.set_ylabel("kg/s")
ax2.plot(time, temp, label="T", color="grey")


# Combine legends from both axes into one
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")




