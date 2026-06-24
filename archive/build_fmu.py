# -*- coding: utf-8 -*-
"""
Created on Tue Jun  9 16:00:09 2026

@author: smfadurm
"""

from component_model.model import Model

# Model.build("SOC_class.py")


from fmpy import plot_result, simulate_fmu

# result = simulate_fmu("SocPythonSlave.fmu",
#                       stop_time = 30.0,
#                       step_size = 1.0,
#                       solver="Euler",
#                       debug_logging=True,
#                       logger=print,)


from fmpy.util import fmu_info

asBuilt = Model.build("bouncingBall.py")
info = fmu_info(asBuilt.name)  # not necessary, but it lists essential properties of the FMU


result = simulate_fmu(
   "BouncingBall3D.fmu",
   stop_time=3.0,
   step_size=0.1,
   validate=True,
   solver="Euler",
   debug_logging=True,
   logger=print,
   start_values={"pos[2]": 2}, # optional start value settings
)
plot_result(result)








