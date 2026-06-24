#!/usr/bin/env python
# coding: utf-8

# # Code for the rSOC
# ## Starting with ASR_fc for 80 - 100 % H2

# In[1]:


import numpy as np
import cantera as ct
import matplotlib.pyplot as plt


# In[2]:


def nernst_potential(fuel_gas, air_gas, dG_R):
    # dG_R = fuel_gas.gibbs_mole*1e-3
    F = ct.faraday * 1e-3
    R = ct.gas_constant * 1e-3
    xH2O = fuel_gas["H2O"].X
    xH2 = fuel_gas["H2"].X
    xO2 = 0.21
    return (-dG_R/2/F - R*T/2/F *
            np.log(xH2O/xH2/(xO2**0.5) * 1**0.5))

def get_thermo_properties_dict(mechanism='gri30.yaml'):
    """
    Returns enthalpy, entropy, and Gibbs free energy for a list of pure species at given T and P.

    Parameters:
        species_list (list of str): Species names, e.g., ['H2', 'O2'].
        T (float): Temperature in K.
        P (float): Pressure in Pa.
        mechanism (str): Cantera mechanism file (default: 'gri30.yaml').

    Returns:
        dict: {species: {'H': value_kJ_per_mol, 'S': value_kJ_per_molK, 'G': value_kJ_per_mol}, ...}
    """
    gas = ct.Solution(mechanism)
    results = {}
    T = 1073.15
    P = ct.one_atm
    for sp in ['H2', 'O2', 'H2O']:
        gas.TPX = T, P, f'{sp}:1.0'
        results[sp] = {
            'H': gas.enthalpy_mole * 1e-3,   # kJ/mol
            'S': gas.entropy_mole * 1e-3,    # kJ/(mol·K)
            'G': gas.gibbs_mole * 1e-3       # kJ/mol
        }
    dG_R = results['H2O']['G'] - results['H2']['G'] - 0.5*results['O2']['G']

    return dG_R


# In[3]:


T = 1073.15
P = ct.one_atm

fuel_gas = ct.Solution("gri30.yaml")["H2", "H2O"]
fuel_gas.TPX = T, P, {"H2":0.5, "H2O":0.5}
air_gas = ct.Solution("gri30.yaml")["O2", "N2"]
air_gas.TPX = T, P, [0.21, 0.79]

dG_R = get_thermo_properties_dict()
u_rev = nernst_potential(fuel_gas, air_gas, dG_R)


def ASR_fc(i, b = None):
    y1 = 0.98
    if not b:
        b = y1
    y2 = 0.4
    x1 = 0
    x2 = 4.e4
    m = (y2-y1)/x2
    return b + m * i


# In[4]:

i = np.linspace(0, -4e4)
plt.plot(i*1e-4, ASR_fc(i), label="100 % H2")
plt.plot(i*1e-4, np.zeros_like(i) + u_rev, label="Nernst voltage")
plt.ylim([0.9, 2.1])
plt.xlim([-4.1, 0])
plt.xlabel(r"i / A cm$^{-2}$")
plt.ylabel(r"U / V")
plt.legend()



# Ich möchte hier mal eine Skalierung vornehmen. Die Anlage soll 250 kW elektrisch fahren. 

# In[5]:


p_el = i * ASR_fc(i)
q_ab = i * (u_rev - ASR_fc(i))

P_soll = 250e3
p_el_max = np.max(p_el)
A_fc = P_soll / p_el_max
A_fc = 15.1

J_H2 =  i * A_fc / ct.faraday / 2 * 1e3 # mol/s
J_H2O = - i * A_fc / ct.faraday / 2 * 1e3
m_H2_reac = J_H2 / fuel_gas["H2"].molecular_weights * 1e-3
m_H2O_reac = J_H2O / fuel_gas["H2O"].molecular_weights * 1e-3

Uf = 1.0
m_H2O_in = - m_H2O_reac / Uf



# In[6]:

fig, ax1= plt.subplots(1, 1, figsize=(8, 6), sharex=True)

ax1.plot(-m_H2O_in * 3600, p_el * A_fc * 1e-3, label = r"$p_{el}$")
ax1.plot(-m_H2O_in * 3600, -q_ab * A_fc * 1e-3, label = r"$q_{ab}$")
ax1.set_ylim([-400, 0])
ax1.set_xlim(left = 0.)
ax1.set_xlabel(r"$\dot{m}_{H_2O}$ / kg h$^{-1}$")
ax1.set_ylabel(r"$P$ / kW")
ax1.legend()


# In[7]:
# m_H2_out = m_H2_in * (1 - Uf)
# m_H2O_in = fuel_gas["H2O"].X * m_H2_in
# m_H2O_out = m_H2O_in + m_H2O_reac
# m_fuel_out = m_H2_out + m_H2O_out


# # %%
# P_el = p_el * A_fc
# Q_ab = q_ab * A_fc
# P_el_max = np.argmax(P_el)
# np.savetxt('P_mH2.csv', [P_el[0:P_el_max], m_H2_in[0:P_el_max]])
# np.savetxt('Q_mH2.csv', [Q_ab[0:P_el_max], m_H2_in[0:P_el_max]])

        

