# Hybrid SOFC FMU Adapter

An FMU-compatible simulation model for a **Hybrid Solid Oxide Fuel Cell (SOFC) and Micro Gas Turbine (MGT)** system. This adapter wraps internal thermodynamic state updates into a standardized interface compatible with the energy management system (EMS) and optimization routines.

---

## 🛠 Features

* **FMU Interface:** Exposes standard `initialize(inputs)` and `do_step(t, dt, inputs)` methods.
* **Thermal & Electrical Dynamics:** Models preheating, stable operation, dynamic load changes, and controlled shutdown sequences.
* **Operational Rules:** Enforces physical power boundaries and a **minimum dwell time** constraint between electrical setpoint adjustments.
* **Bug-testing protocol** Includes a protocol to test for potential bugs regarding start-up, power limits and dwell time.
---

## 📁 Repository Structure

```text
├── hybrid_sofc.py               # Main FMU adapter class & unit test suite
├── ramp.csv                     # (Necessary) Preheating lookup table
└── README.md