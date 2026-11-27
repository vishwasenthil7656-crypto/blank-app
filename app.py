"""Streamlit dashboard for interactive AEGIS Battery experiments."""

from __future__ import annotations

import pandas as pd
import numpy as np
import streamlit as st

from aegis.config import BatteryParameters
from aegis.metrics import summary_metrics
from aegis.scenarios import named_load
from aegis.simulation import simulate


st.set_page_config(page_title="AEGIS Battery", page_icon="🔋", layout="wide")
st.title("AEGIS Battery")
st.caption("A transparent battery discharge and runtime simulation for engineering learning")
st.info(
    "This is an educational model with assumed example parameters. It is not connected to a physical battery "
    "and is not a battery safety monitor or a real-world runtime guarantee."
)

with st.sidebar:
    st.header("Battery and load")
    capacity_ah = st.number_input("Usable capacity (Ah)", 0.2, 20.0, 3.0, 0.1)
    initial_soc_pct = st.slider("Initial SOC (%)", 10, 100, 80)
    minimum_soc_pct = st.slider("SOC stop limit (%)", 0, 30, 5)
    r0_mohm = st.number_input("Series resistance (mΩ)", 0.0, 500.0, 50.0, 1.0)
    load_name = st.selectbox("Load profile", ["Constant current", "Constant power", "Step load", "Pulse load"])
    current_a = st.number_input("Base current (A)", 0.0, 20.0, 1.2, 0.1)
    power_w = st.number_input("Constant power demand (W)", 0.0, 100.0, 4.0, 0.1)
    voltage_cutoff = st.number_input("Voltage cutoff (V)", 0.0, 5.0, 3.0, 0.05)

    st.header("Thermal model")
    ambient_c = st.number_input("Ambient temperature (°C)", -20.0, 60.0, 25.0, 1.0)
    initial_temp_c = st.number_input("Initial battery temperature (°C)", -20.0, 100.0, 25.0, 1.0)
    thermal_capacity = st.number_input("Thermal capacity (J/K)", 10.0, 2_000.0, 100.0, 10.0)
    heat_transfer = st.number_input("Heat transfer hA (W/K)", 0.0, 20.0, 0.8, 0.1)

    st.header("Numerical simulation")
    solver = st.selectbox("Solver", ["RK4", "Euler"])
    dt_s = st.select_slider("Time step (s)", options=[1, 2, 5, 10, 20, 30, 60], value=10)
    duration_h = st.number_input("Maximum duration (h)", 0.5, 100.0, 20.0, 0.5)

if minimum_soc_pct >= initial_soc_pct:
    st.error("The SOC stop limit must be below the initial SOC.")
    st.stop()

battery = BatteryParameters(
    capacity_ah=capacity_ah,
    initial_soc=initial_soc_pct / 100,
    minimum_soc=minimum_soc_pct / 100,
    r0_ohm=r0_mohm / 1000,
    voltage_cutoff_v=voltage_cutoff,
    ambient_c=ambient_c,
    initial_temperature_c=initial_temp_c,
    thermal_capacity_j_k=thermal_capacity,
    heat_transfer_w_k=heat_transfer,
)
load = named_load(load_name, current_a=current_a, power_w=power_w)

try:
    result = simulate(battery, load, solver=solver, dt_s=float(dt_s), duration_s=duration_h * 3600)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

metrics = summary_metrics(result, battery, load)
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Time to modeled stop",
    "Not reached" if metrics["predicted_runtime_h"] is None else f"{metrics['predicted_runtime_h']:.2f} h",
)
c2.metric("Final SOC", f"{metrics['final_soc_pct']:.1f}%")
c3.metric("Lowest terminal voltage", f"{metrics['minimum_voltage_v']:.2f} V")
c4.metric("Peak modeled temperature", f"{metrics['maximum_temperature_c']:.1f} °C")
st.caption(f"Stopped at: {result.stop_reason}. Predicted runtime is a model output, not measured battery runtime.")

chart_frame = result.samples.set_index("time_h")
left, right = st.columns(2)
with left:
    st.subheader("Charge state and voltage")
    st.line_chart((chart_frame[["soc"]] * 100).rename(columns={"soc": "SOC (%)"}))
    st.line_chart(chart_frame[["terminal_voltage_v"]].rename(columns={"terminal_voltage_v": "Terminal voltage (V)"}))
with right:
    st.subheader("Load and temperature")
    st.line_chart(chart_frame[["current_a"]].rename(columns={"current_a": "Current (A)"}))
    st.line_chart(chart_frame[["temperature_c"]].rename(columns={"temperature_c": "Temperature (°C)"}))

st.subheader("Solver comparison")
other_solver = "Euler" if solver == "RK4" else "RK4"
other_result = simulate(battery, load, solver=other_solver, dt_s=float(dt_s), duration_s=duration_h * 3600)
comparison = pd.DataFrame({
    "time_h": np.linspace(
        0,
        min(result.predicted_runtime_s, other_result.predicted_runtime_s) / 3600,
        300,
    ),
})
common_time_s = comparison.time_h.to_numpy() * 3600
comparison[f"{solver} SOC (%)"] = 100 * np.interp(
    common_time_s, result.samples.time_s, result.samples.soc
)
comparison[f"{other_solver} SOC (%)"] = 100 * np.interp(
    common_time_s, other_result.samples.time_s, other_result.samples.soc
)
st.line_chart(comparison.set_index("time_h"))
st.caption("The plot covers only the time interval simulated by both solvers. Both use the same assumptions and step size.")
st.dataframe(
    pd.DataFrame([
        {"Solver": solver, "Predicted runtime (h)": result.predicted_runtime_s / 3600, "Stop reason": result.stop_reason},
        {"Solver": other_solver, "Predicted runtime (h)": other_result.predicted_runtime_s / 3600, "Stop reason": other_result.stop_reason},
    ]),
    hide_index=True,
    use_container_width=True,
)

summary = pd.DataFrame([metrics])
st.dataframe(summary, hide_index=True, use_container_width=True)
csv_bytes = result.samples.to_csv(index=False).encode("utf-8")
st.download_button("Download simulation samples (CSV)", csv_bytes, "aegis_simulation.csv", "text/csv")

with st.expander("Model assumptions and equations"):
    st.markdown(
        r"""
        - **SOC:** $dSOC/dt=-I/(3600Q)$, with positive current for discharge and capacity $Q$ in Ah.
        - **Electrical model:** $V_t=OCV(SOC)-IR_0-V_p$ with one Thevenin RC polarization branch.
        - **Thermal model:** $C_{th}dT/dt=I^2R_0-hA(T-T_{amb})$.
        - The OCV-SOC values, capacities, resistances, and thermal properties are assumed examples.
          Replace them with traceable cell data and parameter identification before studying a real cell.
        - The lumped thermal model omits reaction, entropic, spatial-gradient, and aging effects.
        """
    )
