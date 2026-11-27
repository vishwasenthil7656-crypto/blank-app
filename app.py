"""Streamlit dashboard for interactive AEGIS Battery experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from aegis.config import BatteryParameters
from aegis.metrics import summary_metrics
from aegis.scenarios import named_load
from aegis.simulation import simulate


st.set_page_config(page_title="AEGIS Battery Lab", page_icon="🔋", layout="wide")


with st.sidebar:
    st.title("🔋 AEGIS")
    st.caption("BATTERY DISCHARGE LAB")
    st.divider()

    st.header("Battery & load")
    capacity_ah = st.number_input("Usable capacity (Ah)", 0.2, 20.0, 3.0, 0.1)
    initial_soc_pct = st.slider("Starting charge (%)", 10, 100, 80)
    minimum_soc_pct = st.slider("Stop below charge (%)", 0, 30, 5)
    r0_mohm = st.number_input("Series resistance (mΩ)", 0.0, 500.0, 50.0, 1.0)
    load_name = st.selectbox(
        "Load profile",
        ["Constant current", "Constant power", "Step load", "Pulse load"],
    )
    current_a = st.number_input("Base current (A)", 0.0, 20.0, 1.2, 0.1)
    power_w = st.number_input("Constant power demand (W)", 0.0, 100.0, 4.0, 0.1)
    voltage_cutoff = st.number_input("Voltage cutoff (V)", 0.0, 5.0, 3.0, 0.05)

    with st.expander("Thermal settings", expanded=False):
        ambient_c = st.number_input("Ambient temperature (°C)", -20.0, 60.0, 25.0, 1.0)
        initial_temp_c = st.number_input(
            "Starting battery temperature (°C)", -20.0, 100.0, 25.0, 1.0
        )
        thermal_capacity = st.number_input("Thermal capacity (J/K)", 10.0, 2_000.0, 100.0, 10.0)
        heat_transfer = st.number_input("Heat transfer hA (W/K)", 0.0, 20.0, 0.8, 0.1)

    with st.expander("Simulation settings", expanded=False):
        solver = st.selectbox("Solver", ["RK4", "Euler"])
        dt_s = st.select_slider("Time step (s)", options=[1, 2, 5, 10, 20, 30, 60], value=10)
        duration_h = st.number_input("Maximum duration (h)", 0.5, 100.0, 20.0, 0.5)


st.caption("ENGINEERING LEARNING • BATTERY DISCHARGE SIMULATION")
st.title("AEGIS Battery Lab")
st.write("Explore how load, cell assumptions, and solver choice affect a modeled discharge.")
st.info(
    "Learning model using example parameters. It is not connected to a physical battery, "
    "a safety monitor, or a real-world runtime guarantee.",
    icon="ℹ️",
)

if minimum_soc_pct >= initial_soc_pct:
    st.error("The stop charge must be lower than the starting charge.")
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
runtime = metrics["predicted_runtime_h"]
st.subheader("Simulation snapshot")
k1, k2, k3, k4 = st.columns(4)
with k1.container(border=True):
    st.metric("Modeled runtime", "Not reached" if runtime is None else f"{runtime:.2f} h")
with k2.container(border=True):
    st.metric("Ending charge", f"{metrics['final_soc_pct']:.1f}%")
with k3.container(border=True):
    st.metric("Lowest voltage", f"{metrics['minimum_voltage_v']:.2f} V")
with k4.container(border=True):
    st.metric("Peak temperature", f"{metrics['maximum_temperature_c']:.1f} °C")
st.caption(
    f"Model stopped at: {result.stop_reason}. Values are simulated estimates, not measurements."
)

overview_tab, solver_tab, model_tab = st.tabs(["Overview", "Solver comparison", "Model notes"])

with overview_tab:
    st.subheader("What happens during discharge")
    st.caption("Use the controls on the left to change the modeled battery, load, or run settings.")
    chart_frame = result.samples.set_index("time_h")
    top_left, top_right = st.columns(2)
    with top_left:
        with st.container(border=True):
            st.markdown("**Charge state**")
            st.line_chart((chart_frame[["soc"]] * 100).rename(columns={"soc": "SOC (%)"}))
    with top_right:
        with st.container(border=True):
            st.markdown("**Terminal voltage**")
            st.line_chart(
                chart_frame[["terminal_voltage_v"]].rename(
                    columns={"terminal_voltage_v": "Voltage (V)"}
                )
            )
    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        with st.container(border=True):
            st.markdown("**Load current**")
            st.line_chart(chart_frame[["current_a"]].rename(columns={"current_a": "Current (A)"}))
    with bottom_right:
        with st.container(border=True):
            st.markdown("**Battery temperature**")
            st.line_chart(
                chart_frame[["temperature_c"]].rename(
                    columns={"temperature_c": "Temperature (°C)"}
                )
            )

    st.download_button(
        "Download simulation data (CSV)",
        result.samples.to_csv(index=False).encode("utf-8"),
        "aegis_simulation.csv",
        "text/csv",
        type="primary",
    )

with solver_tab:
    st.subheader("Compare numerical solvers")
    st.write(
        "Both solvers use the same battery assumptions and time step. The chart shows their shared run interval."
    )
    other_solver = "Euler" if solver == "RK4" else "RK4"
    other_result = simulate(
        battery,
        load,
        solver=other_solver,
        dt_s=float(dt_s),
        duration_s=duration_h * 3600,
    )
    comparison = pd.DataFrame(
        {
            "time_h": np.linspace(
                0,
                min(result.predicted_runtime_s, other_result.predicted_runtime_s) / 3600,
                300,
            ),
        }
    )
    common_time_s = comparison.time_h.to_numpy() * 3600
    comparison[f"{solver} charge (%)"] = 100 * np.interp(
        common_time_s, result.samples.time_s, result.samples.soc
    )
    comparison[f"{other_solver} charge (%)"] = 100 * np.interp(
        common_time_s, other_result.samples.time_s, other_result.samples.soc
    )
    with st.container(border=True):
        st.line_chart(comparison.set_index("time_h"))

    solver_rows = pd.DataFrame(
        [
            {
                "Solver": solver,
                "Modeled runtime (h)": result.predicted_runtime_s / 3600,
                "Stop point": result.stop_reason,
            },
            {
                "Solver": other_solver,
                "Modeled runtime (h)": other_result.predicted_runtime_s / 3600,
                "Stop point": other_result.stop_reason,
            },
        ]
    )
    st.dataframe(
        solver_rows,
        hide_index=True,
        use_container_width=True,
        column_config={"Modeled runtime (h)": st.column_config.NumberColumn(format="%.2f")},
    )

with model_tab:
    st.subheader("Model assumptions")
    st.write(
        "The simulator combines a simple electrical model with a lumped thermal estimate. "
        "Use it to explore trends and compare numerical methods."
    )
    with st.container(border=True):
        st.markdown(
            r"""
            - **Charge state:** $dSOC/dt=-I/(3600Q)$, with positive current for discharge and capacity $Q$ in Ah.
            - **Terminal voltage:** $V_t=OCV(SOC)-IR_0-V_p$ with one Thevenin RC polarization branch.
            - **Temperature:** $C_{th}dT/dt=I^2R_0-hA(T-T_{amb})$.
            """
        )
    st.markdown("**Limits to keep in mind**")
    st.markdown(
        "- Cell curves and electrical and thermal properties are example assumptions.\n"
        "- Real-cell study needs traceable cell data and parameter identification.\n"
        "- The thermal model leaves out reaction heat, spatial temperature differences, and aging."
    )

