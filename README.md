# AI-Powered Digital Twin for Predictive Maintenance of a Rotating Mechanical System

This project is a modular digital twin platform for predictive maintenance of rotating machinery such as motors and pumps.

## Architecture

The system is split into four layers:

1. `data/`: synthetic and real sensor acquisition interfaces
2. `twin/`: physics-inspired digital twin logic and expected-state estimation
3. `ml/`: anomaly detection, health scoring, and failure prediction
4. `dashboard/`: Streamlit UI for live monitoring and diagnostics

## Current Status

Step 1 is implemented:

- realistic time-series simulation for vibration, temperature, RPM, and load
- operating modes for normal, degraded, and fault conditions
- configurable noise, drift, and fault injection
- batch generation and streaming-friendly sampling API

## Planned Next Steps

1. Add the digital twin engine for expected sensor behavior
2. Add anomaly detection and health estimation models
3. Build the Streamlit dashboard
4. Integrate the full online pipeline
