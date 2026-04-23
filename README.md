# 🧠 Neuromorphic SNN Dashboard

A real-time Spiking Neural Network simulator with a live web dashboard.
Built on Leaky Integrate-and-Fire (LIF) neurons with WebSocket streaming.

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
python app.py
```

### 3. Open the dashboard
```
http://localhost:5000
```

---

## Run in VS Code
1. Open this folder in VS Code
2. Press **F5** → select "🧠 Run SNN Dashboard"
3. Open browser at `http://localhost:5000`

---

## Project Structure
```
neuromorphic-snn/
├── app.py                 ← Flask server + WebSocket
├── requirements.txt
├── src/
│   └── snn_engine.py      ← LIF neuron model + 3-layer network
├── templates/
│   └── dashboard.html     ← Live dashboard UI
└── .vscode/
    └── launch.json        ← VS Code run config
```

---

## What You Can Control

| Parameter | Effect |
|-----------|--------|
| **Input Rate (Hz)** | How often input neurons fire (Poisson process) |
| **Threshold V** | Membrane voltage needed to trigger a spike |
| **Leak τ** | How fast the neuron "forgets" — larger = longer memory |

---

## The LIF Model (equation)

```
V_m[t] = V_m[t-1] × exp(-1/τ) + I(t)

If V_m[t] ≥ threshold:
    → Fire spike
    → V_m[t] = 0  (reset)
```

---

## Dashboard Panels

- **Live Network** — SVG diagram, neurons flash when they spike
- **Membrane Potential** — V_m traces for 4 neurons over time
- **Spike Raster Plot** — every spike from every neuron on a timeline
- **Firing Rate** — network-wide rate in Hz over time
- **Layer Spike Count** — bar chart comparing input / hidden / output activity
