"""
Spiking Neural Network Engine
Leaky Integrate-and-Fire (LIF) neuron model
"""

import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class LIFNeuron:
    """Leaky Integrate-and-Fire neuron"""
    neuron_id: str
    layer: str
    threshold: float = 0.6
    leak_tau: float = 3.0
    vm: float = 0.0
    spike_times: List[float] = field(default_factory=list)
    fired_this_step: bool = False

    def step(self, dt_ms: float, input_current: float = 0.0) -> bool:
        """Update membrane potential, return True if spike fired"""
        leak = np.exp(-1.0 / self.leak_tau)
        self.vm = self.vm * leak + input_current
        self.fired_this_step = False
        if self.vm >= self.threshold:
            self.fired_this_step = True
            self.vm = 0.0
            self.spike_times.append(time.time())
            return True
        return False


class SNNNetwork:
    """3-layer SNN: 3 input, 3 hidden, 2 output neurons"""

    WEIGHTS_IH = np.array([
        [0.9, 0.4, 0.2],
        [0.3, 0.85, 0.5],
        [0.5, 0.3, 0.95]
    ])

    WEIGHTS_HO = np.array([
        [0.9, 0.5, 0.2],
        [0.2, 0.6, 0.9]
    ])

    def __init__(self):
        self.neurons: Dict[str, LIFNeuron] = {}
        self.t_ms = 0.0
        self.dt_ms = 50.0
        self.total_spikes = 0
        self.spike_events = []   # list of {t, neuron_id, layer}
        self.vm_history = []     # list of {t, vm_dict}
        self.input_rate_hz = 2.0
        self.threshold = 0.6
        self.leak_tau = 3.0
        self._build()

    def _build(self):
        for i in range(3):
            nid = f"I{i+1}"
            self.neurons[nid] = LIFNeuron(nid, "input", self.threshold, self.leak_tau)
        for h in range(3):
            nid = f"H{h+1}"
            self.neurons[nid] = LIFNeuron(nid, "hidden", self.threshold, self.leak_tau)
        for o in range(2):
            nid = f"O{o+1}"
            self.neurons[nid] = LIFNeuron(nid, "output", self.threshold, self.leak_tau)

    def update_params(self, rate=None, threshold=None, leak_tau=None):
        if rate is not None:
            self.input_rate_hz = float(rate)
        if threshold is not None:
            self.threshold = float(threshold)
            for n in self.neurons.values():
                n.threshold = self.threshold
        if leak_tau is not None:
            self.leak_tau = float(leak_tau)
            for n in self.neurons.values():
                n.leak_tau = self.leak_tau

    def step(self):
        self.t_ms += self.dt_ms
        p_fire = (self.input_rate_hz / 1000.0) * self.dt_ms
        in_fired = []

        for i in range(3):
            nid = f"I{i+1}"
            n = self.neurons[nid]
            current = 0.4 if np.random.random() < p_fire else 0.0
            fired = n.step(self.dt_ms, current)
            if fired:
                in_fired.append(i)
                self.total_spikes += 1
                self.spike_events.append({"t": self.t_ms, "neuron": nid, "layer": "input"})

        hid_fired = []
        for h in range(3):
            nid = f"H{h+1}"
            n = self.neurons[nid]
            current = sum(self.WEIGHTS_IH[h][i] * 0.35 for i in in_fired)
            fired = n.step(self.dt_ms, current)
            if fired:
                hid_fired.append(h)
                self.total_spikes += 1
                self.spike_events.append({"t": self.t_ms, "neuron": nid, "layer": "hidden"})

        for o in range(2):
            nid = f"O{o+1}"
            n = self.neurons[nid]
            current = sum(self.WEIGHTS_HO[o][h] * 0.35 for h in hid_fired)
            fired = n.step(self.dt_ms, current)
            if fired:
                self.total_spikes += 1
                self.spike_events.append({"t": self.t_ms, "neuron": nid, "layer": "output"})

        vm_snapshot = {nid: round(n.vm, 4) for nid, n in self.neurons.items()}
        self.vm_history.append({"t": self.t_ms, "vm": vm_snapshot})
        if len(self.vm_history) > 100:
            self.vm_history.pop(0)
        if len(self.spike_events) > 500:
            self.spike_events = self.spike_events[-500:]

    def get_state(self):
        recent_spikes = [e for e in self.spike_events if e["t"] > self.t_ms - 2000]
        firing_rate = round(self.total_spikes / max(self.t_ms / 1000.0, 0.001), 2)
        active = sum(1 for n in self.neurons.values() if n.fired_this_step)
        return {
            "t_ms": self.t_ms,
            "total_spikes": self.total_spikes,
            "firing_rate_hz": firing_rate,
            "active_neurons": active,
            "vm": {nid: round(n.vm, 4) for nid, n in self.neurons.items()},
            "spike_events": recent_spikes,
            "vm_history": self.vm_history[-40:],
            "params": {
                "input_rate": self.input_rate_hz,
                "threshold": self.threshold,
                "leak_tau": self.leak_tau,
            }
        }

    def reset(self):
        self.t_ms = 0.0
        self.total_spikes = 0
        self.spike_events = []
        self.vm_history = []
        for n in self.neurons.values():
            n.vm = 0.0
            n.spike_times = []
            n.fired_this_step = False
