"""
Neuromorphic SNN Dashboard Server
Run: python app.py
Then open: http://localhost:5000
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
from snn_engine import SNNNetwork
import threading
import time

app = Flask(__name__)
app.config['SECRET_KEY'] = 'snn-neuromorphic-2024'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

network = SNNNetwork()
sim_running = False
sim_thread = None
sim_lock = threading.Lock()


def simulation_loop():
    global sim_running
    while sim_running:
        with sim_lock:
            network.step()
            state = network.get_state()
        socketio.emit('state_update', state)
        time.sleep(0.12)


@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/api/state')
def get_state():
    with sim_lock:
        return jsonify(network.get_state())


@app.route('/api/params', methods=['POST'])
def set_params():
    data = request.json
    with sim_lock:
        network.update_params(
            rate=data.get('input_rate'),
            threshold=data.get('threshold'),
            leak_tau=data.get('leak_tau')
        )
    return jsonify({"ok": True})


@app.route('/api/reset', methods=['POST'])
def reset():
    with sim_lock:
        network.reset()
    return jsonify({"ok": True})


@socketio.on('start')
def handle_start():
    global sim_running, sim_thread
    if not sim_running:
        sim_running = True
        sim_thread = threading.Thread(target=simulation_loop, daemon=True)
        sim_thread.start()
    emit('status', {'running': True})


@socketio.on('stop')
def handle_stop():
    global sim_running
    sim_running = False
    emit('status', {'running': False})


@socketio.on('update_params')
def handle_params(data):
    with sim_lock:
        network.update_params(
            rate=data.get('input_rate'),
            threshold=data.get('threshold'),
            leak_tau=data.get('leak_tau')
        )


@socketio.on('reset')
def handle_reset():
    global sim_running
    sim_running = False
    time.sleep(0.15)
    with sim_lock:
        network.reset()
    emit('status', {'running': False})


if __name__ == '__main__':
    print("\n🧠 Neuromorphic SNN Dashboard")
    print("=" * 40)
    print("  Open browser → http://localhost:5000")
    print("  Press Ctrl+C to stop")
    print("=" * 40 + "\n")
    socketio.run(app, debug=False, port=5000, host='0.0.0.0')
