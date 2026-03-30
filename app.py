"""
Photochemical Smog Simulator - Python Backend
A Flask-based web application for interactive smog simulation.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ============================================================================
# Chemistry Model (ported from Rust)
# ============================================================================

CHEM_DT = 10.0  # seconds

STATE_MAX = np.array([400.0, 330.0, 260.0, 1100.0], dtype=np.float64)

K_O3_NO = 2.5e-2
K_RO2_NO = 2.2e-3
K_VOC_LOSS = 6.0e-5
J1_MAX = 7.5e-3
K_O3_DEP = 2.0e-4
K_NO2_DEP = 7.0e-5
K_MIX_BASE = 6.0e-5
K_MIX_DAY = 2.2e-4
K_MIX_WIND = 2.4e-4
K_O3_HUMIDITY_LOSS = 8.5e-5
K_TRAP_RELEASE = 1.2e-4


@dataclass
class ChemState:
    no2: float = 0.0
    no: float = 0.0
    o3: float = 0.0
    voc: float = 0.0

    def to_dict(self):
        return {"no2": self.no2, "no": self.no, "o3": self.o3, "voc": self.voc}

    @classmethod
    def from_dict(cls, d):
        return cls(no2=d["no2"], no=d["no"], o3=d["o3"], voc=d["voc"])

    def to_array(self):
        return np.array([self.no2, self.no, self.o3, self.voc], dtype=np.float64)

    @classmethod
    def from_array(cls, arr):
        return cls(no2=arr[0], no=arr[1], o3=arr[2], voc=arr[3])


@dataclass
class SmogParams:
    traffic_density: float = 0.55
    solar_flux: float = 1.0
    wind_speed: float = 0.30
    temperature_c: float = 28.0
    humidity: float = 0.45
    industrial_emissions: float = 0.25
    inversion_strength: float = 0.20
    weekend_mode: bool = False

    def to_dict(self):
        return {
            "traffic_density": self.traffic_density,
            "solar_flux": self.solar_flux,
            "wind_speed": self.wind_speed,
            "temperature_c": self.temperature_c,
            "humidity": self.humidity,
            "industrial_emissions": self.industrial_emissions,
            "inversion_strength": self.inversion_strength,
            "weekend_mode": self.weekend_mode,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            traffic_density=d.get("traffic_density", 0.55),
            solar_flux=d.get("solar_flux", 1.0),
            wind_speed=d.get("wind_speed", 0.30),
            temperature_c=d.get("temperature_c", 28.0),
            humidity=d.get("humidity", 0.45),
            industrial_emissions=d.get("industrial_emissions", 0.25),
            inversion_strength=d.get("inversion_strength", 0.20),
            weekend_mode=d.get("weekend_mode", False),
        )


def gaussian_wrap(hour: float, center: float, width: float) -> float:
    raw = abs(hour - center)
    distance = min(raw, 24.0 - raw)
    return math.exp(-0.5 * (distance / width) ** 2)


def solar_arc(hour: float) -> float:
    if hour < 6.0 or hour > 18.0:
        return 0.0
    return max(0.0, math.sin(math.pi * (hour - 6.0) / 12.0))


def hour_features(hour: float) -> tuple:
    theta = 2.0 * math.pi * (hour % 24.0) / 24.0
    return math.sin(theta), math.cos(theta)


def j1(hour: float, solar_flux: float) -> float:
    return J1_MAX * (solar_arc(hour) ** 1.25) * solar_flux


def traffic_time_factor(hour: float, weekend_mode: bool) -> float:
    morning = gaussian_wrap(hour, 8.0, 1.45 if weekend_mode else 1.1)
    evening = gaussian_wrap(hour, 17.5, 1.7 if weekend_mode else 1.25)
    midday = gaussian_wrap(hour, 12.8, 2.5)
    midnight = gaussian_wrap(hour, 0.2, 2.3)

    weekday_profile = (0.12 + 0.76 * morning + 0.72 * evening + 0.36 * midday) * (
        1.0 - 0.82 * midnight
    )
    weekend_profile = (0.10 + 0.42 * morning + 0.52 * evening + 0.34 * midday) * (
        1.0 - 0.78 * midnight
    )
    profile = weekend_profile if weekend_mode else weekday_profile
    return float(np.clip(profile, 0.05, 1.0))


def effective_traffic_density(hour: float, traffic_density: float, weekend_mode: bool) -> float:
    return traffic_density * traffic_time_factor(hour, weekend_mode)


def traffic_profile(hour: float, traffic_density: float, weekend_mode: bool) -> float:
    density_now = effective_traffic_density(hour, traffic_density, weekend_mode)
    weekend_scale = 0.88 if weekend_mode else 1.0
    return weekend_scale * (0.08 + 1.70 * density_now)


def mixing_coeff(
    hour: float, solar_flux: float, wind_speed: float, inversion_strength: float
) -> float:
    midday_phase = min(1.0, max(0.0, (hour - 8.5) / 8.5))
    mixed_day = max(0.0, math.sin(math.pi * midday_phase))
    inversion_drag = max(0.18, 1.0 - 0.72 * inversion_strength)
    return (K_MIX_BASE + K_MIX_DAY * mixed_day * solar_flux + K_MIX_WIND * wind_speed) * inversion_drag


def trapping_factor(inversion_strength: float, wind_speed: float) -> float:
    return min(2.1, max(0.55, 1.0 + 1.2 * inversion_strength - 0.55 * wind_speed))


def temperature_factor(temp_c: float) -> float:
    return min(1.45, max(0.65, 0.82 + 0.018 * (temp_c - 18.0)))


def humidity_factor(humidity: float) -> float:
    return min(1.22, max(0.75, 0.82 + 0.36 * humidity))


def background_state(hour: float, p: SmogParams) -> ChemState:
    traffic_now = effective_traffic_density(hour, p.traffic_density, p.weekend_mode)
    weekend_bias = 0.85 if p.weekend_mode else 1.0
    return ChemState(
        no2=np.clip(
            2.0 + 2.4 * gaussian_wrap(hour, 7.0, 1.8) + 5.0 * p.industrial_emissions * weekend_bias,
            0.5,
            35.0,
        ),
        no=np.clip(
            0.2
            + 0.85 * gaussian_wrap(hour, 8.0, 1.0)
            + 0.65 * gaussian_wrap(hour, 18.0, 1.2),
            0.0,
            10.0,
        ),
        o3=np.clip(
            10.0
            + 16.0 * solar_arc(hour) * p.solar_flux
            + 11.0 * p.wind_speed
            + 3.0 * p.temperature_c / 30.0,
            4.0,
            70.0,
        ),
        voc=np.clip(14.0 + 10.0 * traffic_now + 28.0 * p.industrial_emissions, 8.0, 130.0),
    )


def urban_baseline(hour: float, p: SmogParams) -> ChemState:
    rush = traffic_profile(hour, p.traffic_density, p.weekend_mode)
    day = solar_arc(hour) * p.solar_flux
    trap = trapping_factor(p.inversion_strength, p.wind_speed)
    return ChemState(
        no2=np.clip(12.0 + 19.0 * rush + 10.0 * p.industrial_emissions * trap, 3.0, 150.0),
        no=np.clip(8.0 + 25.0 * rush * trap, 1.0, 140.0),
        o3=np.clip(6.0 + 16.0 * day + 6.0 * p.wind_speed + 5.0 * p.industrial_emissions, 0.0, 90.0),
        voc=np.clip(
            38.0
            + 80.0 * rush
            + 85.0 * p.industrial_emissions
            + 4.0 * p.humidity
            + 0.8 * max(0.0, p.temperature_c - 20.0),
            15.0,
            420.0,
        ),
    )


def clamp_state(state: ChemState) -> ChemState:
    arr = state.to_array()
    clamped = np.minimum(np.maximum(arr, 0.0), STATE_MAX)
    return ChemState.from_array(clamped)


def derivatives(y: ChemState, hour: float, p: SmogParams) -> ChemState:
    solar = solar_arc(hour)
    bg = background_state(hour, p)
    mix = mixing_coeff(hour, p.solar_flux, p.wind_speed, p.inversion_strength)
    temp_f = temperature_factor(p.temperature_c)
    humid_f = humidity_factor(p.humidity)
    trap = trapping_factor(p.inversion_strength, p.wind_speed)

    r_photolysis = j1(hour, p.solar_flux) * y.no2
    r_titration = K_O3_NO * y.o3 * y.no
    r_voc_chain = (
        K_RO2_NO * y.no * math.sqrt(max(y.voc, 0.0)) * (solar**0.8) * temp_f * humid_f
    )
    r_voc_loss = K_VOC_LOSS * y.voc * (0.85 + 0.35 * temp_f)
    r_humidity_o3_loss = K_O3_HUMIDITY_LOSS * y.o3 * p.humidity * (0.5 + solar)

    traffic_now = traffic_profile(hour, p.traffic_density, p.weekend_mode)
    e_nox = trap * (traffic_now * 0.030 + p.industrial_emissions * 0.018)
    e_voc = trap * (traffic_now * 0.095 + p.industrial_emissions * 0.110)
    release = K_TRAP_RELEASE * p.inversion_strength * solar * (1.0 + p.temperature_c / 50.0)

    return ChemState(
        no2=np.clip(
            -r_photolysis
            + r_titration
            + r_voc_chain
            + e_nox * 0.28
            + mix * (bg.no2 - y.no2)
            - K_NO2_DEP * y.no2
            - release * (y.no2 - bg.no2),
            -STATE_MAX[0],
            STATE_MAX[0],
        ),
        no=np.clip(
            r_photolysis
            - r_titration
            - r_voc_chain
            + e_nox * 0.72
            + mix * (bg.no - y.no)
            - release * (y.no - bg.no),
            -STATE_MAX[1],
            STATE_MAX[1],
        ),
        o3=np.clip(
            r_photolysis
            - r_titration
            + 0.72 * r_voc_chain
            + mix * (bg.o3 - y.o3)
            - K_O3_DEP * y.o3
            - r_humidity_o3_loss
            + 0.010 * p.industrial_emissions * solar * temp_f,
            -STATE_MAX[2],
            STATE_MAX[2],
        ),
        voc=np.clip(
            -r_voc_loss + e_voc + mix * (bg.voc - y.voc) - 0.00005 * y.voc * p.humidity,
            -STATE_MAX[3],
            STATE_MAX[3],
        ),
    )


def step_rk4(y: ChemState, dt: float, hour: float, p: SmogParams) -> ChemState:
    dh = dt / 3600.0
    k1 = derivatives(y, hour, p)

    y2 = clamp_state(
        ChemState(
            no2=y.no2 + 0.5 * dt * k1.no2,
            no=y.no + 0.5 * dt * k1.no,
            o3=y.o3 + 0.5 * dt * k1.o3,
            voc=y.voc + 0.5 * dt * k1.voc,
        )
    )
    k2 = derivatives(y2, (hour + 0.5 * dh) % 24.0, p)

    y3 = clamp_state(
        ChemState(
            no2=y.no2 + 0.5 * dt * k2.no2,
            no=y.no + 0.5 * dt * k2.no,
            o3=y.o3 + 0.5 * dt * k2.o3,
            voc=y.voc + 0.5 * dt * k2.voc,
        )
    )
    k3 = derivatives(y3, (hour + 0.5 * dh) % 24.0, p)

    y4 = clamp_state(
        ChemState(
            no2=y.no2 + dt * k3.no2,
            no=y.no + dt * k3.no,
            o3=y.o3 + dt * k3.o3,
            voc=y.voc + dt * k3.voc,
        )
    )
    k4 = derivatives(y4, (hour + dh) % 24.0, p)

    return clamp_state(
        ChemState(
            no2=y.no2 + (dt / 6.0) * (k1.no2 + 2.0 * k2.no2 + 2.0 * k3.no2 + k4.no2),
            no=y.no + (dt / 6.0) * (k1.no + 2.0 * k2.no + 2.0 * k3.no + k4.no),
            o3=y.o3 + (dt / 6.0) * (k1.o3 + 2.0 * k2.o3 + 2.0 * k3.o3 + k4.o3),
            voc=y.voc + (dt / 6.0) * (k1.voc + 2.0 * k2.voc + 2.0 * k3.voc + k4.voc),
        )
    )


def seeded_atmosphere(time_of_day: float, params: SmogParams, warmup_seconds: float = 120.0) -> ChemState:
    warmup_steps = int(round(warmup_seconds / CHEM_DT))
    warmup_hours = warmup_seconds / 3600.0
    hour = (time_of_day - warmup_hours) % 24.0
    state = urban_baseline(hour, params)

    for _ in range(warmup_steps):
        state = step_rk4(state, CHEM_DT, hour, params)
        hour = (hour + CHEM_DT / 3600.0) % 24.0

    return state


# ============================================================================
# Neural Network Surrogate Model
# ============================================================================

INPUT_DIM = 14
STATE_DIM = 4


class SmogSurrogate(nn.Module):
    def __init__(self, x_mean: torch.Tensor, x_std: torch.Tensor, y_mean: torch.Tensor, y_std: torch.Tensor):
        super().__init__()
        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_std", x_std)
        self.register_buffer("y_mean", y_mean)
        self.register_buffer("y_std", y_std)
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 160),
            nn.ReLU(),
            nn.Linear(160, 160),
            nn.ReLU(),
            nn.Linear(160, 96),
            nn.ReLU(),
            nn.Linear(96, STATE_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = (x - self.x_mean) / self.x_std
        y_n = self.net(x_n)
        y = y_n * self.y_std + self.y_mean
        return torch.relu(y)

    def predict(self, state: ChemState, params: SmogParams, hour: float) -> ChemState:
        hour_sin, hour_cos = hour_features(hour)
        data = [
            state.no2,
            state.no,
            state.o3,
            state.voc,
            params.traffic_density,
            params.solar_flux,
            params.wind_speed,
            params.temperature_c,
            params.humidity,
            params.industrial_emissions,
            params.inversion_strength,
            1.0 if params.weekend_mode else 0.0,
            hour_sin,
            hour_cos,
        ]
        x = torch.tensor([data], dtype=torch.float32)
        with torch.no_grad():
            y = self.forward(x)
        result = y[0].numpy()
        return ChemState(
            no2=max(0.0, float(result[0])),
            no=max(0.0, float(result[1])),
            o3=max(0.0, float(result[2])),
            voc=max(0.0, float(result[3])),
        )


class SurrogateManager:
    def __init__(self):
        self.model: Optional[SmogSurrogate] = None
        self.enabled = False

    def load(self, path: str) -> bool:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.model = SmogSurrogate(
                x_mean=checkpoint["x_mean"],
                x_std=checkpoint["x_std"],
                y_mean=checkpoint["y_mean"],
                y_std=checkpoint["y_std"],
            )
            self.model.load_state_dict(checkpoint["model_state"])
            self.model.eval()
            self.enabled = True
            print(f"[surrogate] {path} loaded — neural solver active")
            return True
        except Exception as e:
            print(f"[surrogate] Failed to load {path}: {e}")
            self.enabled = False
            return False

    def predict(self, state: ChemState, params: SmogParams, hour: float) -> Optional[ChemState]:
        if self.enabled and self.model:
            return self.model.predict(state, params, hour)
        return None


# ============================================================================
# Flask Application
# ============================================================================

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

surrogate_manager = SurrogateManager()


@dataclass
class SimState:
    chem: ChemState = field(default_factory=ChemState)
    params: SmogParams = field(default_factory=SmogParams)
    time_of_day: float = 7.2
    auto_advance: bool = True
    paused: bool = False
    history: list = field(default_factory=list)
    step_accumulator: float = 0.0

    def to_dict(self):
        return {
            "chem": self.chem.to_dict(),
            "params": self.params.to_dict(),
            "time_of_day": self.time_of_day,
            "auto_advance": self.auto_advance,
            "paused": self.paused,
            "history": self.history[-100:],  # Last 100 points
        }

    def push_history(self):
        self.history.append(
            {
                "time": self.time_of_day,
                "o3": self.chem.o3,
                "no2": self.chem.no2,
                "no": self.chem.no,
                "voc": self.chem.voc,
            }
        )
        if len(self.history) > 420:
            self.history.pop(0)

    def reset(self):
        self.chem = seeded_atmosphere(self.time_of_day, self.params)
        self.step_accumulator = 0.0
        self.history.clear()
        self.push_history()


sim_state = SimState()


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/state", methods=["GET"])
def get_state():
    return jsonify(sim_state.to_dict())


@app.route("/api/state", methods=["POST"])
def update_state():
    global sim_state
    data = request.json

    if "params" in data:
        sim_state.params = SmogParams.from_dict(data["params"])

    if "time_of_day" in data:
        sim_state.time_of_day = data["time_of_day"]

    if "paused" in data:
        sim_state.paused = data["paused"]

    if "auto_advance" in data:
        sim_state.auto_advance = data["auto_advance"]

    if data.get("reset", False):
        sim_state.reset()

    return jsonify(sim_state.to_dict())


@app.route("/api/step", methods=["POST"])
def step_simulation():
    global sim_state

    if sim_state.paused:
        return jsonify(sim_state.to_dict())

    data = request.json or {}
    steps = data.get("steps", 1)
    use_surrogate = data.get("use_surrogate", surrogate_manager.enabled)

    for _ in range(steps):
        params = sim_state.params
        hour = sim_state.time_of_day
        prev = sim_state.chem

        if use_surrogate:
            next_state = surrogate_manager.predict(prev, params, hour)
            if next_state is None:
                next_state = step_rk4(prev, CHEM_DT, hour, params)
        else:
            next_state = step_rk4(prev, CHEM_DT, hour, params)

        sim_state.chem = next_state

        if sim_state.auto_advance:
            sim_state.time_of_day = (sim_state.time_of_day + CHEM_DT / 3600.0) % 24.0

        sim_state.push_history()

    return jsonify(sim_state.to_dict())


@app.route("/api/reset", methods=["POST"])
def reset_simulation():
    global sim_state
    data = request.json or {}

    if "params" in data:
        sim_state.params = SmogParams.from_dict(data["params"])
    if "time_of_day" in data:
        sim_state.time_of_day = data["time_of_day"]

    sim_state.reset()
    return jsonify(sim_state.to_dict())


@app.route("/api/surrogate/status", methods=["GET"])
def surrogate_status():
    return jsonify({"enabled": surrogate_manager.enabled})


@app.route("/api/surrogate/load", methods=["POST"])
def load_surrogate():
    data = request.json or {}
    path = data.get("path", "smog_surrogate.pt")
    success = surrogate_manager.load(path)
    return jsonify({"success": success, "enabled": surrogate_manager.enabled})


if __name__ == "__main__":
    # Try to load surrogate model on startup
    if os.path.exists("smog_surrogate.pt"):
        surrogate_manager.load("smog_surrogate.pt")

    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
