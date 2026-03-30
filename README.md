![ChemiClubAILab](ChemiClubAILab.png)

# Photochemical Smog Simulator

An interactive real-time simulation of **photochemical smog formation over a stylized urban environment**, built with **Python (Flask)** backend and **HTML5/Canvas** frontend for the **"Chem is Life"** chemistry show — a collaboration between **AI-Lab** and **ChemiClub**.

This project demonstrates how **real atmospheric chemistry** and **machine learning surrogates** can be combined to create a fast, educational, visually engaging simulation.

---

## What This Project Shows

The simulation models the urban chemistry behind **ground-level ozone** and **photochemical smog**.

In the atmosphere:

- **Nitrogen oxides (NOx)** are emitted by traffic and industry
- **Sunlight** drives photolysis reactions
- **Volatile organic compounds (VOCs)** interact with the NOx cycle
- **Ozone (O3)** can accumulate and form visible smog
- **Wind, humidity, temperature, and atmospheric inversion** affect pollutant buildup and clearing

The result is a real-time visual simulation where the user can change urban and environmental conditions and watch the sky, haze, and pollutant concentrations evolve.

---

## AI + Chemistry Integration

The project has two chemistry solvers:

### 1. Reference ODE Solver
A real chemistry model is integrated numerically using a **fourth-order Runge–Kutta (RK4)** method.

### 2. Neural Network Surrogate
A neural network is trained on many ODE trajectories and saved as a **PyTorch checkpoint**.

At runtime, the Python application loads the model and uses it as a **fast surrogate solver**, replacing repeated expensive chemistry integration steps with neural-network inference.

This reflects a real scientific workflow used in computational atmospheric science:
**train a neural network to emulate a physical solver so the system stays interactive at scale**.

---

## Audience Takeaway

A visitor can adjust:

- traffic level
- solar flux
- wind speed
- industrial emissions
- temperature
- humidity
- inversion strength
- weekday/weekend conditions

and instantly see:

- smog haze increase or clear
- ozone concentration rise
- NO2 coloration change
- the "smog index" worsen or improve

This makes the connection between **everyday urban activity**, **sunlight-driven chemistry**, and **breathable air quality** immediate and visual.

---

# Project Structure

```text
app.py                    # Flask backend server
train_surrogate.py        # Neural network training script
requirements.txt          # Python dependencies
static/
  index.html              # HTML5 frontend with Canvas visualization
smog_surrogate.pt         # Trained PyTorch surrogate model (generated)
```

### File roles

- `train_surrogate.py`  
  Trains the neural surrogate and exports `smog_surrogate.pt`

- `app.py`  
  Flask backend with chemistry model, RK4 solver, surrogate inference, and REST API

- `static/index.html`  
  Interactive HTML5 frontend with Canvas-based visualization and control panel

- `requirements.txt`  
  Python dependencies

---

# Requirements

You need:

- **Python 3.10+** recommended
- **pip**
- Internet access for first-time dependency installation

---

# Quick Start

## 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 2. Train the Surrogate Model (Optional but Recommended)

The neural surrogate speeds up simulation significantly.

```bash
python train_surrogate.py
```

This creates `smog_surrogate.pt` in the project directory.

### Faster test training

For a quick smoke test with reduced training:

```bash
SMOG_TRAIN_SAMPLES=3000 SMOG_EPOCHS=3 python train_surrogate.py
```

## 3. Run the Application

```bash
python app.py
```

Then open your browser to: **http://localhost:5000**

---

# Full Setup Instructions

## Step 1: Check Python Installation

```bash
python --version
pip --version
```

If Python is not installed, download from [python.org](https://www.python.org/).

## Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 4: Train Surrogate Model

```bash
python train_surrogate.py
```

## Step 5: Run the App

```bash
python app.py
```

Open http://localhost:5000 in your browser.

---

# Controls in the App

The right-hand control panel contains:

- **Solar Flux** – sunlight intensity driving photochemistry
- **Traffic Density** – vehicle emissions source
- **Wind Speed** – pollutant dispersion
- **Industrial Emissions** – factory pollution
- **Temperature** – affects reaction rates
- **Humidity** – influences radical chemistry
- **Inversion Strength** – atmospheric trapping layer
- **Weekend Mode** – reduced traffic profile

Plus playback controls:
- Play/Pause simulation
- Reset to initial conditions
- Auto-advance time toggle
- AI Surrogate toggle (faster inference)

And quick presets:
- Clear Day
- Smoggy
- Rush Hour
- Industrial
- Weekend
- Extreme

---

# How the Simulation Works

At each update step, the app evolves atmospheric state variables:

- `NO2` (nitrogen dioxide)
- `NO` (nitric oxide)
- `O3` (ozone)
- `VOC` (volatile organic compounds)

using environmental and emission drivers like:

- sunlight (solar arc)
- traffic profile (time-dependent)
- industrial emissions
- wind-driven ventilation
- inversion trapping
- humidity and temperature effects

The system can be advanced in two ways:

## RK4 Reference Mode
Uses the explicit chemistry equations with fourth-order Runge-Kutta integration.

## Neural Surrogate Mode
Uses the trained neural network to approximate the next chemistry state.

This makes the simulation fast enough for interactive public demonstration.

---

# API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serve the HTML frontend |
| GET | `/api/state` | Get current simulation state |
| POST | `/api/state` | Update simulation parameters |
| POST | `/api/step` | Advance simulation by N steps |
| POST | `/api/reset` | Reset simulation to initial state |
| GET | `/api/surrogate/status` | Check if surrogate is loaded |
| POST | `/api/surrogate/load` | Load surrogate model |

---

# Common Problems and Fixes

## 1. `pip` is not recognized

Try:
```bash
python -m pip install -r requirements.txt
```

## 2. Port 5000 already in use

Set a different port:
```bash
PORT=8080 python app.py
```

## 3. `smog_surrogate.pt` not found

Run the training script:
```bash
python train_surrogate.py
```

The app will still work without the surrogate, using RK4 only.

## 4. Training is too slow

Use smaller training settings:
```bash
SMOG_TRAIN_SAMPLES=3000 SMOG_EPOCHS=3 python train_surrogate.py
```

---

# Educational Summary

This simulator communicates three ideas:

1. **Smog is chemistry, not just "dirty air"**
2. **Sunlight, emissions, and weather interact strongly**
3. **AI can accelerate scientific simulation without replacing the physical model**

That combination makes it a strong fit for a public-facing chemistry demonstration.

---

# License / Use

```text
Copyright (c) AI-Lab and ChemiClub
For educational and demonstration use.
```

---

# Credits

Created for the **"Chem is Life"** chemistry show.

A collaboration between:

- **AI-Lab**
- **ChemiClub**

---

# One-Command Reminder

After installing dependencies:

```bash
python train_surrogate.py  # Optional: train AI surrogate
python app.py              # Run the web application
```

Then open http://localhost:5000 in your browser.
