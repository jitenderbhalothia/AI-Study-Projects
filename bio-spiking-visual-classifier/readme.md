# Competing Dual-Neuron Visual Classifier

A bio-inspired Spiking Neural Network (SNN) that processes real-time webcam data to classify environmental states (Daylight vs. Darkness). Instead of using traditional deep learning or rigid conditional logic, this project implements biological neuron physics—including membrane voltage tracking, leaky integration, thresholds, refractory periods, and eligibility traces—to achieve adaptive computer vision.

The architecture utilizes two competing neurons running in parallel, driven by an environmental contrast filter, and trained interactively by the user via keyboard neuromodulation.

---

## 🚀 Key Biological Mechanics Implemented

1. **Leaky Integrate-and-Fire (LIF) Physics:** Each neuron tracks its internal membrane voltage ($V$). Input pulses inject charge, while the voltage constantly leaks back toward a resting potential ($-70\text{ mV}$) over a time constant ($\tau$).
2. **Refractory Recovery Period:** Upon crossing the firing threshold ($-55\text{ mV}$), a neuron fires an action potential (spike) and instantly hyperpolarizes, dropping its voltage to a reset potential ($-75\text{ mV}$) where it must catch its breath before spiking again.
3. **Eligibility Traces (Chemical Memory):** When a neuron spikes, it leaves behind a temporary biochemical footprint (the trace). This trace slowly decays over time.
4. **Reciprocal Inhibition & Neuromodulation:** The teacher keys (`D` for Day, `N` for Night) simulate neuromodulator splashes (like dopamine or noradrenaline). Pressing a validation key rewards the active channel based on its trace footprint while simultaneously punishing and suppressing the competing channel.
5. **Trace-Based Classification:** To prevent the user interface from stuttering during a neuron's silent refractory phases, the network decision is derived from temporal summation—comparing the active volume of the lingering chemical traces rather than split-second electrical spikes.

---

## 🛠️ Project Structure

```text
bio-spiking-visual-classifier/
├── .venv/                 # Isolated Python Virtual Environment (Ignored by Git)
├── DayNightNeuron.py      # Main SNN Web-Cam Visual Classifier Script
└── README.md              # Project Documentation & Guide


Installation & Setup
Open your terminal or command prompt, navigate into the root of this project folder, and follow these steps to initialize your environment:

1. Initialize the Virtual Environment
Create a clean, isolated environment to house the project dependencies:
python -m venv .venv

2. Activate the Environment
Activate the environment room depending on your operating system:

On Windows (PowerShell):

.\.venv\Scripts\Activate.ps1

(Note: If Windows blocks execution due to security policies, run Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process first, then activate).

On macOS / Linux:
source .venv/bin/activate

3. Install Dependencies
Install the required computer vision and numerical array libraries directly inside your active environment:

pip install opencv-python numpy

How to Run and Train the Network
Execute the main controller script:

python .\DayNightNeuron.py

The Training Phase
When the script starts, both neurons have weak, untrained baseline weights (0.5000) and will remain silent (💤). You must step in as the biological teacher:

Train Night Vision: * Cover your webcam lens entirely with your hand or an opaque object until the camera brightness plunges.

The Night Channel will begin pulsing (⚡). Watch the Trace (Sticky) accumulate.

Tap the N key repeatedly. You will see the Night Neuron's weight scale upward. Keep tapping until the weight reaches 1.5000 and it spikes on its own.

Train Day Vision:

Uncover the lens and expose the camera to ambient light or your phone's flashlight.

The Day Channel will take over pulsing. Watch its trace fill up.

Tap the D key repeatedly until its weight strength climbs to 1.5000.

The Autonomous Phase
Once both synaptic pathways are fully reinforced, remove your hands from the keyboard. Move your hand over and away from the camera lens. The network will dynamically shift its entire internal chemical state, trading trace volumes in real-time to autonomously declare CONFIDENT DAYTIME ☀️ or CONFIDENT NIGHTTIME 🌙 without a single line of traditional software logic.

Interactive Dashboard Layout

===========================================================================
             STABILIZED DUAL-NEURON VISUAL CLASSIFIER
===========================================================================
 TEACHER FEEDBACK COMMANDS:
 [D] Validate DAYTIME (Rewards Day Cell, Punishes Night Cell)
 [N] Validate NIGHTTIME (Rewards Night Cell, Punishes Day Cell)
 [Q] Quit Session
---------------------------------------------------------------------------
 ENVIRONMENT DATA:
  • Raw Camera Brightness  : 172.7 / 255.0
---------------------------------------------------------------------------
 NETWORK DECISION STATE:  >>> CONFIDENT DAYTIME ☀️ <<<
---------------------------------------------------------------------------
 [CHANNEL 1: DAY NEURON]
  • Weight Strength : 1.5000 | Trace (Sticky): 1.80
  • Cell Readout    : 💤 [SILENT]
  • Teacher Action  : REWARDED (+)
---------------------------------------------------------------------------
 [CHANNEL 2: NIGHT NEURON]
  • Weight Strength : 1.3336 | Trace (Sticky): 0.42
  • Cell Readout    : 💤 [SILENT]
  • Teacher Action  : PUNISHED (-)
===========================================================================

