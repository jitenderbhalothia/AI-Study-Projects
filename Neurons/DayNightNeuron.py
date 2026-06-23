import os
import time
import msvcrt
import random
import cv2
import numpy as np

class BiologicalClassifierNeuron:
    def __init__(self, name):
        self.name = name
        self.v_rest = -70.0
        self.v_thresh = -55.0
        self.v_reset = -75.0
        self.tau = 10.0
        self.v = self.v_rest
        self.weight = 0.5 
        self.trace = 0.0
        # HIGHER TRACE DECAY (0.95) makes the memory stick around much longer for the teacher
        self.trace_decay = 0.95 
        self.spiked = False

    def process(self, input_pulse):
        if self.spiked: 
            self.v = self.v_reset
            self.spiked = False
            
        current_input = self.weight * input_pulse * 45.0
        self.v += (-(self.v - self.v_rest) + current_input) / self.tau
        
        if self.v >= self.v_thresh:
            self.spiked = True
            self.v = 40.0
            self.trace += 1.0  # Solid trace boost
        else:
            self.trace *= self.trace_decay
            
        # Prevent trace from staying completely stuck if it gets too high
        self.trace = np.clip(self.trace, 0.0, 2.0)
        return self.spiked

    def reward_or_punish(self, feedback_type):
        # Increased learning rate to make weight jumps highly visible
        learning_rate = 0.25 
        if feedback_type == "REWARD": 
            self.weight += learning_rate * self.trace
        elif feedback_type == "PUNISH": 
            self.weight -= learning_rate * self.trace
        self.weight = np.clip(self.weight, 0.0, 1.5)
        self.trace = 0.0 # Reset trace immediately upon getting feedback


def main():
    day_neuron = BiologicalClassifierNeuron("DAY_CELL")
    night_neuron = BiologicalClassifierNeuron("NIGHT_CELL")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    feed_p, feed_n = "Idle", "Idle"
    print("Webcam starting... Get ready.")
    time.sleep(1.0)

    while True:
        ret, frame = cap.read()
        if not ret: break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        # --- NEW ENVIRONMENTAL CONTRAST FILTER ---
        # If the room is bright, prioritize Day completely. If dark, prioritize Night.
        # This stops the frantic mid-ground flickering.
        if avg_brightness > 80.0:
            day_ratio = 0.8
            night_ratio = 0.1
        else:
            day_ratio = 0.1
            night_ratio = 0.8

        pulse_day = 1.0 if random.random() < day_ratio else 0.0
        pulse_night = 1.0 if random.random() < night_ratio else 0.0

        # INTERACTIVE TEACHER CONTROLS
        if msvcrt.kbhit():
            key = msvcrt.getch().decode('utf-8').lower()
            if key == 'q': 
                break
            elif key == 'd': 
                day_neuron.reward_or_punish("REWARD")
                night_neuron.reward_or_punish("PUNISH")
                feed_p, feed_n = "REWARDED (+)", "PUNISHED (-)"
            elif key == 'n': 
                night_neuron.reward_or_punish("REWARD")
                day_neuron.reward_or_punish("PUNISH")
                feed_p, feed_n = "PUNISHED (-)", "REWARDED (+)"

        spike_day = day_neuron.process(pulse_day)
        spike_night = night_neuron.process(pulse_night)

        status_day = "💥 [SPIKE] -> 'I see DAYLIGHT!'" if spike_day else "💤 [SILENT]"
        status_night = "💥 [SPIKE] -> 'I see DARKNESS!'" if spike_night else "💤 [SILENT]"

        #if spike_day and not spike_night: network_decision = "CONFIDENT DAYTIME"
        #elif spike_night and not spike_day: network_decision = "CONFIDENT NIGHTTIME"
        #else: network_decision = "ANALYZING ENVIRONMENT..."
        # NEW TRACE-BASED DECISION LOGIC
        if day_neuron.trace > night_neuron.trace and day_neuron.trace > 0.2:
            network_decision = "CONFIDENT DAYTIME ☀️"
        elif night_neuron.trace > day_neuron.trace and night_neuron.trace > 0.2:
            network_decision = "CONFIDENT NIGHTTIME 🌙"
        else:
            network_decision = "ANALYZING ENVIRONMENT... ⏳"

        # RENDER
        os.system('cls' if os.name == 'nt' else 'clear')
        print("=" * 75)
        print("             STABILIZED DUAL-NEURON VISUAL CLASSIFIER                 ")
        print("=" * 75)
        print(" TEACHER FEEDBACK COMMANDS:")
        print(" [D] Validate DAYTIME (Rewards Day Cell, Punishes Night Cell)")
        print(" [N] Validate NIGHTTIME (Rewards Night Cell, Punishes Day Cell)")
        print(" [Q] Quit Session")
        print("-" * 75)
        print(f" ENVIRONMENT DATA:")
        print(f"  • Raw Camera Brightness  : {avg_brightness:.1f} / 255.0")
        print("-" * 75)
        print(f" NETWORK DECISION STATE:  >>> {network_decision} <<<")
        print("-" * 75)
        print(f" [CHANNEL 1: DAY NEURON]")
        print(f"  • Weight Strength : {day_neuron.weight:.4f} | Trace (Sticky): {day_neuron.trace:.2f}")
        print(f"  • Cell Readout    : {status_day}")
        print(f"  • Teacher Action  : {feed_p}")
        print("-" * 75)
        print(f" [CHANNEL 2: NIGHT NEURON]")
        print(f"  • Weight Strength : {night_neuron.weight:.4f} | Trace (Sticky): {night_neuron.trace:.2f}")
        print(f"  • Cell Readout    : {status_night}")
        print(f"  • Teacher Action  : {feed_n}")
        print("=" * 75)

        cv2.imshow("Webcam Stream", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        # Slowed loop down to 0.1s to make text highly readable and less overwhelming
        time.sleep(0.1) 

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()