import os
import time
import msvcrt
import numpy as np

class BrainNeuron:
    def __init__(self):
        self.v_rest = -70.0
        self.v_thresh = -55.0
        self.v_reset = -75.0
        self.tau = 10.0
        self.v = self.v_rest
        
        # Two synapses: one for detecting '1' (Circle), one for '2' (Square)
        self.weights = np.array([0.5, 0.5]) 
        self.traces = np.zeros(2)
        self.trace_decay = 0.5
        self.spiked = False

    def process_sensory_input(self, input_vector):
        if self.spiked:
            self.v = self.v_reset
            self.spiked = False

        # Input vector will look like [1, 0] or [0, 1] based on your keyboard press
        current_input = np.sum(self.weights * input_vector) * 40.0
        
        # Advance physics
        self.v += (-(self.v - self.v_rest) + current_input) / self.tau

        if self.v >= self.v_thresh:
            self.spiked = True
            self.v = 40.0
            self.traces += input_vector  # Save chemical trace of which input caused this
        else:
            self.traces *= self.trace_decay

        return self.spiked

    def reward_or_punish(self, feedback_type):
        """Learning Phase triggered by your feedback keyboard stroke"""
        learning_rate = 0.15
        if feedback_type == "REWARD":
            # Strengthen the connection that caused the correct behavior
            self.weights += learning_rate * self.traces
        elif feedback_type == "PUNISH":
            # Weaken the connection that caused the mistake
            self.weights -= learning_rate * self.traces
            
        self.weights = np.clip(self.weights, 0.0, 1.5)
        # Clear traces after feedback so it doesn't double-count
        self.traces = np.zeros(2)

# --- GAME ENGINE ENVIRONMENT ---
def main():
    neuron = BrainNeuron()
    last_action_printed = "Neuron is waiting for an input..."
    feedback_status = "No feedback provided yet."
    current_stimulus_name = "None"
    
    while True:
        input_vector = np.zeros(2)
        
        if msvcrt.kbhit():
            key = msvcrt.getch().decode('utf-8').lower()
            
            if key == 'q':
                print("\nTraining session ended.")
                break
                
            # STEP 1: INPUT FROM KEYBOARD
            elif key == '1':
                input_vector[0] = 1.0  # Activate Synapse 0
                current_stimulus_name = "CIRCLE"
                feedback_status = "Awaiting your judgment (Press 'R' or 'P')..."
            elif key == '2':
                input_vector[1] = 1.0  # Activate Synapse 1
                current_stimulus_name = "SQUARE"
                feedback_status = "Awaiting your judgment (Press 'R' or 'P')..."
                
            # STEP 3: FEEDBACK FROM KEYBOARD
            elif key == 'r':
                neuron.reward_or_punish("REWARD")
                feedback_status = "SUCCESS: Connection Strengthened! (+)"
            elif key == 'p':
                neuron.reward_or_punish("PUNISH")
                feedback_status = "CORRECTION: Connection Weakened! (-)"
        
        # STEP 2: THE NEURON PROCESSING & OUTPUT
        did_spike = neuron.process_sensory_input(input_vector)
        
        if did_spike:
            # The neuron prints something back to you based on its spike!
            last_action_printed = "💥 [SPIKE!] Neuron declares: 'I saw a CIRCLE!'"
        elif np.any(input_vector):
            last_action_printed = "💤 [SILENT] Neuron declares: 'I saw a SQUARE!'"

        # Render Terminal Screen
        os.system('cls' if os.name == 'nt' else 'clear')
        print("=" * 60)
        print("           TRAIN YOUR NEURON VIA KEYBOARD FEEDBACK       ")
        print("=" * 60)
        print(" SHOW INPUTS : [1] Show Circle    [2] Show Square")
        print(" REINFORCEMENT: [R] Reward        [P] Punish         [Q] Quit")
        print("-" * 60)
        print(f" Current Presentation : {current_stimulus_name}")
        print(f" Neuron Brain Output   : {last_action_printed}")
        print(f" Environment Feedback : {feedback_status}")
        print("-" * 60)
        print(f" Synapse 1 (Circle) Weight: {neuron.weights[0]:.3f}")
        print(f" Synapse 2 (Square) Weight: {neuron.weights[1]:.3f}")
        print(f" Membrane Voltage         : {neuron.v:.2f} mV")
        print("=" * 60)
        
        time.sleep(0.1)

if __name__ == "__main__":
    main()