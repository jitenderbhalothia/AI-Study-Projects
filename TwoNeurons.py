import os
import msvcrt
import numpy as np

class PermanentNeuron:
    def __init__(self):
        self.v_rest = -70.0
        self.v_thresh = -55.0
        self.v_reset = -75.0
        self.tau = 5.0  # Slowed down leak
        self.v = self.v_rest
        self.weight = 0.5 
        self.trace = 0.0
        self.spiked = False

    def process(self, input_pulse, advance_time):
        if self.spiked: 
            self.v = self.v_reset
            self.spiked = False
            
        # Inject electricity from input
        current_input = self.weight * input_pulse * 40.0
        self.v += current_input
        
        # Only leak voltage and decay trace if the user presses Spacebar
        if advance_time:
            self.v += (-(self.v - self.v_rest)) / self.tau
            self.trace *= 0.5

        if self.v >= self.v_thresh:
            self.spiked = True
            self.v = 40.0
            self.trace += input_pulse
        return self.spiked

    def reward_or_punish(self, feedback_type):
        if feedback_type == "REWARD": self.weight += 0.15 * self.trace
        elif feedback_type == "PUNISH": self.weight -= 0.15 * self.trace
        self.weight = np.clip(self.weight, 0.0, 1.5)
        self.trace = 0.0 # Clear trace after learning

class ForgettingNeuron:
    def __init__(self):
        self.v_rest = -70.0
        self.v_thresh = -55.0
        self.v_reset = -75.0
        self.tau = 5.0
        self.v = self.v_rest
        self.baseline = 0.5
        self.weight = 0.5 
        self.trace = 0.0
        self.spiked = False

    def process(self, input_pulse, advance_time):
        if self.spiked: 
            self.v = self.v_reset
            self.spiked = False
            
        current_input = self.weight * input_pulse * 25.0
        self.v += current_input

        if advance_time:
            # Passive biological leak
            self.v += (-(self.v - self.v_rest)) / self.tau
            self.trace *= 0.5
            # Passive forgetting leak (Happens much slower, only when time moves)
            self.weight -= (self.weight - self.baseline) * 0.05

        if self.v >= self.v_thresh:
            self.spiked = True
            self.v = 40.0
            self.trace += input_pulse
        return self.spiked

    def reward_or_punish(self, feedback_type):
        if feedback_type == "REWARD": self.weight += 0.15 * self.trace
        elif feedback_type == "PUNISH": self.weight -= 0.15 * self.trace
        self.weight = np.clip(self.weight, 0.0, 1.5)
        self.trace = 0.0

def main():
    n_perm = PermanentNeuron()
    n_forget = ForgettingNeuron()
    
    msg_p, msg_f = "Waiting...", "Waiting..."
    feed_p, feed_f = "Idle", "Idle"

    # Initial screen draw
    os.system('cls' if os.name == 'nt' else 'clear')
    
    while True:
        pulse_p, pulse_f = 0.0, 0.0
        advance_time = False
        
        # THE SIMULATION WAITS HERE UNTIL YOU PRESS A KEY
        key = msvcrt.getch().decode('utf-8').lower()
        
        if key == 'q': 
            break
        
        # 1. INPUTS
        elif key == '1': pulse_p = 1.0; feed_p, feed_f = "Idle", "Idle"
        elif key == '2': pulse_f = 1.0; feed_p, feed_f = "Idle", "Idle"
        elif key == '3': pulse_p = 1.0; pulse_f = 1.0; feed_p, feed_f = "Idle", "Idle"
            
        # 2. FEEDBACK
        elif key == 'a': n_perm.reward_or_punish("REWARD"); feed_p = "REWARDED (+)"
        elif key == 'z': n_perm.reward_or_punish("PUNISH"); feed_p = "PUNISHED (-)"
        elif key == 'k': n_forget.reward_or_punish("REWARD"); feed_f = "REWARDED (+)"
        elif key == 'm': n_forget.reward_or_punish("PUNISH"); feed_f = "PUNISHED (-)"
            
        # 3. ADVANCE TIME (The Leak)
        elif key == ' ': 
            advance_time = True
            feed_p, feed_f = "Time Advanced", "Time Advanced"

        # Update neurons based on your precise keystroke
        spike_p = n_perm.process(pulse_p, advance_time)
        spike_f = n_forget.process(pulse_f, advance_time)
        
        # Update Display Messages
        if spike_p: msg_p = "💥 [SPIKE] Action Potential Fired!"
        elif pulse_p == 1.0: msg_p = "⚡ Injected charge..."
        elif advance_time: msg_p = "Waiting..."

        if spike_f: msg_f = "💥 [SPIKE] Action Potential Fired!"
        elif pulse_f == 1.0: msg_f = "⚡ Injected charge..."
        elif advance_time: msg_f = "Waiting..."

        # Render Interface
        os.system('cls' if os.name == 'nt' else 'clear')
        print("=" * 70)
        print("              STEP-BY-STEP TWIN BRAIN LABORATORY                      ")
        print("=" * 70)
        print(" INPUTS      : [1] Pulse Perm    [2] Pulse Forget    [3] PULSE BOTH")
        print(" FEEDBACK    : [A/Z] Reward/Punish Perm      [K/M] Reward/Punish Forget")
        print(" CLOCK TICK  : [Spacebar] Let Time Pass (Causes Voltage & Memory Leak)")
        print(" EXIT        : [Q] Quit")
        print("-" * 70)
        print(f" [NEURON 1: PERMANENT]")
        print(f"  • Current Weight : {n_perm.weight:.4f}")
        print(f"  • Synapse Trace  : {n_perm.trace:.4f}")
        print(f"  • Brain Output   : {msg_p}")
        print(f"  • Last Action    : {feed_p}")
        print("-" * 70)
        print(f" [NEURON 2: FORGETTING]")
        print(f"  • Current Weight : {n_forget.weight:.4f}")
        print(f"  • Synapse Trace  : {n_forget.trace:.4f}")
        print(f"  • Brain Output   : {msg_f}")
        print(f"  • Last Action    : {feed_f}")
        print("=" * 70)
        print(f" Internal Voltages -> Perm: {n_perm.v:.1f}mV | Forget: {n_forget.v:.1f}mV")
        print("=" * 70)

if __name__ == "__main__":
    main()