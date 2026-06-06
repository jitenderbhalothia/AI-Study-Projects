# Telecom Q&A Transformer with Human Feedback Loop

A character-level GPT-style Transformer built completely from scratch using PyTorch. This model is designed to read structured telecommunication manuals and learn to answer domain-specific technical questions (such as gNB configurations, path loss calculations, and mobility metrics).

Instead of relying on high-level libraries like Hugging Face, this repository implements the raw neural network components—including Causal Multi-Head Self-Attention, Position Embeddings, and Residual Blocks—directly in PyTorch.

---

## 🚀 Key Features

* **Decoupled Architecture:** Separate `train.py` (pre-training/overfitting on base domain knowledge) and `infer.py` (interactive execution).
* **Inference-Time Fine-Tuning:** If the model generates an incorrect answer, you can use a custom CLI command to instantly fine-tune the weights on the correct response.
* **Experience Replay Buffer:** To prevent "catastrophic forgetting" during live corrections, the model retains previous corrections and replays them dynamically during mini-batch updates.
* **Controllable Generation:** Includes live CLI toggles for **Temperature** (controlling randomness) and **Top-K Sampling** (filtering out low-probability character paths).

---

## 🛠️ Project Structure

```text
├── train.py            # Pre-trains the model on base docs and saves checkpoints
├── infer.py            # Interactive CLI loop with live fine-tuning capabilities
├── Data_sample.txt     # Your raw domain text/documentation
├── model_checkpoint.pt # Saved weights, vocab dictionaries, and hyperparams (git-ignored)
└── README.md           # Project documentation