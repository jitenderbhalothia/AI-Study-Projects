import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Hyperparameters ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
block_size = 256
batch_size = 8
n_embd = 128
n_head = 4
n_layer = 4
learning_rate = 1e-3
max_iters = 3000
checkpoint_path = 'model_checkpoint.pt'

# --- Build training corpus ---
# This opens your local 'Data_sample.txt' file that you updated
with open('Data_sample.txt', 'r', encoding='utf-8') as f:
    doc_text = f.read()

qa_pairs = """
Q: What is the purpose of the 5G NR Random Access (RACH) procedure?
A: It allows a User Equipment (UE) to establish a dedicated radio link with the gNodeB.

Q: What parameters are carried in Msg2 (Random Access Response) during the 4-step RACH?
A: A Temporary Cell Radio Network Temporary Identifier (TC-RNTI), a Timing Advance (TA) command, and an Uplink Grant.

Q: How does the 2-step RACH optimization reduce latency?
A: It combines the preamble and PUSCH payload into MsgA, and combines the RAR and contention resolution steps into MsgB.

Q: What event triggers a Measurement Report during an Xn-based handover?
A: Event A3, which occurs when a neighbor cell becomes better than the serving cell by an offset.

Q: Which interface is used to initiate a handover between the source and target gNodeB?
A: The Xn interface.

Q: What action does the target gNodeB request from the AMF at the end of a handover?
A: It signals the Access and Mobility Management Function (AMF) to update the user plane path.

Q: Why does 5G NR employ Uplink Closed-Loop Power Control?
A: To dynamically correct the UE transmission power to mitigate shadow fading and path loss, maintaining the target SINR at the gNodeB.

Q: Which metrics does the gNodeB measure to compute Transmit Power Control (TPC) commands?
A: The block error rate (BLER) and sounding reference signal (SRS) transmissions from the UE.

Q: Where are TPC commands embedded for the UE to decode?
A: Inside Downlink Control Information (DCI) formats 1_0 or 1_1 on the PDCCH, or group-scrambled via DCI format 2_2.

Q: Which physical channels have their output power modified by the closed-loop correction factor?
A: The Physical Uplink Shared Channel (PUSCH) and Physical Uplink Control Channel (PUCCH).
"""

# Combines the file content with the updated Q&A pairs
text = doc_text + "\n" + qa_pairs * 12

# --- Tokenizer ---
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_char = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [char_to_int[c] for c in s if c in char_to_int]
decode = lambda l: ''.join([int_to_char[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long, device=device)

def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# --- Model ---
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        wei = q @ k.transpose(-2, -1) * (C**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        return wei @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj  = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class SimpleTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f   = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=device))
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))

        return logits, loss

# --- Training ---
model = SimpleTransformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print(f"Device: {device} | Vocab: {vocab_size} chars | Corpus: {len(data)} tokens")
print("--- Training ---")

for iter in range(max_iters):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if iter % 500 == 0:
        print(f"  Step {iter:4d}: loss = {loss.item():.4f}")

print(f"  Step {max_iters}: loss = {loss.item():.4f}")

# --- Save checkpoint (weights + vocab + hyperparams) ---
torch.save({
    'model_state': model.state_dict(),
    'chars': chars,
    'char_to_int': char_to_int,
    'int_to_char': int_to_char,
    'hyperparams': {
        'vocab_size': vocab_size,
        'block_size': block_size,
        'n_embd': n_embd,
        'n_head': n_head,
        'n_layer': n_layer,
    }
}, checkpoint_path)

print(f"\nModel saved to: {checkpoint_path}")