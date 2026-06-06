import torch
import torch.nn as nn
import torch.nn.functional as F
import random

checkpoint_path = 'model_checkpoint.pt'

# --- Load checkpoint ---
print(f"Loading model from: {checkpoint_path}")
ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

device      = 'cuda' if torch.cuda.is_available() else 'cpu'
chars       = ckpt['chars']
char_to_int = ckpt['char_to_int']
int_to_char = ckpt['int_to_char']
hp          = ckpt['hyperparams']

vocab_size = hp['vocab_size']
block_size = hp['block_size']
n_embd     = hp['n_embd']
n_head     = hp['n_head']
n_layer    = hp['n_layer']

encode = lambda s: [char_to_int[c] for c in s if c in char_to_int]
decode = lambda l: ''.join([int_to_char[i] for i in l])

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
        self.blocks  = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f   = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + \
            self.position_embedding_table(torch.arange(T, device=device))
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_vals[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

model = SimpleTransformer().to(device)
model.load_state_dict(ckpt['model_state'])
model.eval()

# Fine-tuning optimizer — small lr to avoid overwriting what was already learned
ft_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Replay buffer: stores (prompt, correct_answer) pairs from past corrections
# so each new correction also replays old ones to fight catastrophic forgetting
correction_buffer = ckpt.get('corrections', [])

ft_steps = 150   # gradient steps per correction session

def finetune_on_correction(prompt, correct_answer):
    """Run ft_steps gradient updates on the correction + replay past corrections."""
    new_pair = (prompt, correct_answer)
    correction_buffer.append(new_pair)

    # Build the pool: new correction repeated 3x + random sample of past ones
    pool = [new_pair] * 3
    if len(correction_buffer) > 1:
        pool += random.sample(correction_buffer[:-1],
                              min(3, len(correction_buffer) - 1))

    model.train()
    print(f"  Fine-tuning for {ft_steps} steps on {len(pool)} examples "
          f"({len(correction_buffer)} corrections total)...")

    losses = []
    for step in range(ft_steps):
        prompt_text, answer_text = random.choice(pool)
        sequence = prompt_text + answer_text + "\n"
        tokens = encode(sequence)
        if len(tokens) < 2:
            continue
        # Truncate to block_size if needed
        tokens = tokens[:block_size + 1]
        x = torch.tensor([tokens[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([tokens[1:]],  dtype=torch.long, device=device)

        logits, loss = model(x, y)
        ft_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        ft_optimizer.step()
        losses.append(loss.item())

    model.eval()
    avg_loss = sum(losses) / len(losses) if losses else 0
    print(f"  Done. Avg loss over correction steps: {avg_loss:.4f}")

    # Save updated weights + correction buffer back to checkpoint
    ckpt['model_state'] = model.state_dict()
    ckpt['corrections'] = correction_buffer
    torch.save(ckpt, checkpoint_path)
    print(f"  Checkpoint updated ({checkpoint_path})\n")

# --- Interactive loop ---
# --- Interactive loop ---
print("\nModel ready.")
print("=" * 60)
print("Trained 5G NR Domains & Example Prompts:")
print("  1. 5G NR Random Access (RACH) Procedure")
print("     -> Q: How does the 2-step RACH optimization reduce latency?")
print("  2. Xn-Based Handover Execution")
print("     -> Q: Which interface is used to initiate a handover between the source and target gNodeB?")
print("  3. Uplink Closed-Loop Power Control")
print("     -> Q: Why does 5G NR employ Uplink Closed-Loop Power Control?")
print("=" * 60)
print("System Commands:")
print("  :correct <answer>   — correct the last output and fine-tune")
print("  :tokens <n>         — generation length (default 150)")
print("  :temp <float>       — temperature, e.g. 0.5 / 1.0 / 1.5 (default 1.0)")
print("  :topk <n>           — top-k sampling, 0 = off (default off)")
print("  :ftsteps <n>        — fine-tune steps per correction (default 150)")
print("  :corrections        — list stored corrections")
print("  :settings           — show current settings")
print("  :quit               — exit\n")

max_new_tokens = 150
temperature    = 1.0
top_k          = None
last_prompt    = None   # tracks the most recent prompt for :correct

while True:
    try:
        user_input = input("Prompt> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        break

    if not user_input:
        continue

    if user_input == ':quit':
        break

    if user_input == ':settings':
        print(f"  tokens={max_new_tokens}  temp={temperature}  "
              f"top_k={top_k}  ft_steps={ft_steps}\n")
        continue

    if user_input == ':corrections':
        if not correction_buffer:
            print("  No corrections stored yet.\n")
        else:
            for i, (p, a) in enumerate(correction_buffer, 1):
                print(f"  [{i}] Prompt : {p.strip()}")
                print(f"       Answer : {a.strip()}")
            print()
        continue

    if user_input.startswith(':correct '):
        if last_prompt is None:
            print("  No prompt to correct — run a prompt first.\n")
            continue
        correct_answer = user_input[len(':correct '):]
        finetune_on_correction(last_prompt, correct_answer)
        print(f"  Try the same prompt again to see the improvement.\n")
        continue

    if user_input.startswith(':tokens '):
        try:
            max_new_tokens = int(user_input.split()[1])
            print(f"  tokens = {max_new_tokens}\n")
        except ValueError:
            print("  Usage: :tokens <int>\n")
        continue

    if user_input.startswith(':temp '):
        try:
            temperature = float(user_input.split()[1])
            print(f"  temperature = {temperature}\n")
        except ValueError:
            print("  Usage: :temp <float>\n")
        continue

    if user_input.startswith(':topk '):
        try:
            v = int(user_input.split()[1])
            top_k = v if v > 0 else None
            print(f"  top_k = {top_k}\n")
        except ValueError:
            print("  Usage: :topk <int>  (0 to disable)\n")
        continue

    if user_input.startswith(':ftsteps '):
        try:
            ft_steps = int(user_input.split()[1])
            print(f"  ft_steps = {ft_steps}\n")
        except ValueError:
            print("  Usage: :ftsteps <int>\n")
        continue

    # --- Normal generation ---
    encoded = encode(user_input)
    if not encoded:
        print("  [No known characters in prompt]\n")
        continue

    last_prompt = user_input   # remember for potential :correct
    context = torch.tensor([encoded], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(context, max_new_tokens=max_new_tokens,
                                   temperature=temperature, top_k=top_k)

    full_output = decode(generated[0].tolist())

    # Strip the prompt echo from the front
    generated_only = full_output[len(user_input):]

    # Pick the first non-empty line — skips leading newlines when model is unsure
    lines = generated_only.split("\n")
    answer = next((l.strip() for l in lines if l.strip()), None)

    print(f"\n[temp={temperature}, top_k={top_k}, tokens={max_new_tokens}]")
    if answer:
        print(f"--- Answer ---\n{answer}\n")
        print("  (If wrong, type: :correct <right answer>)\n")
    else:
        print("  [No answer — prompt phrasing not recognized by model]\n")
        print("  Tip: Teach it with ->  :correct <right answer>")
        print("       Or try asking a question from one of these 3 trained areas:\n")
        print("       1. 5G NR Random Access (RACH) Procedure")
        print("          e.g., 'Q: How does the 2-step RACH optimization reduce latency?'\n")
        print("       2. Xn-Based Handover Execution")
        print("          e.g., 'Q: Which interface is used to initiate a handover between the source and target gNodeB?'\n")
        print("       3. Uplink Closed-Loop Power Control")
        print("          e.g., 'Q: Why does 5G NR employ Uplink Closed-Loop Power Control?'\n")