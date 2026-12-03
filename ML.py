from sklearn.linear_model import Perceptron
import numpy as np
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.initializers import RandomNormal
#from keras.layers.serialization import activation
from keras.activations import relu

(x_train,y_train),(x_test,y_test)= mnist.load_data()
x_train.shape
x_train = x_train.reshape(x_train.shape[0],28*28)
x_train.shape
x_train = x_train/255.0
x_train.shape


model = Sequential()
w_init = RandomNormal(mean=1,stddev=1)
model.add(Dense(128, activation='sigmoid',kernel_initializer= w_init,input_dim=28*28))
model.add(Dense(128, activation='sigmoid',kernel_initializer= w_init))
model.add(Dense(10, activation='softmax',kernel_initializer= w_init,))
model.compile(loss='sparse_categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
model.summary()
model.fit(x_train,y_train,epochs=10,batch_size=128)


#preseptron parts
X = [[0,0],[0,1],[1,0],[1,1]]
Y = [0,0,0,1]

clf = Perceptron()
clf.fit(X,Y)
print(clf.predict([[1,0]]))

print('Accuracy:',clf.score(X,Y))


np.random.seed(42)

# ---------- Synthetic data: y = 2x + 1 + noise ----------
N = 200
x = np.random.rand(N, 1) * 10
y = 2.0 * x + 1.0 + np.random.randn(N, 1) * 2.0

# ---------- Model: y_hat = w * x + b,  loss = MSE ----------
def gradients(x_batch, y_batch, w, b):
    """Gradient of MSE over a given batch."""
    n = len(x_batch)
    err = (w * x_batch + b) - y_batch
    dw = (2.0 / n) * np.sum(err * x_batch)
    db = (2.0 / n) * np.sum(err)
    return dw, db

def mse(x, y, w, b):
    return np.mean((w * x + b - y) ** 2)

# ---------- 1) BATCH gradient descent ----------
# One update per epoch, using ALL N samples.
def batch_gd(x, y, lr=0.01, epochs=100):
    w, b = 0.0, 0.0
    for _ in range(epochs):
        dw, db = gradients(x, y, w, b)      # full dataset
        w -= lr * dw
        b -= lr * db
    return w, b

# ---------- 2) STOCHASTIC gradient descent ----------
# One update per SINGLE sample.
def sgd(x, y, lr=0.001, epochs=10):
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(epochs):
        for i in np.random.permutation(n):  # shuffle each epoch
            xi, yi = x[i:i+1], y[i:i+1]
            dw, db = gradients(xi, yi, w, b)  # one sample
            w -= lr * dw
            b -= lr * db
    return w, b

# ---------- 3) MINI-BATCH gradient descent ----------
# One update per batch of `batch_size` samples.
def minibatch_gd(x, y, lr=0.01, epochs=100, batch_size=32):
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(epochs):
        idx = np.random.permutation(n)
        for start in range(0, n, batch_size):
            batch = idx[start:start + batch_size]
            dw, db = gradients(x[batch], y[batch], w, b)
            w -= lr * dw
            b -= lr * db
    return w, b

# ---------- Compare ----------
print(f"true params: w=2.000 b=1.000\n")
for name, fn in [("Batch", batch_gd),
                 ("SGD", sgd),
                 ("Mini-batch", minibatch_gd)]:
    w, b = fn(x, y)
    print(f"{name:10s}  w={w:6.3f}  b={b:6.3f}  MSE={mse(x, y, w, b):6.3f}")

"""
Optimizers from scratch - run it and watch each one walk downhill.

The "loss" we minimise is a long, narrow valley:

    loss(x, y) = 0.5 * x**2 + 10 * y**2

  - Along x the valley is FLAT and long  (gentle slope, small gradient)
  - Along y the valley is STEEP and narrow (big gradient)
  - The bottom (the answer) is at (0, 0)

Real neural-network losses look like this a lot: some weights have huge
gradients, others tiny ones. That mismatch is exactly the problem every
optimizer below tries to fix.

Only numpy is needed. If matplotlib is installed, a picture of all the
paths is saved to optimizers_paths.png.
"""
#import numpy as np


def loss(w):
    x, y = w
    return 0.5 * x**2 + 10 * y**2


def grad(w):
    # derivative of the loss = which way is "uphill", and how steep
    x, y = w
    return np.array([x, 20 * y])


START = np.array([-8.0, 2.0])   # where every optimizer starts
STEPS = 60                      # how many steps each one gets


# ---------------------------------------------------------------------------
# 1. Plain gradient descent: "step straight downhill"
# ---------------------------------------------------------------------------
def gradient_descent(lr=0.09):
    w = START.copy(); path = [w.copy()]
    for _ in range(STEPS):
        g = grad(w)
        w = w - lr * g                      # same step size for every weight
        path.append(w.copy())
    return np.array(path)


# ---------------------------------------------------------------------------
# 2. Momentum: "a heavy ball rolling downhill"
#    v remembers the direction we've been going. Consistent directions
#    build up speed; directions that keep flipping (zig-zag) cancel out.
# ---------------------------------------------------------------------------
def momentum(lr=0.04, beta=0.7):
    w = START.copy(); v = np.zeros(2); path = [w.copy()]
    for _ in range(STEPS):
        g = grad(w)
        v = beta * v + g                    # 90% old velocity + today's push
        w = w - lr * v
        path.append(w.copy())
    return np.array(path)


# ---------------------------------------------------------------------------
# 3. AdaGrad: "each weight gets its own step size, and it keeps shrinking"
#    G adds up ALL past squared gradients forever.
#    Steep weight (big G)  -> small steps.  Flat weight (small G) -> big steps.
#    Problem: G only grows, so steps shrink towards zero and learning stalls.
# ---------------------------------------------------------------------------
def adagrad(lr=1.5, eps=1e-8):
    w = START.copy(); G = np.zeros(2); path = [w.copy()]
    for _ in range(STEPS):
        g = grad(w)
        G = G + g**2                        # running TOTAL, never forgets
        w = w - lr * g / (np.sqrt(G) + eps)
        path.append(w.copy())
    return np.array(path)


# ---------------------------------------------------------------------------
# 4. RMSProp: "AdaGrad with a short memory"
#    Same idea, but G is a moving AVERAGE (decay rate rho), so old gradients
#    fade out and the step size doesn't die.
# ---------------------------------------------------------------------------
def rmsprop(lr=0.3, rho=0.9, eps=1e-8):
    w = START.copy(); G = np.zeros(2); path = [w.copy()]
    for _ in range(STEPS):
        g = grad(w)
        G = rho * G + (1 - rho) * g**2      # average of recent squared grads
        w = w - lr * g / (np.sqrt(G) + eps)
        path.append(w.copy())
    return np.array(path)


# ---------------------------------------------------------------------------
# 5. Adam: "Momentum + RMSProp together"
#    m = momentum (which way to go)      -> the heavy ball
#    v = RMSProp average (how big a step) -> per-weight step sizes
#    m_hat / v_hat fix the fact that m and v start at 0 ("bias correction").
# ---------------------------------------------------------------------------
def adam(lr=0.5, b1=0.9, b2=0.999, eps=1e-8):
    w = START.copy(); m = np.zeros(2); v = np.zeros(2); path = [w.copy()]
    for t in range(1, STEPS + 1):
        g = grad(w)
        m = b1 * m + (1 - b1) * g           # momentum part
        v = b2 * v + (1 - b2) * g**2        # RMSProp part
        m_hat = m / (1 - b1**t)             # bias correction
        v_hat = v / (1 - b2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w.copy())
    return np.array(path)


def report(name, path):
    dist = np.linalg.norm(path, axis=1)          # distance from the answer (0,0)
    reached = np.argmax(dist < 0.1) if (dist < 0.1).any() else None
    ys = path[:12, 1]
    flips = int(np.sum(np.sign(ys[1:]) != np.sign(ys[:-1])))
    print(f"{name:<17} final loss {loss(path[-1]):10.5f}   "
          f"reached the bottom (<0.1 away) at step: "
          f"{reached if reached is not None else 'never':>5}   "
          f"y sign flips in first 12 steps (zig-zag): {flips}")


if __name__ == "__main__":
    runs = {
        "Gradient descent": gradient_descent(),
        "Momentum": momentum(),
        "AdaGrad": adagrad(),
        "RMSProp": rmsprop(),
        "Adam": adam(),
    }
    print(f"Start at {START}, loss {loss(START):.1f}. {STEPS} steps each.\n")
    for name, p in runs.items():
        report(name, p)

    # ---- learning rate experiment: the one knob every optimizer has ----
    print("\nLearning rate experiment (plain gradient descent, 60 steps):")
    for lr in [0.01, 0.05, 0.09, 0.11]:
        global_path = gradient_descent(lr)
        print(f"  lr={lr:<5} final loss = {loss(global_path[-1]):.4g}")

    # ---- why RMSProp was invented: AdaGrad's step size dies ----
    print("\nEffective step size on the flat x direction (lr / sqrt(G)):")
    g_ada, g_rms = 0.0, 0.0
    for step in range(1, 201):
        g = 1.0                                  # pretend the gradient stays 1
        g_ada += g**2                            # AdaGrad: total, never forgets
        g_rms = 0.9 * g_rms + 0.1 * g**2         # RMSProp: recent average
        if step in (1, 10, 50, 200):
            print(f"  step {step:>3}:  AdaGrad {1.5/np.sqrt(g_ada):.3f}   "
                  f"RMSProp {0.3/np.sqrt(g_rms):.3f}")

    # ---- Part 2: batch GD vs SGD vs mini-batch (how much data per step) ----
    # Fit a line y = a*x + b to 200 noisy points made from a=3, b=2.
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, 200); Y = 3 * X + 2 + rng.normal(0, 0.3, 200)

    def fit(batch_size, lr=0.1, epochs=20):
        a = b = 0.0; updates = 0
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch_size):
                i = idx[s:s + batch_size]
                err = a * X[i] + b - Y[i]
                a -= lr * 2 * np.mean(err * X[i])   # gradient of MSE wrt a
                b -= lr * 2 * np.mean(err)          # gradient of MSE wrt b
                updates += 1
        mse = np.mean((a * X + b - Y) ** 2)
        return a, b, mse, updates

    print("\nPart 2 - fitting y = 3x + 2 (20 passes over 200 points):")
    for name, bs in [("Batch GD (all 200)", 200), ("Mini-batch (32)", 32), ("SGD (1 point)", 1)]:
        a, b, mse, n = fit(bs)
        print(f"  {name:<20} a={a:5.2f}  b={b:5.2f}  MSE={mse:.4f}  weight updates={n}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, ys = np.meshgrid(np.linspace(-9, 2, 300), np.linspace(-2.5, 2.5, 300))
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.contour(xs, ys, 0.5 * xs**2 + 10 * ys**2, levels=25, colors="#cccccc", linewidths=0.7)
        for name, p in runs.items():
            ax.plot(p[:, 0], p[:, 1], marker="o", markersize=2.5, linewidth=1.2, label=name)
        ax.plot(0, 0, "k*", markersize=14)
        ax.set_title("Same valley, same start, 60 steps each")
        ax.set_xlabel("x  (flat direction)"); ax.set_ylabel("y  (steep direction)")
        ax.legend(); fig.tight_layout(); fig.savefig("optimizers_paths.png", dpi=130)
        print("\nSaved picture: optimizers_paths.png")
    except ImportError:
        print("\n(Install matplotlib to also get a picture of the paths.)")


#### recurrent RNN


"""
HCIA-AI V4.0, lesson 3.4: RNN -> LSTM -> Seq2Seq, as code you can run.

Part 1  RNN step by step (numpy)        - what "hidden state" and "memory" mean
Part 2  Vanishing gradient (numpy)      - why a plain RNN forgets long-ago inputs
Part 3  One LSTM step by hand (numpy)   - what the forget / input / output gates do
Part 4  Vanishing gradient in real layers (PyTorch) - RNN vs LSTM, measured
Part 5  Seq2Seq, trained (PyTorch)      - encoder -> fixed vector -> decoder

Parts 1-3 need only numpy. Parts 4-5 need PyTorch (pip install torch);
they are skipped if it isn't installed. Total run time: about 1-2 minutes on a laptop CPU.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# =============================================================================
# PART 1 - An RNN reading a sentence, one word at a time
# =============================================================================
# An RNN cell is ONE small formula applied again and again:
#
#     h_t = tanh( Wx @ x_t  +  Wh @ h_(t-1)  +  b )
#
#   x_t      = the current input (today's word)
#   h_(t-1)  = the hidden state = the RNN's "notes" about everything so far
#   h_t      = the updated notes
#
# The SAME Wx, Wh, b are used at every step (parameter sharing over time),
# which is why an RNN can read a sequence of any length.
print("=" * 70)
print("PART 1 - RNN reads 'this movie was great' one word at a time")
print("=" * 70)

vocab = ["this", "movie", "was", "great", "terrible"]
def one_hot(word):
    v = np.zeros(len(vocab)); v[vocab.index(word)] = 1; return v

hidden_size = 3
Wx = rng.normal(0, 0.8, (hidden_size, len(vocab)))   # input  -> hidden
Wh = rng.normal(0, 0.5, (hidden_size, hidden_size))   # hidden -> hidden (the memory link)
b = np.zeros(hidden_size)

def run_rnn(sentence):
    h = np.zeros(hidden_size)                         # empty notes at the start
    for word in sentence.split():
        h = np.tanh(Wx @ one_hot(word) + Wh @ h + b)
        print(f"  read {word!r:<11} -> hidden state h = {h}")
    return h

h_great = run_rnn("this movie was great")
print()
h_terrible = run_rnn("this movie was terrible")
print("\n  Same first 3 words, so the first 3 hidden states are identical.")
print("  Only the last word differs, and the final h (the sentence summary) differs.")
print("  A 'many-to-one' model (e.g. sentiment) puts a classifier on that final h.")


# =============================================================================
# PART 2 - Vanishing gradient: why plain RNNs forget
# =============================================================================
# Training uses Backpropagation Through Time (BPTT): the error at the END has to
# flow back through every step to reach early inputs. Each step multiplies the
# gradient by (Wh * tanh'), and tanh' <= 1. Multiply many numbers < 1 together
# and you get ~0: early inputs stop receiving any learning signal.
#
# LSTM adds a second path, the CELL STATE C, that is updated by ADDING:
#     C_t = f_t * C_(t-1) + i_t * (new info)
# Going back one step along C only multiplies by the forget gate f_t. If the
# network learns f_t ~ 1 ("keep this"), the gradient survives many steps.
print("\n" + "=" * 70)
print("PART 2 - How much gradient reaches an input from T steps ago?")
print("=" * 70)

H = 16
Wh_big = rng.normal(0, 0.9 / np.sqrt(H), (H, H))      # a typical small-weight RNN
print(f"  {'T steps back':>12} | {'plain RNN':>12} | {'LSTM cell path (f=0.95)':>24}")
for T in [1, 5, 10, 20, 50]:
    grad = np.eye(H); h = rng.normal(0, 0.5, H)
    for _ in range(T):                                 # chain rule, one step at a time
        h_new = np.tanh(Wh_big @ h)
        J = (1 - h_new**2)[:, None] * Wh_big           # d h_t / d h_(t-1)
        grad = J @ grad; h = h_new
    lstm_path = 0.95 ** T                              # product of forget gates
    print(f"  {T:>12} | {np.linalg.norm(grad, 2):>12.2e} | {lstm_path:>24.3f}")
print("  Plain RNN: the gradient collapses towards 0 (vanishing gradient).")
print("  LSTM: it shrinks slowly, so the network can still learn from far back.")
print("  (The opposite problem, exploding gradients, is handled with gradient clipping.)")


# =============================================================================
# PART 3 - One LSTM step by hand
# =============================================================================
# Three gates, each a sigmoid (0 = closed, 1 = open), all looking at [h_(t-1), x_t]:
#   forget gate f : what to ERASE from the cell state
#   input  gate i : what NEW info to WRITE (the candidate g = tanh(...))
#   output gate o : what part of the cell state to SHOW as h_t
#     C_t = f * C_(t-1) + i * g
#     h_t = o * tanh(C_t)
print("\n" + "=" * 70)
print("PART 3 - One LSTM step: the gates decide what to forget, write and show")
print("=" * 70)

C_prev = np.array([2.0, -1.0, 0.5])       # long-term memory carried so far
h_prev = np.array([0.1, 0.2, -0.1])
x = np.array([1.0, 0.0])                  # current input
z = np.concatenate([h_prev, x])           # every gate sees [h_prev, x]
W = {k: rng.normal(0, 1, (3, 5)) for k in "fiog"}
W["f"][0] += 3; W["f"][1] -= 3            # bias it so the example is readable:
                                          # keep memory slot 0, erase slot 1
f = sigmoid(W["f"] @ z); i = sigmoid(W["i"] @ z); o = sigmoid(W["o"] @ z)
g = np.tanh(W["g"] @ z)
C = f * C_prev + i * g
h = o * np.tanh(C)
print(f"  old cell state C_prev = {C_prev}")
print(f"  forget gate f         = {f}   <- near 1 keep, near 0 erase")
print(f"  input gate  i         = {i}")
print(f"  candidate   g         = {g}")
print(f"  new cell    C = f*C_prev + i*g = {C}")
print(f"  output gate o         = {o}")
print(f"  new hidden  h = o*tanh(C)      = {h}")
print("  Slot 0 kept its value (f~1); slot 1 was mostly wiped (f~0).")
print("  GRU is a lighter version: it MERGES forget+input into one 'update' gate")
print("  and adds a 'reset' gate, with no separate cell state.")


# =============================================================================
# PARTS 4 and 5 need PyTorch
# =============================================================================
try:
    import torch
    import torch.nn as nn
except ImportError:
    print("\nPyTorch not installed: skipping Parts 4-5 (pip install torch).")
    raise SystemExit

torch.manual_seed(0)


# =============================================================================
# PART 4 - Measure the vanishing gradient in REAL PyTorch layers
# =============================================================================
# Part 2 used toy numbers. Here we build actual nn.RNN and nn.LSTM layers, feed
# a random sequence, and ask autograd: how much does the LAST output depend on
# the FIRST input? (= the gradient that would teach the model about that input)
# Averaged over 20 randomly initialised layers.
print("\n" + "=" * 70)
print("PART 4 - Gradient from the last output back to the first input (real layers)")
print("=" * 70)

def grad_to_first_input(cell, length, trials=20):
    total = 0.0
    for seed in range(trials):
        torch.manual_seed(seed)
        layer = (nn.RNN if cell == "RNN" else nn.LSTM)(1, 32, batch_first=True)
        if cell == "LSTM":       # common practice: start the forget gate "open"
            for name, p in layer.named_parameters():   # (PyTorch gate order: i, f, g, o)
                if "bias_ih" in name:
                    p.data[32:64].fill_(1.0)
        x = torch.randn(1, length, 1, requires_grad=True)
        out, _ = layer(x)
        out[0, -1].sum().backward()                 # backpropagation through time
        total += x.grad[0, 0, 0].abs().item()       # signal that reached step 1
    return total / trials

print(f"  {'sequence length':>15} | {'plain RNN':>10} | {'LSTM':>10}")
for L in [2, 10, 25, 50, 100]:
    print(f"  {L:>15} | {grad_to_first_input('RNN', L):>10.1e} | {grad_to_first_input('LSTM', L):>10.1e}")
print("  At 50 steps the RNN passes back ~1e-11 of the signal: the first input")
print("  is effectively invisible to training. The LSTM passes ~1e-5, a million")
print("  times more, thanks to its additive cell-state path.")


# =============================================================================
# PART 5 - Seq2Seq: encoder -> fixed-size vector -> decoder
# =============================================================================
# Task: reverse a sequence of digits, e.g. 3 1 4 1 5 -> 5 1 4 1 3.
# Input and output lengths can differ in general (translation), so we use two
# LSTMs:
#   ENCODER reads the whole input and squeezes it into its final (h, C),
#           the "context vector" - ONE fixed-size vector, whatever the length.
#   DECODER starts from that vector and writes the output one token at a time,
#           feeding each predicted token back in as its next input.
# Weakness taught in the lesson: everything must fit in that one fixed vector,
# so long inputs lose information. That limitation is what attention and the
# Transformer (lesson 3.5) were invented to fix.
print("\n" + "=" * 70)
print("PART 5 - Seq2Seq reverses digit sequences")
print("=" * 70)

N_DIGITS, START = 10, 10                           # tokens 0-9, plus a START token
class Seq2Seq(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(11, 16)
        self.encoder = nn.LSTM(16, hidden, batch_first=True)
        self.decoder = nn.LSTM(16, hidden, batch_first=True)
        self.out = nn.Linear(hidden, N_DIGITS)

    def forward(self, src, tgt=None):
        _, state = self.encoder(self.embed(src))   # state = the context vector
        token = torch.full((src.size(0), 1), START)
        logits = []
        for t in range(src.size(1)):
            o, state = self.decoder(self.embed(token), state)
            step = self.out(o)                     # scores for the next digit
            logits.append(step)
            # teacher forcing in training: feed the correct digit back in
            token = tgt[:, t:t + 1] if tgt is not None else step.argmax(-1)
        return torch.cat(logits, 1)

def digits(n, length):
    src = torch.randint(0, N_DIGITS, (n, length))
    return src, src.flip(1)                        # target = reversed input

def train_seq2seq(length, steps=1500):
    torch.manual_seed(2)
    model = Seq2Seq(); opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(steps):
        src, tgt = digits(64, length)
        loss = nn.functional.cross_entropy(model(src, tgt).reshape(-1, N_DIGITS), tgt.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return model

for L in [5, 15]:
    model = train_seq2seq(L)
    src, tgt = digits(1000, L)
    with torch.no_grad():
        pred = model(src).argmax(-1)               # no teacher forcing at test time
    per_digit = (pred == tgt).float().mean().item()
    whole = (pred == tgt).all(1).float().mean().item()
    print(f"  length {L:>2}: digits correct {per_digit:5.0%}, whole sequence correct {whole:5.0%}")
    print(f"     example  in: {src[0].tolist()}")
    print(f"             out: {pred[0].tolist()}")
print("  Same model size and training. Longer inputs = more to squeeze into one")
print("  context vector = more mistakes. That bottleneck is why attention was invented.")