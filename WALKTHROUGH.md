# microgpt-rs: How It Works

A walkthrough of a complete GPT implementation in one file of Rust.
Ported from [@karpathy's microgpt.py](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95).

No prior knowledge of machine learning, neural networks, or calculus is assumed.

---

## What does this program do?

It learns to generate human names. You give it a list of 32,000 real names
(emma, olivia, liam, noah, ...) and it figures out the patterns — which letters
tend to follow which, how long names usually are, what they tend to start and
end with. Then it invents new names that sound plausible but never existed:
*jania, belia, marish, danari*.

This is a **language model** — a program that learns statistical patterns in
text and can generate more of it. ChatGPT, Claude, and other AI assistants are
the same idea, just scaled up from 4,192 learnable numbers to trillions.

## How does a computer "learn"?

The key idea is embarrassingly simple:

1. **Make a guess.** Given the letters "em", guess what comes next.
2. **Measure how wrong you were.** The answer was "m", but you guessed "a" —
   that's a big error. If you'd guessed "m" with high confidence, that's a
   small error.
3. **Figure out which direction to adjust.** For each of the 4,192 parameters
   (numbers) in the model, calculate: "if I increased this number by a tiny
   amount, would the error get bigger or smaller?"
4. **Nudge every parameter slightly in the right direction.**
5. **Repeat 1,000 times with different names.**

Step 3 is the hard part. The program uses **calculus** (specifically,
derivatives) to efficiently compute which direction to nudge all 4,192
parameters at once. This is what the autograd engine does.

---

## Part 1: The Autograd Engine

### What is a gradient?

A gradient is a fancy word for "which way is downhill."

Imagine you're standing on a hilly landscape in fog, trying to find the lowest
point (the valley). You can't see the valley, but you can feel the slope under
your feet. If the ground slopes downward to the left, you take a step left.
That's gradient descent.

In our case:
- The "landscape" is the **loss function** — a measure of how wrong the model is
- The "position" is the values of all 4,192 parameters
- The "gradient" tells us which direction to nudge each parameter to make the
  loss go down (i.e., make the model less wrong)

### What is a derivative?

A derivative measures how much one thing changes when you change another thing
by a tiny amount.

If `y = 3x`, then the derivative dy/dx = 3: increasing x by 1 increases y by 3.

If `y = x²`, then dy/dx = 2x: at x=5, increasing x by 0.001 increases y by
about 0.01 (= 2 * 5 * 0.001).

Some derivatives you need for this program:
- `d(a + b)/da = 1` — adding doesn't amplify changes
- `d(a * b)/da = b` — multiplying by b amplifies changes by a factor of b
- `d(e^a)/da = e^a` — the exponential is its own derivative
- `d(ln(a))/da = 1/a` — the log's derivative is the reciprocal
- `d(a^n)/da = n * a^(n-1)` — the power rule

### What is the chain rule?

The chain rule is how you compute derivatives through a sequence of operations.

If `y = f(g(x))`, then `dy/dx = dy/dg * dg/dx`.

In English: the overall rate of change equals the product of each step's rate
of change.

Example: `c = a * b`, then `loss = c + 5`
- `d(loss)/d(c) = 1` (adding 5 doesn't depend on c)
- `d(c)/d(a) = b` (from the multiplication rule)
- `d(loss)/d(a) = d(loss)/d(c) * d(c)/d(a) = 1 * b = b`

If b = 3, then increasing `a` by 0.001 increases the loss by 0.003.

**This is ALL that autograd does.** It records every operation and its local
derivative, then multiplies them backward through the chain to get the
derivative of the loss with respect to every parameter.

### How the autograd engine records operations

Every arithmetic operation creates a **node** in a graph. For example:

```
a = 3.0  (leaf node — no operation, just a value)
b = 2.0  (leaf node)
c = a * b  →  Node { data: 6.0, children: [a, b], local_grads: [2.0, 3.0] }
                      ↑                             ↑
                      the result                     d(a*b)/da=b=2, d(a*b)/db=a=3
```

After the forward pass builds up a chain of these nodes all the way to the
loss, `backward()` walks the chain in reverse, multiplying local gradients
along the way (the chain rule), until every parameter knows its gradient.

### The arena design (a Rust detail)

All nodes live in a flat array (`Vec<Node>`). A `Value` is just an integer
index into this array (4 bytes, trivially copyable). Nodes are appended in
order during the forward pass, so the array is already sorted correctly for
backward — we just iterate it in reverse.

Between training steps, we `truncate()` the array back down to just the
parameter nodes (keeping their learned values but discarding all the
intermediate computation). The next step builds a new computation graph on top.

```
Arena during training step:

  [ param0, param1, ..., param4191, add_node, mul_node, exp_node, ... , loss_node ]
    ←── parameters (persist) ───→   ←── computation graph (discarded each step) ──→
```

### The backward pass

```rust
fn backward(&mut self, loss: Value) {
    self.nodes[loss].grad = 1.0;  // d(loss)/d(loss) = 1 (trivially)
    for each node, in reverse order {
        for each child of this node {
            child.grad += local_grad * node.grad;  // the chain rule
        }
    }
}
```

The `+=` is important: if a parameter is used multiple times (e.g., the same
weight applied to different inputs), its gradient accumulates from all uses.

After this single loop, every parameter's `.grad` field contains the answer to:
"how much does the loss change if I increase this parameter by a tiny amount?"

---

## Part 2: Neural Network Building Blocks

### Linear layer (matrix-vector multiply)

The most fundamental operation. A weight matrix W transforms an input vector x
into an output vector y:

```
Input x:  [x0, x1, x2]  (3 numbers)

Weight matrix W:          Output y:
  [w00, w01, w02]         y0 = w00*x0 + w01*x1 + w02*x2
  [w10, w11, w12]    →    y1 = w10*x0 + w11*x1 + w12*x2
                          (2 numbers)
```

Each row of W is a "neuron" — it computes a weighted sum of the inputs. The
weights determine what combination of inputs each neuron responds to. Training
adjusts these weights so the neurons detect useful patterns.

A 3→2 linear layer has 6 parameters (the entries of W). This model has linear
layers of sizes 16→16, 16→64, 64→16, and 16→27.

### Softmax (turning scores into probabilities)

The model outputs raw scores (called "logits") — one per possible next
character. A higher score means the model thinks that character is more likely.
But these scores can be any number (positive, negative, large, small).

Softmax converts them into proper probabilities (between 0 and 1, summing to 1)
using the exponential function:

```
logits:   [ 2.0,   1.0,   0.1 ]
exp:      [ 7.39,  2.72,  1.11 ]   (e^2.0 = 7.39, etc.)
sum:        11.22
softmax:  [ 0.659, 0.242, 0.099 ]  (each divided by 11.22)
```

The exponential amplifies differences — a logit of 2.0 gets ~7x the
probability of a logit of 0.1. This is how the model expresses varying
degrees of confidence.

### RMS normalization (keeping numbers well-behaved)

As data flows through many multiply-and-add operations, numbers can drift to
be very large or very small. This causes problems:
- Very large numbers → exp() overflows → NaN → everything breaks
- Very small numbers → gradients vanish → no learning happens

RMS normalization rescales a vector so its root-mean-square equals 1:

```
x = [3.0, 4.0]
mean(x²) = (9 + 16) / 2 = 12.5
rms = sqrt(12.5) ≈ 3.54
normalized = [3.0/3.54, 4.0/3.54] ≈ [0.85, 1.13]
```

The relative magnitudes are preserved, but the overall scale is normalized.

### ReLU (introducing non-linearity)

ReLU is the simplest possible non-linear function: `relu(x) = max(0, x)`.
Positive values pass through unchanged; negative values become zero.

Why is this needed? Without a non-linearity between linear layers, stacking
them would just produce one big linear layer (a matrix times a matrix is still
a matrix). The network could only learn linear relationships.

With ReLU between layers, the network can learn complex, non-linear patterns
like "if this feature is present AND that one isn't, then..."

---

## Part 3: The GPT Model

### The prediction task

For the name "emma", the model is trained on this sequence:

```
Step 0: See BOS     → predict 'e'  (what letter starts this name?)
Step 1: See 'e'     → predict 'm'  (given it starts with 'e', what's next?)
Step 2: See 'm'     → predict 'm'  (given 'em', what's next?)
Step 3: See 'm'     → predict 'a'  (given 'emm', what's next?)
Step 4: See 'a'     → predict BOS  (given 'emma', is the name done? yes.)
```

At each step, the model sees all previous characters (not just the latest one)
and outputs 27 probabilities — one for each possible next character, plus
the BOS end-of-name token.

### The architecture

Each call to `gpt()` does:

**1. Embedding lookup:** Convert the token into a vector of 16 numbers.
The model learns these vectors during training — characters used in similar
contexts end up with similar vectors.

**2. Self-attention:** Let the current token "look at" all previous tokens
to gather context. This is what makes transformers powerful — when predicting
what follows "emm", the model can look back at the 'e' at the start to inform
its decision.

**3. Feed-forward network (MLP):** Process the gathered information through a
small two-layer neural network (16 → 64 → 16 dimensions).

**4. Output projection:** Convert the 16-dim hidden state into 27 scores (one
per vocabulary token).

### Self-attention in more detail

Self-attention is the key innovation that makes transformers work. Here's the
intuition:

Each token produces three vectors by multiplying with learned weight matrices:
- **Query (Q):** "What am I looking for?" (what context would help predict the next token?)
- **Key (K):** "What do I contain?" (what kind of context does this token provide?)
- **Value (V):** "What is my information?" (the actual information to pass along)

The attention score between the current token and a past token is the **dot
product** of their query and key vectors. A high dot product means "this past
token is relevant to the current prediction."

These scores go through softmax to become weights that sum to 1. Then the
output is a weighted sum of value vectors — tokens with higher attention
weights contribute more information.

```
Current token: 'a' in "emm[a]"
                     attention
  Past token    Key           Query of 'a'     Score    Weight
  ─────────────────────────────────────────────────────────
  BOS           [0.2, -0.1]   [0.3, 0.5]  →    0.01  →  0.05
  'e'           [0.8, 0.3]    [0.3, 0.5]  →    0.39  →  0.35
  'm'           [0.1, 0.7]    [0.3, 0.5]  →    0.38  →  0.34
  'm'           [0.1, 0.6]    [0.3, 0.5]  →    0.33  →  0.26
                                                         ────
                                                         1.00
  Output = 0.05 * V_bos + 0.35 * V_e + 0.34 * V_m1 + 0.26 * V_m2
```

(Numbers are illustrative, not from the actual model.)

**Multiple heads:** The 16-dim embedding is split into 4 heads of 4 dims each.
Each head computes attention independently — one might learn to track vowel
patterns, another consonant clusters, another positional relationships. Their
outputs are concatenated back together.

### Residual connections

After each attention and MLP block, the input is **added back** to the output:

```
x = attention(x) + x
x = mlp(x) + x
```

This creates a "highway" for information and gradients to flow through the
network. Without it, gradients would have to pass through every single
operation in every layer, and they'd shrink to near-zero (the "vanishing
gradient problem"). With the residual connection, even if a layer does nothing
useful, the gradient can skip right past it.

### KV cache

When generating a name one character at a time, we call `gpt()` for each new
character. But the keys and values for previous characters don't change — the
model already computed them. The KV cache stores them so only the new token's
Q, K, and V need to be computed. Without the cache, we'd have to reprocess the
entire sequence at every step.

---

## Part 4: Training

### The loss function (how wrong is the model?)

After the model predicts probabilities for the next character, we measure the
error using **cross-entropy loss**: `-log(probability assigned to the correct
answer)`.

```
If the correct next character is 'm':
  Model predicts p('m') = 0.90  →  loss = -log(0.90) = 0.11  (small — good!)
  Model predicts p('m') = 0.50  →  loss = -log(0.50) = 0.69  (medium)
  Model predicts p('m') = 0.01  →  loss = -log(0.01) = 4.61  (large — bad!)
  Random guessing: p('m') = 1/27 →  loss = -log(1/27) = 3.30  (baseline)
```

We average the loss across all positions in the name. Over training, this
average goes from ~3.3 (random) down to ~1.95 (the model has learned patterns).

### The optimizer (how to adjust parameters)

After `backward()` computes d(loss)/d(param) for every parameter, the optimizer
uses those gradients to update the parameters. This model uses **Adam**, which
is smarter than basic gradient descent:

**Momentum:** Instead of reacting to each step's gradient independently, Adam
keeps a running average of recent gradients. If the gradient has been pointing
left for the last 10 steps, Adam moves more confidently leftward, even if the
current step's gradient briefly points right. This prevents zig-zagging.

**Adaptive learning rate:** Parameters whose gradients are consistently large
get smaller updates (they're already moving fast enough). Parameters with small
gradients get larger updates (they need more of a push). Each parameter
effectively gets its own step size.

**Learning rate decay:** We start with big steps (lr = 0.01) and linearly
decrease to zero. Big steps at the start help explore the loss landscape
quickly; small steps at the end fine-tune carefully.

---

## Part 5: Inference (Generating Names)

After training, the model's 4,192 parameters encode patterns learned from
32,000 real names. To generate a new name:

1. Start with the BOS (beginning-of-sequence) token
2. Run the model to get 27 probabilities for the next character
3. **Sample** a character randomly, weighted by the probabilities
4. Feed that character back in, get probabilities for what follows
5. Repeat until the model outputs BOS again (end of name)

### Temperature

Before sampling, we divide the logits by a **temperature** parameter:

```
Raw logits:    [2.0, 1.0, 0.1, ...]

temp = 0.5:   [4.0, 2.0, 0.2, ...]  → softmax is sharper, top choice dominates
temp = 1.0:   [2.0, 1.0, 0.1, ...]  → model's raw probabilities
temp = 2.0:   [1.0, 0.5, 0.05, ...] → softmax is flatter, more randomness
```

Low temperature → conservative, predictable names (lots of "anna", "emma")
High temperature → creative, unusual names (but possibly gibberish)

This model uses temperature = 0.5, which produces plausible but varied names
like: jania, belia, marish, danari, sailon, kennin.

### Why "sample" and not just pick the best?

If we always picked the highest-probability character (called "greedy
decoding"), we'd get the same name every time. Sampling introduces variety.
But the probabilities ensure common patterns are favored — you won't get
"xqzw" because the model assigns near-zero probability to those sequences.

---

## By the Numbers

| What | Value |
|------|-------|
| Training data | 32,033 names |
| Vocabulary | 27 tokens (a-z + BOS) |
| Learnable parameters | 4,192 |
| Embedding dimension | 16 |
| Attention heads | 4 (each with dimension 4) |
| Transformer layers | 1 |
| Training steps | 1,000 |
| Graph nodes per step | ~130,000 |
| Node size | ~48 bytes |
| Peak graph memory | ~6 MB |
| Initial loss | ~3.3 (random guessing) |
| Final loss | ~1.95 |
| GPT-4 parameters (estimated) | ~1,800,000,000,000 |
| This model / GPT-4 ratio | 1 : 430,000,000 |
