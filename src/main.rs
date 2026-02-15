// ============================================================================
// microgpt-rs: A complete GPT, from scratch, in one file.
// ============================================================================
//
// This program trains a tiny language model to generate human names.
// It is a Rust port of @karpathy's microgpt.py.
//
// What is a language model?
//   A program that learns patterns in text. You show it thousands of examples
//   (here: human names like "emma", "olivia", "liam") and it learns the
//   statistical patterns — which letters tend to follow which. Then it can
//   generate new text that follows those same patterns, producing new
//   plausible-sounding names it has never seen before.
//
// What is a GPT?
//   GPT stands for "Generative Pre-trained Transformer." It's a specific
//   architecture (design) for a language model, invented by OpenAI in 2018.
//   The key innovation is the "transformer" — a way to let the model look at
//   all previous characters when deciding what comes next, using a mechanism
//   called "attention." ChatGPT, Claude, etc. are all transformers scaled up
//   to billions of parameters. This one has 4,192.
//
// How does training work?
//   1. Show the model a name like "emma"
//   2. At each position, the model predicts what the next character should be
//   3. Measure how wrong the prediction was (the "loss")
//   4. Figure out how to adjust each of the 4,192 parameters to make the
//      prediction slightly less wrong (using calculus — specifically, gradients)
//   5. Nudge all parameters in the right direction
//   6. Repeat 1,000 times with different names
//
// After training, the model has learned things like: names often start with
// consonants, vowels frequently follow consonants, certain letter pairs like
// "th" or "an" are common, and names are typically 3-8 characters long.

use std::collections::{HashMap, HashSet};
use std::fs;

use rand::distr::weighted::WeightedIndex;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

// ============================================================================
// Part 1: The Autograd Engine
// ============================================================================
//
// "Autograd" = automatic gradients. This is the mathematical engine that makes
// training possible.
//
// THE CORE IDEA:
//
// Imagine you have a function: loss = f(w1, w2, w3, ..., w4192)
// where w1..w4192 are the model's parameters (weights). Training means finding
// values of these weights that make the loss as small as possible.
//
// To do this, we need to know: "if I increase w1 by a tiny amount, does the
// loss go up or down, and by how much?" This is the GRADIENT (derivative) of
// the loss with respect to w1. If the gradient is positive, the loss goes up
// when w1 increases, so we should decrease w1 (and vice versa).
//
// Computing these gradients by hand would be impractical — the loss function
// involves hundreds of nested operations. Autograd does it automatically by:
//
//   1. Recording every operation during the forward pass (building a "graph")
//   2. Walking the graph backward, applying the chain rule from calculus
//
// THE CHAIN RULE:
//
// If y = f(g(x)), then dy/dx = dy/dg * dg/dx.
// In plain English: the rate of change through a chain of operations is the
// product of each individual rate of change.
//
// Example: if c = a * b, and loss = c + 5, then:
//   d(loss)/d(a) = d(loss)/d(c) * d(c)/d(a)
//                = 1           * b
//                = b
// So the gradient of the loss w.r.t. `a` is just `b`. If b=3, then increasing
// `a` by 0.001 increases the loss by 0.003.
//
// Autograd records c = a * b and stores "d(c)/d(a) = b" as the local gradient.
// Then backward() chains these local gradients together across the whole graph.
//
// THE ARENA DESIGN:
//
// All nodes (values) live in a flat Vec<Node>. A "Value" is just an integer
// index into this Vec — 4 bytes, trivially copyable. This is much cheaper than
// the alternative (Rc<RefCell<>>, which involves reference counting, heap
// allocation per node, and pointer chasing).
//
// Because we always create children before parents (you must compute a and b
// before computing a*b), the Vec is naturally in topological order. This means
// backward() is just a simple reverse loop — no recursive sorting needed.

/// A single node in the computation graph.
///
/// Every scalar number that flows through the model becomes a Node. When you
/// compute `c = a * b`, a new Node is created with:
///   - data = a.data * b.data (the result)
///   - children = [a, b] (what went into this operation)
///   - local_grads = [b.data, a.data] (derivatives of multiplication)
///   - grad = 0.0 (to be filled in by backward())
struct Node {
    /// The actual numeric value. During the forward pass, this is computed
    /// from the children's data (e.g., for a multiply node: data = left * right).
    /// For parameter nodes, this is the learnable weight that the optimizer adjusts.
    data: f64,

    /// The gradient: d(loss)/d(this_node). This answers the question:
    /// "If I increase this node's value by a tiny epsilon, how much does the
    /// final loss change?" Filled in by backward(). The optimizer uses this
    /// to decide which direction to adjust each parameter.
    grad: f64,

    /// How many inputs this operation had.
    /// 0 = leaf node (parameter or constant — no operation created it)
    /// 1 = unary operation (exp, log, relu, etc. — one input)
    /// 2 = binary operation (add, multiply, etc. — two inputs)
    num_children: u8,

    /// Indices into the Graph's node Vec pointing to this node's inputs.
    /// For a multiply node c = a * b: children = [index_of_a, index_of_b].
    /// For leaf nodes, these are unused.
    children: [u32; 2],

    /// The local derivatives: how much this node's output changes when each
    /// input changes. These come from basic calculus rules:
    ///   - add(a,b):  local_grads = [1.0, 1.0]       (d(a+b)/da = 1)
    ///   - mul(a,b):  local_grads = [b, a]            (d(a*b)/da = b)
    ///   - exp(a):    local_grads = [exp(a)]           (d(e^a)/da = e^a)
    ///   - log(a):    local_grads = [1/a]              (d(ln a)/da = 1/a)
    ///   - relu(a):   local_grads = [1 if a>0, else 0]
    ///   - pow(a, n): local_grads = [n * a^(n-1)]     (power rule)
    local_grads: [f64; 2],
}

/// The computation graph. Holds all nodes in a flat arena (Vec).
///
/// The first `num_params` nodes are the model's learnable parameters — they
/// persist across training steps. Everything after that is the computation
/// graph for the current training step, which gets discarded via reset().
struct Graph {
    nodes: Vec<Node>,
}

/// A handle to a node in the graph. Just a u32 index into the arena.
///
/// This is the "value" that flows through the model. It's Copy (4 bytes),
/// so passing it around is essentially free — no heap allocation, no
/// reference counting, no cloning.
#[derive(Copy, Clone)]
struct Value(u32);

impl Graph {
    fn new() -> Self {
        // Pre-allocate space. A single training step creates ~130,000 nodes
        // (every add, multiply, exp, etc. is recorded). This avoids repeated
        // Vec resizing.
        Graph {
            nodes: Vec::with_capacity(200_000),
        }
    }

    // -- Creating nodes ------------------------------------------------------

    /// Create a leaf node — a standalone value with no operation behind it.
    /// Used for: model parameters, constants (like 0.0 or 1e-5).
    fn val(&mut self, data: f64) -> Value {
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            data,
            grad: 0.0,
            num_children: 0,
            children: [0, 0],
            local_grads: [0.0, 0.0],
        });
        Value(idx)
    }

    // -- Reading and writing node data ---------------------------------------

    /// Get the forward-pass value of a node.
    fn data(&self, v: Value) -> f64 {
        self.nodes[v.0 as usize].data
    }

    /// Get the gradient (d(loss)/d(this)) of a node, computed by backward().
    fn grad(&self, v: Value) -> f64 {
        self.nodes[v.0 as usize].grad
    }

    /// Directly set a node's data value. Used by the optimizer to update
    /// parameter weights after computing gradients.
    fn set_data(&mut self, v: Value, d: f64) {
        self.nodes[v.0 as usize].data = d;
    }

    // -- Recording operations ------------------------------------------------
    //
    // These two functions are the low-level builders. Every arithmetic method
    // below (add, mul, exp, ...) calls one of these to append a new node that
    // records what operation was performed and what its derivative is.

    /// Record a unary operation (one input): result = f(a).
    /// `grad_a` is d(result)/d(a) — the local derivative.
    fn unary(&mut self, a: Value, data: f64, grad_a: f64) -> Value {
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            data,
            grad: 0.0,
            num_children: 1,
            children: [a.0, 0],
            local_grads: [grad_a, 0.0],
        });
        Value(idx)
    }

    /// Record a binary operation (two inputs): result = f(a, b).
    /// `grad_a` is d(result)/d(a), `grad_b` is d(result)/d(b).
    fn binary(&mut self, a: Value, b: Value, data: f64, grad_a: f64, grad_b: f64) -> Value {
        let idx = self.nodes.len() as u32;
        self.nodes.push(Node {
            data,
            grad: 0.0,
            num_children: 2,
            children: [a.0, b.0],
            local_grads: [grad_a, grad_b],
        });
        Value(idx)
    }

    // -- Arithmetic operations -----------------------------------------------
    //
    // Each operation does two things simultaneously:
    //   1. Compute the forward result (the actual math)
    //   2. Store the local derivative (from basic calculus) so backward() can
    //      later apply the chain rule
    //
    // The derivative formulas come from first-semester calculus. You can verify
    // them yourself: e.g., if c = a * b, then nudging `a` by epsilon changes c
    // by b*epsilon, so d(c)/d(a) = b.

    /// Addition: a + b
    /// Derivative: d(a+b)/da = 1, d(a+b)/db = 1
    /// (Adding doesn't amplify or shrink changes — a 1-unit increase in either
    /// input causes a 1-unit increase in the output.)
    fn add(&mut self, a: Value, b: Value) -> Value {
        let d = self.data(a) + self.data(b);
        self.binary(a, b, d, 1.0, 1.0)
    }

    /// Multiplication: a * b
    /// Derivative: d(a*b)/da = b, d(a*b)/db = a
    /// (If a=3, b=2: increasing a by 0.01 increases a*b by 0.01*2 = 0.02.
    /// The derivative w.r.t. a is b, and vice versa.)
    fn mul(&mut self, a: Value, b: Value) -> Value {
        let (ad, bd) = (self.data(a), self.data(b));
        self.binary(a, b, ad * bd, bd, ad)
    }

    /// Subtraction: a - b
    /// Derivative: d(a-b)/da = 1, d(a-b)/db = -1
    fn sub(&mut self, a: Value, b: Value) -> Value {
        let d = self.data(a) - self.data(b);
        self.binary(a, b, d, 1.0, -1.0)
    }

    /// Division: a / b
    /// Derivative: d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
    /// (The quotient rule from calculus.)
    fn div(&mut self, a: Value, b: Value) -> Value {
        let (ad, bd) = (self.data(a), self.data(b));
        self.binary(a, b, ad / bd, 1.0 / bd, -ad / (bd * bd))
    }

    /// Multiply by a plain f64 constant (not tracked in the graph).
    /// Derivative: d(a*s)/da = s
    fn scale(&mut self, a: Value, s: f64) -> Value {
        let d = self.data(a) * s;
        self.unary(a, d, s)
    }

    /// Power: a^exp (exp is a constant, not a Value).
    /// Derivative: d(a^n)/da = n * a^(n-1) (the power rule from calculus).
    fn powf(&mut self, a: Value, exp: f64) -> Value {
        let d = self.data(a);
        self.unary(a, d.powf(exp), exp * d.powf(exp - 1.0))
    }

    /// Natural logarithm: ln(a).
    /// Derivative: d(ln(a))/da = 1/a
    fn log(&mut self, a: Value) -> Value {
        let d = self.data(a);
        self.unary(a, d.ln(), 1.0 / d)
    }

    /// Exponential: e^a (Euler's number raised to the power a).
    /// Derivative: d(e^a)/da = e^a (the exponential function is its own
    /// derivative — one of the most beautiful facts in calculus).
    fn exp(&mut self, a: Value) -> Value {
        let e = self.data(a).exp();
        self.unary(a, e, e)
    }

    /// ReLU (Rectified Linear Unit): max(0, a).
    /// If a > 0, output = a (derivative = 1: changes pass through).
    /// If a <= 0, output = 0 (derivative = 0: changes are blocked).
    /// This simple function is the main "non-linearity" in the network —
    /// without it, stacking linear layers would just be one big linear layer,
    /// and the network couldn't learn anything complex.
    fn relu(&mut self, a: Value) -> Value {
        let d = self.data(a);
        self.unary(a, d.max(0.0), if d > 0.0 { 1.0 } else { 0.0 })
    }

    // -- Higher-level operations ---------------------------------------------

    /// Dot product: sum of element-wise products.
    ///   dot([a1, a2, a3], [b1, b2, b3]) = a1*b1 + a2*b2 + a3*b3
    ///
    /// This is the fundamental operation of linear algebra and neural networks.
    /// It measures how "aligned" two vectors are. Used everywhere in the model:
    /// linear layers, attention scores, etc. Each multiply and add here creates
    /// nodes in the graph, so gradients flow through them during backward().
    fn dot(&mut self, a: &[Value], b: &[Value]) -> Value {
        let mut acc = self.val(0.0);
        for i in 0..a.len() {
            let p = self.mul(a[i], b[i]);
            acc = self.add(acc, p);
        }
        acc
    }

    // -- Graph lifecycle -----------------------------------------------------

    /// Throw away the computation graph from the last training step, but keep
    /// the parameter nodes (the first `keep` nodes). Zero all gradients.
    ///
    /// Why: Each training step builds a graph of ~130K nodes (every single
    /// add, multiply, exp, etc.). After backward() extracts the gradients,
    /// we don't need any of those intermediate nodes anymore. Truncating the
    /// Vec reclaims the memory (but keeps the allocation for reuse).
    ///
    /// The parameter nodes survive because they were created first (indices
    /// 0..keep) and their `.data` values are the learned weights that carry
    /// over between steps. We zero their `.grad` so gradients don't accumulate
    /// across steps.
    fn reset(&mut self, keep: usize) {
        self.nodes.truncate(keep);
        for node in &mut self.nodes {
            node.grad = 0.0;
        }
    }

    /// Backpropagation: compute the gradient of the loss with respect to every
    /// node in the graph.
    ///
    /// This is the heart of training. After the forward pass computes a loss
    /// value, backward() answers: "how should each parameter change to reduce
    /// the loss?" It does this by propagating the chain rule backward through
    /// every operation.
    ///
    /// Algorithm:
    ///   1. Set d(loss)/d(loss) = 1.0 (the loss's gradient w.r.t. itself is 1)
    ///   2. Walk nodes in reverse order (parents before children)
    ///   3. For each node, pass its gradient to its children:
    ///      child.grad += local_derivative * parent.grad
    ///
    /// The "+=" is crucial: a node used multiple times (like a shared parameter)
    /// accumulates gradients from all its uses.
    ///
    /// Why reverse order works: nodes are appended during the forward pass in
    /// order (children before parents), so iterating backward gives us parents
    /// before children — exactly what we need.
    ///
    /// After this call, every parameter node's `.grad` field contains d(loss)/d(param),
    /// telling the optimizer which direction to nudge that parameter.
    fn backward(&mut self, loss: Value) {
        let idx = loss.0 as usize;
        self.nodes[idx].grad = 1.0;
        for i in (0..=idx).rev() {
            let grad = self.nodes[i].grad;
            if grad == 0.0 {
                continue; // optimization: nothing to propagate
            }
            for j in 0..self.nodes[i].num_children as usize {
                let ci = self.nodes[i].children[j] as usize;
                let lg = self.nodes[i].local_grads[j];
                self.nodes[ci].grad += lg * grad; // the chain rule
            }
        }
    }
}

// ============================================================================
// Part 2: Neural Network Building Blocks
// ============================================================================
//
// A neural network is built from simple, composable operations. These
// functions implement the building blocks that the GPT model uses.
// Because they're all built from the Graph operations above, autograd
// can compute gradients through them automatically.

/// Linear layer: multiply a weight matrix by an input vector.
///   result[i] = dot(w[i], x) = sum_j(w[i][j] * x[j])
///
/// This is the core building block of neural networks. Each row of the weight
/// matrix `w` is a "neuron" — it computes a weighted sum of the inputs. The
/// weights are learnable parameters that get adjusted during training.
///
/// Example with a 3x2 weight matrix and 2-element input:
///   w = [[0.1, 0.2],    x = [5.0, 3.0]
///        [0.3, 0.4],
///        [0.5, 0.6]]
///   result = [0.1*5 + 0.2*3,  = [1.1,
///             0.3*5 + 0.4*3,     2.7,
///             0.5*5 + 0.6*3]     4.3]
///
/// The weight matrix transforms a vector of one size into a vector of another
/// size. This lets the network reshape information as it flows through layers.
fn linear(g: &mut Graph, x: &[Value], w: &[Vec<Value>]) -> Vec<Value> {
    let mut result = Vec::with_capacity(w.len());
    for wo in w {
        result.push(g.dot(wo, x));
    }
    result
}

/// Softmax: turns a vector of arbitrary numbers ("logits") into a probability
/// distribution — all values between 0 and 1, summing to 1.
///
///   softmax(x_i) = exp(x_i) / sum(exp(x_j))
///
/// Example:
///   logits = [2.0, 1.0, 0.1]
///   exp(logits) = [7.39, 2.72, 1.11]
///   sum = 11.22
///   softmax = [0.659, 0.242, 0.099]  (sums to 1.0)
///
/// The exponential function makes larger values exponentially more likely —
/// a logit of 2.0 gets ~7x the probability of a logit of 0.1. This is how
/// the model expresses confidence: higher logit = "I think this token is
/// more likely to come next."
///
/// Implementation detail: we subtract the maximum logit before taking exp()
/// to prevent numerical overflow. This doesn't change the result because
/// exp(x - max) / sum(exp(x_j - max)) = exp(x) / sum(exp(x_j))
/// (the max cancels out in the ratio).
fn softmax(g: &mut Graph, logits: &[Value]) -> Vec<Value> {
    let max_val = logits
        .iter()
        .map(|&v| g.data(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let max_v = g.val(max_val);
    let mut exps = Vec::with_capacity(logits.len());
    for &v in logits {
        let diff = g.sub(v, max_v);
        exps.push(g.exp(diff));
    }
    let mut total = g.val(0.0);
    for &e in &exps {
        total = g.add(total, e);
    }
    let mut result = Vec::with_capacity(exps.len());
    for e in exps {
        result.push(g.div(e, total));
    }
    result
}

/// RMS Normalization: rescales a vector so its values have a consistent magnitude.
///
///   rmsnorm(x_i) = x_i / sqrt(mean(x^2) + epsilon)
///
/// Why this is needed: as data flows through many layers of multiply-and-add
/// operations, the numbers can grow very large or shrink very small. This
/// makes training unstable — tiny gradients mean no learning, huge gradients
/// mean chaotic updates. Normalization keeps the numbers in a reasonable range.
///
/// "RMS" = Root Mean Square. We compute the average of the squared values,
/// take the square root, and divide by it. The epsilon (1e-5) prevents
/// division by zero if all values happen to be zero.
///
/// Example:
///   x = [3.0, 4.0]
///   mean(x^2) = (9 + 16) / 2 = 12.5
///   rms = sqrt(12.5) ≈ 3.54
///   rmsnorm(x) ≈ [0.85, 1.13]
fn rmsnorm(g: &mut Graph, x: &[Value]) -> Vec<Value> {
    let n = x.len() as f64;
    let mut ms = g.val(0.0);
    for &xi in x {
        let sq = g.mul(xi, xi);
        ms = g.add(ms, sq);
    }
    ms = g.scale(ms, 1.0 / n);
    let eps = g.val(1e-5);
    let ms_eps = g.add(ms, eps);
    let scale = g.powf(ms_eps, -0.5); // 1 / sqrt(mean_square + eps)
    let mut result = Vec::with_capacity(x.len());
    for &xi in x {
        result.push(g.mul(xi, scale));
    }
    result
}

// ============================================================================
// Part 3: The GPT Model
// ============================================================================
//
// This function IS the model. It takes a single token (character) and its
// position, and outputs a score for every possible next token. Higher score =
// the model thinks that token is more likely to come next.
//
// Architecture overview (for the name "emma"):
//
//   Input: token 'e' at position 1
//     |
//     v
//   [Token Embedding] — look up 'e' in a table to get a 16-number vector
//     +                   that represents the meaning of 'e'
//   [Position Embedding] — look up position 1 in a table to get a 16-number
//     |                     vector that represents "being in position 1"
//     v
//   [RMS Normalization] — rescale to stable magnitude
//     |
//     v
//   [Self-Attention Block] — "look at all previous characters and figure out
//     |                       which ones are relevant for predicting what
//     |                       comes next"
//     |
//     v
//   [MLP Block] — "process the information gathered by attention through a
//     |             small feed-forward neural network"
//     |
//     v
//   [Output Projection] — produce 27 scores (one per character + BOS token)
//     |
//     v
//   logits: [score_a, score_b, ..., score_z, score_BOS]
//
// The logits are then turned into probabilities by softmax (outside this fn).

fn gpt(
    g: &mut Graph,
    token_id: usize,      // which token (0-26) we're processing
    pos_id: usize,        // which position in the sequence (0-15)
    keys: &mut Vec<Vec<Vec<Value>>>,   // KV cache: stored keys from previous tokens
    values: &mut Vec<Vec<Vec<Value>>>, // KV cache: stored values from previous tokens
    state_dict: &HashMap<String, Vec<Vec<Value>>>, // all the model's weight matrices
    n_layer: usize,       // how many transformer layers (1 in this model)
    n_head: usize,        // how many attention heads per layer (4)
    head_dim: usize,      // dimension per head (4, so 4 heads * 4 = 16 total)
) -> Vec<Value> {
    let n_embd = n_head * head_dim; // total embedding dimension (16)

    // STEP 1: Embedding lookup
    //
    // The model doesn't understand characters directly — it works with vectors
    // of numbers. An "embedding" is a learned lookup table that converts a
    // discrete token (like 'e' = token 4) into a continuous vector of 16 numbers.
    //
    // Think of it as: each character gets a position in 16-dimensional space.
    // During training, the model moves similar characters closer together and
    // dissimilar ones farther apart in this space.
    //
    // We add the token embedding and position embedding together so the model
    // knows both WHAT the token is and WHERE it is in the sequence.
    let tok_emb = &state_dict["wte"][token_id]; // "word token embedding"
    let pos_emb = &state_dict["wpe"][pos_id];   // "word position embedding"
    let mut x = Vec::with_capacity(n_embd);
    for i in 0..n_embd {
        x.push(g.add(tok_emb[i], pos_emb[i]));
    }
    x = rmsnorm(g, &x);

    for li in 0..n_layer {
        // ==============================================================
        // SELF-ATTENTION BLOCK
        // ==============================================================
        //
        // This is the key innovation of transformers. Self-attention lets each
        // token "look at" all previous tokens and decide which ones are relevant.
        //
        // Analogy: imagine you're trying to predict the next letter in "emm_".
        // You need to remember that you've seen 'e' at the start (names starting
        // with 'em' often continue with 'ma' or 'mi'), and that there have been
        // two 'm's in a row (so another 'm' would be unusual). Self-attention
        // is the mechanism that lets the model access this context.
        //
        // How it works:
        //   1. The current token creates a "query" vector: "what am I looking for?"
        //   2. Every past token has a "key" vector: "what do I contain?"
        //   3. We compute dot(query, key) for each past token — a high dot product
        //      means "this past token is relevant to the current prediction"
        //   4. Softmax turns these scores into weights (probabilities) that sum to 1
        //   5. Each past token also has a "value" vector: "here's my information"
        //   6. The output is a weighted sum of value vectors — tokens with higher
        //      attention weights contribute more information
        //
        // MULTIPLE HEADS: We split the 16-dim space into 4 heads of 4 dims each.
        // Each head can attend to different things — maybe one head looks at
        // vowel patterns, another at consonant clusters, etc. Their outputs are
        // concatenated back together.

        let x_residual = x.clone(); // save for the residual connection later
        x = rmsnorm(g, &x);

        // Project the input into query, key, and value vectors using learned
        // weight matrices. These projections are what the model actually learns —
        // they determine what each token "asks for" (Q), "advertises" (K), and
        // "provides" (V).
        let q = linear(g, &x, &state_dict[&format!("layer{li}.attn_wq")]);
        let k = linear(g, &x, &state_dict[&format!("layer{li}.attn_wk")]);
        let v = linear(g, &x, &state_dict[&format!("layer{li}.attn_wv")]);

        // Store this token's key and value in the cache. Future tokens will
        // attend to these. This is why it's called a "KV cache" — we cache the
        // keys and values so we don't have to recompute them for past tokens.
        keys[li].push(k);
        values[li].push(v);

        // Scale factor: dividing by sqrt(head_dim) prevents dot products from
        // getting too large, which would make softmax saturate (produce nearly
        // one-hot outputs) and kill gradients.
        let scale = (head_dim as f64).sqrt();
        let mut x_attn = Vec::with_capacity(n_embd);

        for h in 0..n_head {
            let hs = h * head_dim; // where this head's slice starts
            let q_h = &q[hs..hs + head_dim]; // this head's query (4 values)
            let num_tokens = keys[li].len(); // how many tokens we can attend to

            // Compute attention scores: dot(query, key) / sqrt(head_dim)
            // for each previous token (including the current one).
            let mut attn_logits = Vec::with_capacity(num_tokens);
            for t in 0..num_tokens {
                let k_h = &keys[li][t][hs..hs + head_dim]; // past token's key
                let d = g.dot(q_h, k_h);
                attn_logits.push(g.scale(d, 1.0 / scale));
            }

            // Turn raw scores into a probability distribution.
            // e.g., [3.2, 1.1, 0.5] -> [0.78, 0.14, 0.08]
            // The token with the highest score gets the most attention.
            let attn_weights = softmax(g, &attn_logits);

            // Weighted sum of value vectors. If token 0 has weight 0.78,
            // its value vector contributes 78% of the output.
            for j in 0..head_dim {
                let mut acc = g.val(0.0);
                for t in 0..num_tokens {
                    let v_tj = values[li][t][hs + j];
                    let weighted = g.mul(attn_weights[t], v_tj);
                    acc = g.add(acc, weighted);
                }
                x_attn.push(acc);
            }
        }

        // Project the concatenated head outputs back to embedding dimension.
        // This lets the heads' information mix together.
        x = linear(g, &x_attn, &state_dict[&format!("layer{li}.attn_wo")]);

        // RESIDUAL CONNECTION: add the original input back to the output.
        // This is crucial for training deep networks. It creates a "shortcut"
        // for gradients to flow backward without passing through every operation.
        // Intuitively: the layer only needs to learn what to ADD to the input,
        // not the entire transformation from scratch.
        for i in 0..n_embd {
            x[i] = g.add(x[i], x_residual[i]);
        }

        // ==============================================================
        // FEED-FORWARD (MLP) BLOCK
        // ==============================================================
        //
        // A two-layer neural network applied to each position independently.
        // Attention gathers information from across the sequence; the MLP
        // then processes that information.
        //
        // It expands from 16 dims to 64 dims (giving the model more room to
        // compute), applies ReLU (so it can learn non-linear patterns), then
        // contracts back to 16 dims.
        //
        // Without the non-linearity (ReLU), this would just be one big linear
        // transformation, which can only learn linear patterns. ReLU lets it
        // learn things like "if this feature is present AND that one isn't..."
        let x_residual = x.clone();
        x = rmsnorm(g, &x);
        x = linear(g, &x, &state_dict[&format!("layer{li}.mlp_fc1")]); // 16 -> 64
        for v in &mut x {
            *v = g.relu(*v);
        }
        x = linear(g, &x, &state_dict[&format!("layer{li}.mlp_fc2")]); // 64 -> 16

        // Another residual connection
        for i in 0..n_embd {
            x[i] = g.add(x[i], x_residual[i]);
        }
    }

    // STEP FINAL: Project from the 16-dim hidden space to 27-dim vocabulary space.
    // Each of the 27 outputs is a score (logit) for one token. The highest score
    // is the model's best guess for what comes next.
    linear(g, &x, &state_dict["lm_head"])
}

// ============================================================================
// Part 4: Parameter Initialization
// ============================================================================

/// Create a matrix of random initial parameter values.
///
/// Why random? If all weights started at the same value (e.g., 0), every neuron
/// would compute the same thing, get the same gradient, and update the same way.
/// They'd all stay identical forever — the network would never learn anything
/// useful. Random initialization "breaks symmetry" so each neuron can
/// specialize.
///
/// Why small (std=0.08)? Large initial weights cause large outputs, which
/// saturate softmax and create vanishing gradients. Small weights keep
/// everything in a well-behaved range at the start.
fn make_matrix(
    g: &mut Graph,
    nout: usize,
    nin: usize,
    rng: &mut rand::rngs::StdRng,
) -> Result<Vec<Vec<Value>>, Box<dyn std::error::Error>> {
    let normal = Normal::new(0.0, 0.08)?;
    let mut rows = Vec::with_capacity(nout);
    for _ in 0..nout {
        let mut row = Vec::with_capacity(nin);
        for _ in 0..nin {
            row.push(g.val(normal.sample(rng)));
        }
        rows.push(row);
    }
    Ok(rows)
}

// ============================================================================
// Part 5: Main — Data Loading, Training, and Inference
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Fixed random seed for reproducibility — same seed = same results every time.
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    // ========================================================================
    // DATA LOADING
    // ========================================================================
    // Download a dataset of ~32,000 human names (one per line):
    //   emma, olivia, ava, sophia, isabella, ...
    // This is what the model will learn from.
    if !std::path::Path::new("input.txt").exists() {
        let names_url =
            "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt";
        let body = ureq::get(names_url).call()?.body_mut().read_to_string()?;
        fs::write("input.txt", &body)?;
    }
    let text = fs::read_to_string("input.txt")?;
    let mut docs: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    docs.shuffle(&mut rng); // random order so the model doesn't learn ordering artifacts
    println!("num docs: {}", docs.len());

    // ========================================================================
    // TOKENIZER
    // ========================================================================
    // The model works with numbers, not characters. The tokenizer maps each
    // unique character to an integer:
    //   'a' -> 0, 'b' -> 1, ..., 'z' -> 25
    //
    // We also need a special BOS (Beginning/End Of Sequence) token (= 26) to
    // mark where names start and stop. Without it, the model wouldn't know when
    // a name is complete.
    //
    // So the vocabulary is: {a=0, b=1, ..., z=25, BOS=26} = 27 tokens total.
    let mut uchars: Vec<char> = docs
        .iter()
        .flat_map(|d| d.chars())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    uchars.sort();
    let bos = uchars.len();
    let vocab_size = uchars.len() + 1;
    println!("vocab size: {vocab_size}");

    // ========================================================================
    // MODEL CONFIGURATION
    // ========================================================================
    let n_embd: usize = 16;     // embedding dimension: each token becomes a vector of 16 numbers
    let n_head: usize = 4;      // number of attention heads (each looks at different patterns)
    let n_layer: usize = 1;     // number of transformer layers (how "deep" the model is)
    let block_size: usize = 16; // maximum sequence length (longest name we can process)
    let head_dim = n_embd / n_head; // each head works with 4 dimensions

    // ========================================================================
    // PARAMETER INITIALIZATION
    // ========================================================================
    // Create all the model's learnable parameters (weights) as leaf nodes in
    // the computation graph. There are 4,192 parameters total.
    //
    // "state_dict" is a dictionary mapping names to weight matrices:
    //   "wte"              -> 27 x 16 token embedding matrix (432 params)
    //   "wpe"              -> 16 x 16 position embedding matrix (256 params)
    //   "lm_head"          -> 27 x 16 output projection matrix (432 params)
    //   "layer0.attn_wq"   -> 16 x 16 query projection (256 params)
    //   "layer0.attn_wk"   -> 16 x 16 key projection (256 params)
    //   "layer0.attn_wv"   -> 16 x 16 value projection (256 params)
    //   "layer0.attn_wo"   -> 16 x 16 output projection (256 params)
    //   "layer0.mlp_fc1"   -> 64 x 16 MLP expand (1024 params)
    //   "layer0.mlp_fc2"   -> 16 x 64 MLP contract (1024 params)
    //                                         Total: 4,192 params
    //
    // For comparison, GPT-4 has roughly 1,800,000,000,000 (1.8 trillion) parameters.
    // This model is about 430 million times smaller.
    let mut g = Graph::new();

    let mut state_dict: HashMap<String, Vec<Vec<Value>>> = HashMap::new();
    state_dict.insert("wte".into(), make_matrix(&mut g, vocab_size, n_embd, &mut rng)?);
    state_dict.insert("wpe".into(), make_matrix(&mut g, block_size, n_embd, &mut rng)?);
    state_dict.insert("lm_head".into(), make_matrix(&mut g, vocab_size, n_embd, &mut rng)?);
    for i in 0..n_layer {
        state_dict.insert(format!("layer{i}.attn_wq"), make_matrix(&mut g, n_embd, n_embd, &mut rng)?);
        state_dict.insert(format!("layer{i}.attn_wk"), make_matrix(&mut g, n_embd, n_embd, &mut rng)?);
        state_dict.insert(format!("layer{i}.attn_wv"), make_matrix(&mut g, n_embd, n_embd, &mut rng)?);
        state_dict.insert(format!("layer{i}.attn_wo"), make_matrix(&mut g, n_embd, n_embd, &mut rng)?);
        state_dict.insert(format!("layer{i}.mlp_fc1"), make_matrix(&mut g, 4 * n_embd, n_embd, &mut rng)?);
        state_dict.insert(format!("layer{i}.mlp_fc2"), make_matrix(&mut g, n_embd, 4 * n_embd, &mut rng)?);
    }

    // Create a flat list of all parameters for the optimizer to iterate over.
    // These are just indices (Value = u32) pointing to the same nodes in the graph.
    let params: Vec<Value> = state_dict
        .values()
        .flat_map(|mat| mat.iter().flat_map(|row| row.iter().copied()))
        .collect();
    let num_params = g.nodes.len();
    println!("num params: {}", params.len());

    // ========================================================================
    // OPTIMIZER SETUP (Adam)
    // ========================================================================
    //
    // The optimizer's job: given the gradient for each parameter (computed by
    // backward()), update the parameter to make the loss smaller.
    //
    // The simplest approach (gradient descent) would be:
    //   param -= learning_rate * gradient
    //
    // Adam is smarter. It keeps two running averages for each parameter:
    //
    //   m (momentum): smoothed gradient direction. Instead of reacting to each
    //     step's gradient in isolation, it remembers the recent trend. This
    //     prevents the optimizer from zig-zagging when gradients oscillate.
    //
    //   v (velocity/variance): smoothed gradient MAGNITUDE. Parameters that
    //     consistently have large gradients get smaller update steps, and
    //     parameters with small gradients get larger steps. This is "adaptive
    //     learning rates" — each parameter effectively has its own step size.
    //
    // Learning rate decay: we start at lr=0.01 and linearly decrease to 0
    // over 1000 steps. Large steps at the start explore quickly; small steps
    // at the end fine-tune carefully.
    let learning_rate: f64 = 0.01;
    let beta1: f64 = 0.85;  // momentum decay rate (0.85 = remember 85% of previous momentum)
    let beta2: f64 = 0.99;  // magnitude decay rate (0.99 = very long memory)
    let eps_adam: f64 = 1e-8; // prevents division by zero
    let mut m_buf = vec![0.0_f64; params.len()];
    let mut v_buf = vec![0.0_f64; params.len()];

    // ========================================================================
    // TRAINING LOOP
    // ========================================================================
    //
    // For 1000 steps, we:
    //   1. Pick a name from the dataset
    //   2. Feed it to the model one character at a time (FORWARD PASS)
    //   3. Measure how wrong the predictions were (LOSS)
    //   4. Compute gradients via backprop (BACKWARD PASS)
    //   5. Update all parameters using Adam (OPTIMIZER STEP)
    //
    // Over time, the loss decreases from ~3.3 (random guessing) to ~2.0
    // (the model has learned real patterns in names).
    let num_steps: usize = 1000;
    for step in 0..num_steps {
        // Discard the computation graph from the previous step. Parameter
        // values are kept; only intermediate computation nodes are removed.
        g.reset(num_params);

        // --- TOKENIZATION ---
        // Convert the name to a sequence of token IDs, bookended by BOS:
        //   "emma" -> [26, 4, 12, 12, 0, 26]
        //              BOS  e   m   m  a  BOS
        let doc = docs[step % docs.len()];
        let mut tokens: Vec<usize> = Vec::with_capacity(doc.len() + 2);
        tokens.push(bos);
        for ch in doc.chars() {
            let id = uchars.iter().position(|&c| c == ch)
                .ok_or_else(|| format!("character '{ch}' not in vocabulary"))?;
            tokens.push(id);
        }
        tokens.push(bos);
        let n = block_size.min(tokens.len() - 1);

        // --- FORWARD PASS ---
        // Feed tokens one at a time. At each position, the model predicts what
        // comes next. We compare the prediction to the actual next token.
        //
        // For "emma" (tokens [BOS, e, m, m, a, BOS]):
        //   Position 0: input=BOS, model predicts -> target is 'e'
        //   Position 1: input='e', model predicts -> target is 'm'
        //   Position 2: input='m', model predicts -> target is 'm'
        //   Position 3: input='m', model predicts -> target is 'a'
        //   Position 4: input='a', model predicts -> target is BOS (end)
        //
        // At each position, the model outputs 27 probabilities (one per token).
        // The loss at that position is -log(probability assigned to the correct
        // next token). If the model is confident and right (p ≈ 1), loss ≈ 0.
        // If it's wrong (p ≈ 0), loss is very large.
        let mut keys: Vec<Vec<Vec<Value>>> = (0..n_layer).map(|_| Vec::new()).collect();
        let mut vals: Vec<Vec<Vec<Value>>> = (0..n_layer).map(|_| Vec::new()).collect();
        let mut losses = Vec::with_capacity(n);
        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];
            let logits = gpt(
                &mut g, token_id, pos_id, &mut keys, &mut vals, &state_dict, n_layer, n_head,
                head_dim,
            );
            let probs = softmax(&mut g, &logits);
            // Cross-entropy loss: -log(probability of correct answer)
            // This is the standard loss function for classification tasks.
            // -log(1.0) = 0 (perfect), -log(0.5) = 0.69, -log(0.01) = 4.6
            let log_p = g.log(probs[target_id]);
            losses.push(g.scale(log_p, -1.0));
        }
        // Average the per-position losses into a single scalar loss value.
        let mut sum_loss = g.val(0.0);
        for &l in &losses {
            sum_loss = g.add(sum_loss, l);
        }
        let loss = g.scale(sum_loss, 1.0 / n as f64);

        // --- BACKWARD PASS ---
        // Starting from the loss, walk the computation graph backward and
        // compute d(loss)/d(param) for every parameter. After this call,
        // every parameter node's .grad field tells us which direction to
        // nudge that parameter to reduce the loss.
        g.backward(loss);

        // --- OPTIMIZER STEP (Adam) ---
        // Use the gradients to update every parameter. The learning rate
        // decreases linearly from 0.01 to 0 over 1000 steps.
        let lr_t = learning_rate * (1.0 - step as f64 / num_steps as f64);
        for (i, &p) in params.iter().enumerate() {
            let grad = g.grad(p);
            // Update momentum (exponential moving average of gradient)
            m_buf[i] = beta1 * m_buf[i] + (1.0 - beta1) * grad;
            // Update magnitude (exponential moving average of gradient squared)
            v_buf[i] = beta2 * v_buf[i] + (1.0 - beta2) * grad * grad;
            // Bias correction: early steps have biased estimates because m and v
            // started at 0. Dividing by (1 - beta^step) corrects for this.
            let m_hat = m_buf[i] / (1.0 - beta1.powi((step + 1) as i32));
            let v_hat = v_buf[i] / (1.0 - beta2.powi((step + 1) as i32));
            // The actual update: move in the direction of momentum, scaled
            // inversely by the magnitude (sqrt(v_hat)). Large historical
            // gradients → smaller step. Small historical gradients → larger step.
            g.set_data(p, g.data(p) - lr_t * m_hat / (v_hat.sqrt() + eps_adam));
        }

        println!(
            "step {:4} / {:4} | loss {:.4}",
            step + 1,
            num_steps,
            g.data(loss)
        );
    }

    // ========================================================================
    // INFERENCE (Generating New Names)
    // ========================================================================
    //
    // Now the model has been trained — its 4,192 parameters have been adjusted
    // to encode patterns found in 32,000 names. We can generate NEW names by
    // sampling from the model's predictions one character at a time:
    //
    //   1. Start with the BOS token ("beginning of name")
    //   2. Run the model to get probabilities for the next character
    //   3. Randomly sample a character (weighted by the probabilities)
    //   4. Feed that character back in, get probabilities for the NEXT one
    //   5. Repeat until the model produces BOS again ("end of name")
    //
    // TEMPERATURE controls the randomness of sampling:
    //   - Low temperature (e.g., 0.1): the model is very "confident" — it
    //     almost always picks the highest-probability character. Outputs are
    //     more predictable and "safe" but less diverse.
    //   - High temperature (e.g., 2.0): probabilities are flattened out, so
    //     even unlikely characters have a chance. Outputs are more creative
    //     but potentially more nonsensical.
    //   - Temperature = 1.0: use the model's raw probabilities unchanged.
    //
    // Mathematically, we divide the logits by the temperature before softmax.
    // This sharpens (temp < 1) or flattens (temp > 1) the distribution.
    let temperature: f64 = 0.5;
    println!("\n--- inference (new, hallucinated names) ---");
    for sample_idx in 0..20 {
        g.reset(num_params);
        let mut keys: Vec<Vec<Vec<Value>>> = (0..n_layer).map(|_| Vec::new()).collect();
        let mut vals: Vec<Vec<Vec<Value>>> = (0..n_layer).map(|_| Vec::new()).collect();
        let mut token_id = bos;
        let mut sample = String::new();
        for pos_id in 0..block_size {
            let logits = gpt(
                &mut g, token_id, pos_id, &mut keys, &mut vals, &state_dict, n_layer, n_head,
                head_dim,
            );
            let scaled: Vec<Value> = logits.iter().map(|&l| g.scale(l, 1.0 / temperature)).collect();
            let probs = softmax(&mut g, &scaled);
            // Sample randomly from the probability distribution, weighted by
            // the model's confidence. Higher probability tokens are more likely
            // to be chosen, but any token has a chance.
            let weights: Vec<f64> = probs.iter().map(|&p| g.data(p)).collect();
            let dist = WeightedIndex::new(&weights)?;
            token_id = dist.sample(&mut rng);
            if token_id == bos {
                break; // BOS = end of name
            }
            sample.push(uchars[token_id]);
        }
        println!("sample {:2}: {sample}", sample_idx + 1);
    }

    Ok(())
}
