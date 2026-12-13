#include "ben_common.hpp"

int64_t rng_next(Rng& r) {
  BEN_TRACE_FN("rng_next", "src/main.ben", 13);
  BEN_TRACE_LINE(14);
  auto next = ((r.state * static_cast<int64_t>(48271LL)) % static_cast<int64_t>(2147483647LL));
  BEN_TRACE_LINE(15);
  if ((next <= static_cast<int64_t>(0LL))) {
    r.state = (next + static_cast<int64_t>(2147483647LL));
  } else {
    r.state = ben::move(next);
  }
  BEN_TRACE_LINE(19);
  return r.state;
}

double rng_f64(Rng& r) {
  BEN_TRACE_FN("rng_f64", "src/main.ben", 21);
  BEN_TRACE_LINE(22);
  auto v = rng_next(r);
  BEN_TRACE_LINE(23);
  return (static_cast<double>(v) / 2147483647.0);
}

double rng_normal(Rng& r, double mean, double std_dev) {
  BEN_TRACE_FN("rng_normal", "src/main.ben", 25);
  BEN_TRACE_LINE(26);
  auto u1 = rng_f64(r);
  BEN_TRACE_LINE(27);
  auto u2 = rng_f64(r);
  BEN_TRACE_LINE(28);
  auto mag = ben::math_sqrt(((-2.0) * ben::math_log(u1)));
  BEN_TRACE_LINE(29);
  auto z0 = (mag * ben::math_cos((6.283185307179586 * u2)));
  BEN_TRACE_LINE(30);
  return (mean + (std_dev * z0));
}

Graph graph_new() {
  BEN_TRACE_FN("graph_new", "src/main.ben", 43);
  BEN_TRACE_LINE(44);
  ben::Array<double> d;
  BEN_TRACE_LINE(45);
  ben::Array<double> gr;
  BEN_TRACE_LINE(46);
  ben::Array<int64_t> nc;
  BEN_TRACE_LINE(47);
  ben::Array<int64_t> c0;
  BEN_TRACE_LINE(48);
  ben::Array<int64_t> c1;
  BEN_TRACE_LINE(49);
  ben::Array<double> lg0;
  BEN_TRACE_LINE(50);
  ben::Array<double> lg1;
  BEN_TRACE_LINE(51);
  d.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(52);
  gr.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(53);
  nc.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(54);
  c0.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(55);
  c1.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(56);
  lg0.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(57);
  lg1.reserve(static_cast<int64_t>(200000LL));
  BEN_TRACE_LINE(58);
  return Graph{ben::move(d), ben::move(gr), ben::move(nc), ben::move(c0), ben::move(c1), ben::move(lg0), ben::move(lg1)};
}

int64_t g_val(Graph& g, double v) {
  BEN_TRACE_FN("g_val", "src/main.ben", 60);
  BEN_TRACE_LINE(61);
  auto idx = __ben_field_or_len(g.data);
  BEN_TRACE_LINE(62);
  g.data.push_back(v);
  BEN_TRACE_LINE(63);
  g.grad.push_back(0.0);
  BEN_TRACE_LINE(64);
  g.num_children.push_back(static_cast<int64_t>(0LL));
  BEN_TRACE_LINE(65);
  g.c0.push_back(static_cast<int64_t>(0LL));
  BEN_TRACE_LINE(66);
  g.c1.push_back(static_cast<int64_t>(0LL));
  BEN_TRACE_LINE(67);
  g.lg0.push_back(0.0);
  BEN_TRACE_LINE(68);
  g.lg1.push_back(0.0);
  BEN_TRACE_LINE(69);
  return idx;
}

int64_t g_unary(Graph& g, int64_t a, double v, double ga) {
  BEN_TRACE_FN("g_unary", "src/main.ben", 71);
  BEN_TRACE_LINE(72);
  auto idx = __ben_field_or_len(g.data);
  BEN_TRACE_LINE(73);
  g.data.push_back(v);
  BEN_TRACE_LINE(74);
  g.grad.push_back(0.0);
  BEN_TRACE_LINE(75);
  g.num_children.push_back(static_cast<int64_t>(1LL));
  BEN_TRACE_LINE(76);
  g.c0.push_back(a);
  BEN_TRACE_LINE(77);
  g.c1.push_back(static_cast<int64_t>(0LL));
  BEN_TRACE_LINE(78);
  g.lg0.push_back(ga);
  BEN_TRACE_LINE(79);
  g.lg1.push_back(0.0);
  BEN_TRACE_LINE(80);
  return idx;
}

int64_t g_binary(Graph& g, int64_t a, int64_t b, double v, double ga, double gb) {
  BEN_TRACE_FN("g_binary", "src/main.ben", 82);
  BEN_TRACE_LINE(83);
  auto idx = __ben_field_or_len(g.data);
  BEN_TRACE_LINE(84);
  g.data.push_back(v);
  BEN_TRACE_LINE(85);
  g.grad.push_back(0.0);
  BEN_TRACE_LINE(86);
  g.num_children.push_back(static_cast<int64_t>(2LL));
  BEN_TRACE_LINE(87);
  g.c0.push_back(a);
  BEN_TRACE_LINE(88);
  g.c1.push_back(b);
  BEN_TRACE_LINE(89);
  g.lg0.push_back(ga);
  BEN_TRACE_LINE(90);
  g.lg1.push_back(gb);
  BEN_TRACE_LINE(91);
  return idx;
}

int64_t g_add(Graph& g, int64_t a, int64_t b) {
  BEN_TRACE_FN("g_add", "src/main.ben", 93);
  BEN_TRACE_LINE(94);
  auto d = (g.data[a] + g.data[b]);
  BEN_TRACE_LINE(95);
  return g_binary(g, a, b, d, 1.0, 1.0);
}

int64_t g_sub(Graph& g, int64_t a, int64_t b) {
  BEN_TRACE_FN("g_sub", "src/main.ben", 97);
  BEN_TRACE_LINE(98);
  auto d = (g.data[a] - g.data[b]);
  BEN_TRACE_LINE(99);
  return g_binary(g, a, b, d, 1.0, (-1.0));
}

int64_t g_mul(Graph& g, int64_t a, int64_t b) {
  BEN_TRACE_FN("g_mul", "src/main.ben", 101);
  BEN_TRACE_LINE(102);
  auto ad = g.data[a];
  BEN_TRACE_LINE(103);
  auto bd = g.data[b];
  BEN_TRACE_LINE(104);
  return g_binary(g, a, b, (ad * bd), bd, ad);
}

int64_t g_div(Graph& g, int64_t a, int64_t b) {
  BEN_TRACE_FN("g_div", "src/main.ben", 106);
  BEN_TRACE_LINE(107);
  auto ad = g.data[a];
  BEN_TRACE_LINE(108);
  auto bd = g.data[b];
  BEN_TRACE_LINE(109);
  return g_binary(g, a, b, (ad / bd), (1.0 / bd), ((-ad) / (bd * bd)));
}

int64_t g_scale(Graph& g, int64_t a, double s) {
  BEN_TRACE_FN("g_scale", "src/main.ben", 111);
  BEN_TRACE_LINE(112);
  auto d = (g.data[a] * s);
  BEN_TRACE_LINE(113);
  return g_unary(g, a, d, s);
}

int64_t g_powf(Graph& g, int64_t a, double e) {
  BEN_TRACE_FN("g_powf", "src/main.ben", 115);
  BEN_TRACE_LINE(116);
  auto d = g.data[a];
  BEN_TRACE_LINE(117);
  return g_unary(g, a, ben::math_pow(d, e), (e * ben::math_pow(d, (e - 1.0))));
}

int64_t g_log(Graph& g, int64_t a) {
  BEN_TRACE_FN("g_log", "src/main.ben", 119);
  BEN_TRACE_LINE(120);
  auto d = g.data[a];
  BEN_TRACE_LINE(121);
  return g_unary(g, a, ben::math_log(d), (1.0 / d));
}

int64_t g_exp(Graph& g, int64_t a) {
  BEN_TRACE_FN("g_exp", "src/main.ben", 123);
  BEN_TRACE_LINE(124);
  auto e = ben::math_exp(g.data[a]);
  BEN_TRACE_LINE(125);
  return g_unary(g, a, e, e);
}

int64_t g_relu(Graph& g, int64_t a) {
  BEN_TRACE_FN("g_relu", "src/main.ben", 127);
  BEN_TRACE_LINE(128);
  auto d = g.data[a];
  BEN_TRACE_LINE(129);
  return [&]() -> int64_t { if ((d > 0.0)) { return g_unary(g, a, d, 1.0);
} else { return g_unary(g, a, 0.0, 0.0);
} }();
}

int64_t g_dot(Graph& g, const ben::Array<int64_t>& a, const ben::Array<int64_t>& b) {
  BEN_TRACE_FN("g_dot", "src/main.ben", 134);
  BEN_TRACE_LINE(135);
  auto acc = g_val(g, 0.0);
  BEN_TRACE_LINE(136);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(137);
  auto n = __ben_field_or_len(a);
  BEN_TRACE_LINE(138);
  while ((i < n)) {
    auto p = g_mul(g, a[i], b[i]);
    acc = g_add(g, acc, p);
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(142);
  return acc;
}

void g_reset(Graph& g, int64_t keep) {
  BEN_TRACE_FN("g_reset", "src/main.ben", 144);
  BEN_TRACE_LINE(145);
  g.data.truncate(keep);
  BEN_TRACE_LINE(146);
  g.grad.truncate(keep);
  BEN_TRACE_LINE(147);
  g.num_children.truncate(keep);
  BEN_TRACE_LINE(148);
  g.c0.truncate(keep);
  BEN_TRACE_LINE(149);
  g.c1.truncate(keep);
  BEN_TRACE_LINE(150);
  g.lg0.truncate(keep);
  BEN_TRACE_LINE(151);
  g.lg1.truncate(keep);
  BEN_TRACE_LINE(152);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(153);
  while ((i < keep)) {
    g.grad.set(i, 0.0);
    i = (i + static_cast<int64_t>(1LL));
  }
}

void g_backward(Graph& g, int64_t loss) {
  BEN_TRACE_FN("g_backward", "src/main.ben", 157);
  BEN_TRACE_LINE(158);
  g.grad.set(loss, 1.0);
  BEN_TRACE_LINE(159);
  auto i = loss;
  BEN_TRACE_LINE(160);
  while ((i >= static_cast<int64_t>(0LL))) {
    auto gr = g.grad[i];
    if ((gr != 0.0)) {
      auto nc = g.num_children[i];
      if ((nc >= static_cast<int64_t>(1LL))) {
        auto ci0 = g.c0[i];
        g.grad.set(ci0, (g.grad[ci0] + (g.lg0[i] * gr)));
      }
      if ((nc >= static_cast<int64_t>(2LL))) {
        auto ci1 = g.c1[i];
        g.grad.set(ci1, (g.grad[ci1] + (g.lg1[i] * gr)));
      }
    }
    i = (i - static_cast<int64_t>(1LL));
  }
}

ben::Array<int64_t> linear(Graph& g, const ben::Array<int64_t>& x, const ben::Array<ben::Array<int64_t>>& w) {
  BEN_TRACE_FN("linear", "src/main.ben", 174);
  BEN_TRACE_LINE(175);
  ben::Array<int64_t> out;
  BEN_TRACE_LINE(176);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(177);
  auto n = __ben_field_or_len(w);
  BEN_TRACE_LINE(178);
  while ((i < n)) {
    out.push_back(g_dot(g, w[i], x));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(181);
  return out;
}

ben::Array<int64_t> softmax(Graph& g, const ben::Array<int64_t>& logits) {
  BEN_TRACE_FN("softmax", "src/main.ben", 183);
  BEN_TRACE_LINE(184);
  auto max_v = g.data[ben::get_idx<0>(logits)];
  BEN_TRACE_LINE(185);
  int64_t i = static_cast<int64_t>(1LL);
  BEN_TRACE_LINE(186);
  auto n = __ben_field_or_len(logits);
  BEN_TRACE_LINE(187);
  while ((i < n)) {
    auto v = g.data[logits[i]];
    if ((v > max_v)) {
      max_v = v;
    }
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(192);
  auto max_node = g_val(g, max_v);
  BEN_TRACE_LINE(193);
  ben::Array<int64_t> exps;
  BEN_TRACE_LINE(194);
  auto total = g_val(g, 0.0);
  BEN_TRACE_LINE(195);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(196);
  while ((i < n)) {
    auto diff = g_sub(g, logits[i], max_node);
    auto e = g_exp(g, diff);
    exps.push_back(e);
    total = g_add(g, total, e);
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(202);
  ben::Array<int64_t> probs;
  BEN_TRACE_LINE(203);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(204);
  while ((i < n)) {
    probs.push_back(g_div(g, exps[i], total));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(207);
  return probs;
}

ben::Array<int64_t> rmsnorm(Graph& g, const ben::Array<int64_t>& x) {
  BEN_TRACE_FN("rmsnorm", "src/main.ben", 209);
  BEN_TRACE_LINE(210);
  auto n = __ben_field_or_len(x);
  BEN_TRACE_LINE(211);
  auto ms = g_val(g, 0.0);
  BEN_TRACE_LINE(212);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(213);
  while ((i < n)) {
    auto sq = g_mul(g, x[i], x[i]);
    ms = g_add(g, ms, sq);
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(217);
  ms = g_scale(g, ms, (1.0 / static_cast<double>(n)));
  BEN_TRACE_LINE(218);
  auto eps = g_val(g, 0.00001);
  BEN_TRACE_LINE(219);
  auto ms_eps = g_add(g, ms, eps);
  BEN_TRACE_LINE(220);
  auto scale = g_powf(g, ms_eps, (-0.5));
  BEN_TRACE_LINE(221);
  ben::Array<int64_t> out;
  BEN_TRACE_LINE(222);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(223);
  while ((i < n)) {
    out.push_back(g_mul(g, x[i], scale));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(226);
  return out;
}

ben::Array<ben::Array<int64_t>> make_matrix(Graph& g, Rng& r, int64_t nout, int64_t nin) {
  BEN_TRACE_FN("make_matrix", "src/main.ben", 241);
  BEN_TRACE_LINE(242);
  ben::Array<ben::Array<int64_t>> rows;
  BEN_TRACE_LINE(243);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(244);
  while ((i < nout)) {
    ben::Array<int64_t> row;
    int64_t j = static_cast<int64_t>(0LL);
    while ((j < nin)) {
      row.push_back(g_val(g, rng_normal(r, 0.0, 0.08)));
      j = (j + static_cast<int64_t>(1LL));
    }
    rows.push_back(row);
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(252);
  return rows;
}

ben::Array<int64_t> gpt_step(Graph& g, int64_t token_id, int64_t pos_id, ben::Array<ben::Array<int64_t>>& keys, ben::Array<ben::Array<int64_t>>& vals, const ModelWeights& w, int64_t n_head, int64_t head_dim) {
  BEN_TRACE_FN("gpt_step", "src/main.ben", 254);
  BEN_TRACE_LINE(255);
  auto n_embd = (n_head * head_dim);
  BEN_TRACE_LINE(256);
  auto tok_emb = w.wte[token_id];
  BEN_TRACE_LINE(257);
  auto pos_emb = w.wpe[pos_id];
  BEN_TRACE_LINE(258);
  ben::Array<int64_t> x;
  BEN_TRACE_LINE(259);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(260);
  while ((i < n_embd)) {
    x.push_back(g_add(g, tok_emb[i], pos_emb[i]));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(263);
  x = rmsnorm(g, x);
  BEN_TRACE_LINE(266);
  auto x_res1 = x;
  BEN_TRACE_LINE(267);
  x = rmsnorm(g, x);
  BEN_TRACE_LINE(268);
  auto q = linear(g, x, w.attn_wq);
  BEN_TRACE_LINE(269);
  auto k = linear(g, x, w.attn_wk);
  BEN_TRACE_LINE(270);
  auto v = linear(g, x, w.attn_wv);
  BEN_TRACE_LINE(271);
  keys.push_back(ben::move(k));
  BEN_TRACE_LINE(272);
  vals.push_back(ben::move(v));
  BEN_TRACE_LINE(274);
  auto inv_scale = (1.0 / ben::math_sqrt(static_cast<double>(head_dim)));
  BEN_TRACE_LINE(275);
  auto num_tokens = __ben_field_or_len(keys);
  BEN_TRACE_LINE(276);
  ben::Array<int64_t> x_attn;
  BEN_TRACE_LINE(277);
  int64_t h = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(278);
  while ((h < n_head)) {
    auto hs = (h * head_dim);
    ben::Array<int64_t> attn_logits;
    int64_t t = static_cast<int64_t>(0LL);
    while ((t < num_tokens)) {
      auto dot_acc = g_val(g, 0.0);
      int64_t d = static_cast<int64_t>(0LL);
      while ((d < head_dim)) {
        auto p = g_mul(g, q[(hs + d)], keys[t][(hs + d)]);
        dot_acc = g_add(g, dot_acc, p);
        d = (d + static_cast<int64_t>(1LL));
      }
      attn_logits.push_back(g_scale(g, dot_acc, inv_scale));
      t = (t + static_cast<int64_t>(1LL));
    }
    auto attn_weights = softmax(g, attn_logits);
    int64_t j = static_cast<int64_t>(0LL);
    while ((j < head_dim)) {
      auto acc = g_val(g, 0.0);
      t = static_cast<int64_t>(0LL);
      while ((t < num_tokens)) {
        auto wt = g_mul(g, attn_weights[t], vals[t][(hs + j)]);
        acc = g_add(g, acc, wt);
        t = (t + static_cast<int64_t>(1LL));
      }
      x_attn.push_back(acc);
      j = (j + static_cast<int64_t>(1LL));
    }
    h = (h + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(304);
  x = linear(g, x_attn, w.attn_wo);
  BEN_TRACE_LINE(305);
  ben::Array<int64_t> x_after_attn;
  BEN_TRACE_LINE(306);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(307);
  while ((i < n_embd)) {
    x_after_attn.push_back(g_add(g, x[i], x_res1[i]));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(312);
  auto x_res2 = x_after_attn;
  BEN_TRACE_LINE(313);
  x = rmsnorm(g, x_after_attn);
  BEN_TRACE_LINE(314);
  x = linear(g, x, w.mlp_fc1);
  BEN_TRACE_LINE(315);
  ben::Array<int64_t> x_relu;
  BEN_TRACE_LINE(316);
  auto n_fc1 = __ben_field_or_len(x);
  BEN_TRACE_LINE(317);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(318);
  while ((i < n_fc1)) {
    x_relu.push_back(g_relu(g, x[i]));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(321);
  x = linear(g, x_relu, w.mlp_fc2);
  BEN_TRACE_LINE(322);
  ben::Array<int64_t> x_out;
  BEN_TRACE_LINE(323);
  i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(324);
  while ((i < n_embd)) {
    x_out.push_back(g_add(g, x[i], x_res2[i]));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(328);
  return linear(g, x_out, w.lm_head);
}

int64_t sample_weighted(Rng& r, const ben::Array<double>& probs) {
  BEN_TRACE_FN("sample_weighted", "src/main.ben", 332);
  BEN_TRACE_LINE(333);
  auto u = rng_f64(r);
  BEN_TRACE_LINE(334);
  auto acc = 0.0;
  BEN_TRACE_LINE(335);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(336);
  auto n = __ben_field_or_len(probs);
  BEN_TRACE_LINE(337);
  while ((i < n)) {
    acc = (acc + probs[i]);
    if ((u <= acc)) {
      return i;
    }
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(342);
  return (n - static_cast<int64_t>(1LL));
}

ben::Result<int64_t, ben::String> parse_pos_i64(const ben::String& s) {
  BEN_TRACE_FN("parse_pos_i64", "src/main.ben", 352);
  BEN_TRACE_LINE(353);
  auto t = s.trim();
  BEN_TRACE_LINE(354);
  if (t.empty()) {
    return __ben_try_err(ben::String("expected positive integer, got empty string"));
  }
  BEN_TRACE_LINE(356);
  int64_t i = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(357);
  int64_t v = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(358);
  auto n = __ben_field_or_len(t);
  BEN_TRACE_LINE(359);
  while ((i < n)) {
    auto b = ben::str_byte_at(t, i);
    if (((b < static_cast<int64_t>(48LL)) || (b > static_cast<int64_t>(57LL)))) {
      return __ben_try_err((ben::String("expected positive integer, got '") + ben::to_str(s) + ben::String("'")));
    }
    v = ((v * static_cast<int64_t>(10LL)) + (b - static_cast<int64_t>(48LL)));
    i = (i + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(365);
  if ((v <= static_cast<int64_t>(0LL))) {
    return __ben_try_err((ben::String("value must be > 0, got '") + ben::to_str(s) + ben::String("'")));
  }
  BEN_TRACE_LINE(367);
  return v;
}

void print_usage() {
  BEN_TRACE_FN("print_usage", "src/main.ben", 369);
  BEN_TRACE_LINE(370);
  ben::print(ben::String("microgpt_ben 0.1.0 - Pure-BenLang character-level GPT (4,192 params)"));
  BEN_TRACE_LINE(371);
  ben::print(ben::String(""));
  BEN_TRACE_LINE(372);
  ben::print(ben::String("Usage: microgpt_ben [OPTIONS] [STEPS]"));
  BEN_TRACE_LINE(373);
  ben::print(ben::String(""));
  BEN_TRACE_LINE(374);
  ben::print(ben::String("Arguments:"));
  BEN_TRACE_LINE(375);
  ben::print(ben::String("  [STEPS]            Number of training steps (default: 200)"));
  BEN_TRACE_LINE(376);
  ben::print(ben::String(""));
  BEN_TRACE_LINE(377);
  ben::print(ben::String("Options:"));
  BEN_TRACE_LINE(378);
  ben::print(ben::String("  --steps <N>        Number of training steps (default: 200)"));
  BEN_TRACE_LINE(379);
  ben::print(ben::String("  --input <PATH>     Dataset file path (default: ./input.txt or fallback)"));
  BEN_TRACE_LINE(380);
  ben::print(ben::String("  --samples <N>      Number of names to sample after training (default: 10)"));
  BEN_TRACE_LINE(381);
  ben::print(ben::String("  --seed <N>         Deterministic PRNG seed (default: 42)"));
  BEN_TRACE_LINE(382);
  ben::print(ben::String("  -h, --help         Show this help message and exit"));
  BEN_TRACE_LINE(383);
  ben::print(ben::String("  -V, --version      Show version information and exit"));
}

ben::Result<CliConfig, ben::String> parse_cli_args(const ben::Array<ben::String>& args) {
  BEN_TRACE_FN("parse_cli_args", "src/main.ben", 385);
  BEN_TRACE_LINE(386);
  auto cfg = CliConfig{false, false, static_cast<int64_t>(200LL), static_cast<int64_t>(10LL), static_cast<int64_t>(42LL), ben::String("")};
  BEN_TRACE_LINE(394);
  auto seen_steps = false;
  BEN_TRACE_LINE(395);
  int64_t i = static_cast<int64_t>(1LL);
  BEN_TRACE_LINE(396);
  auto n = __ben_field_or_len(args);
  BEN_TRACE_LINE(397);
  while ((i < n)) {
    auto a = args[i];
    if (((a == ben::String("-h")) || (a == ben::String("--help")))) {
      cfg.show_help = true;
      return cfg;
    } else {
      if (((a == ben::String("-V")) || (a == ben::String("--version")))) {
        cfg.show_version = true;
        return cfg;
      } else {
        if ((a == ben::String("--steps"))) {
          if (((i + static_cast<int64_t>(1LL)) >= n)) {
            return __ben_try_err(ben::String("missing value for --steps"));
          }
          cfg.num_steps = (parse_pos_i64(args[(i + static_cast<int64_t>(1LL))])).unwrap();
          seen_steps = true;
          i = (i + static_cast<int64_t>(2LL));
        } else {
          if (ben::str_starts_with(a, ben::String("--steps="))) {
            auto val = ben::ben_slice(a, static_cast<int64_t>(8LL), static_cast<int64_t>(a.size()));
            cfg.num_steps = (parse_pos_i64(val)).unwrap();
            seen_steps = true;
            i = (i + static_cast<int64_t>(1LL));
          } else {
            if ((a == ben::String("--input"))) {
              if (((i + static_cast<int64_t>(1LL)) >= n)) {
                return __ben_try_err(ben::String("missing value for --input"));
              }
              cfg.input_path = args[(i + static_cast<int64_t>(1LL))];
              i = (i + static_cast<int64_t>(2LL));
            } else {
              if (ben::str_starts_with(a, ben::String("--input="))) {
                cfg.input_path = ben::ben_slice(a, static_cast<int64_t>(8LL), static_cast<int64_t>(a.size()));
                i = (i + static_cast<int64_t>(1LL));
              } else {
                if ((a == ben::String("--samples"))) {
                  if (((i + static_cast<int64_t>(1LL)) >= n)) {
                    return __ben_try_err(ben::String("missing value for --samples"));
                  }
                  cfg.num_samples = (parse_pos_i64(args[(i + static_cast<int64_t>(1LL))])).unwrap();
                  i = (i + static_cast<int64_t>(2LL));
                } else {
                  if (ben::str_starts_with(a, ben::String("--samples="))) {
                    auto val = ben::ben_slice(a, static_cast<int64_t>(10LL), static_cast<int64_t>(a.size()));
                    cfg.num_samples = (parse_pos_i64(val)).unwrap();
                    i = (i + static_cast<int64_t>(1LL));
                  } else {
                    if ((a == ben::String("--seed"))) {
                      if (((i + static_cast<int64_t>(1LL)) >= n)) {
                        return __ben_try_err(ben::String("missing value for --seed"));
                      }
                      cfg.seed = (parse_pos_i64(args[(i + static_cast<int64_t>(1LL))])).unwrap();
                      i = (i + static_cast<int64_t>(2LL));
                    } else {
                      if (ben::str_starts_with(a, ben::String("--seed="))) {
                        auto val = ben::ben_slice(a, static_cast<int64_t>(7LL), static_cast<int64_t>(a.size()));
                        cfg.seed = (parse_pos_i64(val)).unwrap();
                        i = (i + static_cast<int64_t>(1LL));
                      } else {
                        if (ben::str_starts_with(a, ben::String("-"))) {
                          return __ben_try_err((ben::String("unknown option: ") + ben::to_str(a) + ben::String(" (try --help)")));
                        } else {
                          if ((!seen_steps)) {
                            cfg.num_steps = (parse_pos_i64(a)).unwrap();
                            seen_steps = true;
                            i = (i + static_cast<int64_t>(1LL));
                          } else {
                            return __ben_try_err((ben::String("unexpected positional argument: ") + ben::to_str(a) + ben::String(" (try --help)")));
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  BEN_TRACE_LINE(450);
  return cfg;
}

ben::Result<ben::Unit, ben::String> run_microgpt() {
  BEN_TRACE_FN("run_microgpt", "src/main.ben", 452);
  BEN_TRACE_LINE(453);
  auto args = ben::cli_args();
  BEN_TRACE_LINE(454);
  auto __try_cfg = parse_cli_args(args);
  if (!__try_cfg) return __ben_try_err(__try_cfg.error());
  auto cfg = ben::move(*__try_cfg);
  BEN_TRACE_LINE(455);
  if (cfg.show_help) {
    print_usage();
    return ben::Unit{};
  }
  BEN_TRACE_LINE(458);
  if (cfg.show_version) {
    ben::print(ben::String("microgpt_ben 0.1.0"));
    return ben::Unit{};
  }
  BEN_TRACE_LINE(462);
  auto rng = Rng{cfg.seed};
  BEN_TRACE_LINE(465);
  auto raw_text = ben::String("");
  BEN_TRACE_LINE(466);
  if ((!cfg.input_path.empty())) {
    if (ben::fs_exists(cfg.input_path)) {
      auto __try_raw_text = ben::fs_read(cfg.input_path);
      if (!__try_raw_text) return __ben_try_err(__try_raw_text.error());
      raw_text = ben::move(*__try_raw_text);
    } else {
      return __ben_try_err((ben::String("input file not found: ") + ben::to_str(cfg.input_path)));
    }
  } else {
    if (ben::fs_exists(ben::String("input.txt"))) {
      auto __try_raw_text = ben::fs_read(ben::String("input.txt"));
      if (!__try_raw_text) return __ben_try_err(__try_raw_text.error());
      raw_text = ben::move(*__try_raw_text);
    } else {
      if (ben::fs_exists(ben::String("/home/ben/src/microgpt-ben/input.txt"))) {
        auto __try_raw_text = ben::fs_read(ben::String("/home/ben/src/microgpt-ben/input.txt"));
        if (!__try_raw_text) return __ben_try_err(__try_raw_text.error());
        raw_text = ben::move(*__try_raw_text);
      } else {
        if (ben::fs_exists(ben::String("/home/ben/src/microgpt-rs/input.txt"))) {
          auto __try_raw_text = ben::fs_read(ben::String("/home/ben/src/microgpt-rs/input.txt"));
          if (!__try_raw_text) return __ben_try_err(__try_raw_text.error());
          raw_text = ben::move(*__try_raw_text);
        } else {
          return __ben_try_err(ben::String("input.txt not found"));
        }
      }
    }
  }
  BEN_TRACE_LINE(480);
  auto raw_lines = ben::str_lines(raw_text);
  BEN_TRACE_LINE(481);
  ben::Array<ben::String> docs;
  BEN_TRACE_LINE(482);
  int64_t li = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(483);
  auto n_lines = __ben_field_or_len(raw_lines);
  BEN_TRACE_LINE(484);
  while ((li < n_lines)) {
    auto t = raw_lines[li].trim();
    if ((!t.empty())) {
      docs.push_back(t);
    }
    li = (li + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(490);
  auto n_docs = __ben_field_or_len(docs);
  BEN_TRACE_LINE(491);
  if ((n_docs == static_cast<int64_t>(0LL))) {
    return __ben_try_err(ben::String("dataset contains no non-empty documents"));
  }
  BEN_TRACE_LINE(495);
  auto si = (n_docs - static_cast<int64_t>(1LL));
  BEN_TRACE_LINE(496);
  while ((si > static_cast<int64_t>(0LL))) {
    auto j = (rng_next(rng) % (si + static_cast<int64_t>(1LL)));
    auto tmp = docs[si];
    docs.set(si, docs[j]);
    docs.set(j, tmp);
    si = (si - static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(503);
  ben::print((ben::String("num docs: ") + ben::to_str(n_docs)));
  BEN_TRACE_LINE(506);
  int64_t bos = static_cast<int64_t>(26LL);
  BEN_TRACE_LINE(507);
  int64_t vocab_size = static_cast<int64_t>(27LL);
  BEN_TRACE_LINE(508);
  ben::print((ben::String("vocab size: ") + ben::to_str(vocab_size)));
  BEN_TRACE_LINE(510);
  int64_t n_embd = static_cast<int64_t>(16LL);
  BEN_TRACE_LINE(511);
  int64_t n_head = static_cast<int64_t>(4LL);
  BEN_TRACE_LINE(512);
  int64_t head_dim = static_cast<int64_t>(4LL);
  BEN_TRACE_LINE(513);
  int64_t block_size = static_cast<int64_t>(16LL);
  BEN_TRACE_LINE(515);
  auto g = graph_new();
  BEN_TRACE_LINE(516);
  auto wte = make_matrix(g, rng, vocab_size, n_embd);
  BEN_TRACE_LINE(517);
  auto wpe = make_matrix(g, rng, block_size, n_embd);
  BEN_TRACE_LINE(518);
  auto lm_head = make_matrix(g, rng, vocab_size, n_embd);
  BEN_TRACE_LINE(519);
  auto attn_wq = make_matrix(g, rng, n_embd, n_embd);
  BEN_TRACE_LINE(520);
  auto attn_wk = make_matrix(g, rng, n_embd, n_embd);
  BEN_TRACE_LINE(521);
  auto attn_wv = make_matrix(g, rng, n_embd, n_embd);
  BEN_TRACE_LINE(522);
  auto attn_wo = make_matrix(g, rng, n_embd, n_embd);
  BEN_TRACE_LINE(523);
  auto mlp_fc1 = make_matrix(g, rng, (static_cast<int64_t>(4LL) * n_embd), n_embd);
  BEN_TRACE_LINE(524);
  auto mlp_fc2 = make_matrix(g, rng, n_embd, (static_cast<int64_t>(4LL) * n_embd));
  BEN_TRACE_LINE(525);
  auto weights = ModelWeights{ben::move(wte), ben::move(wpe), ben::move(lm_head), ben::move(attn_wq), ben::move(attn_wk), ben::move(attn_wv), ben::move(attn_wo), ben::move(mlp_fc1), ben::move(mlp_fc2)};
  BEN_TRACE_LINE(537);
  auto num_params = __ben_field_or_len(g.data);
  BEN_TRACE_LINE(538);
  ben::print((ben::String("num params: ") + ben::to_str(num_params)));
  BEN_TRACE_LINE(541);
  auto learning_rate = 0.01;
  BEN_TRACE_LINE(542);
  auto beta1 = 0.85;
  BEN_TRACE_LINE(543);
  auto beta2 = 0.99;
  BEN_TRACE_LINE(544);
  auto eps_adam = 0.00000001;
  BEN_TRACE_LINE(545);
  ben::Array<double> m_buf;
  BEN_TRACE_LINE(546);
  ben::Array<double> v_buf;
  BEN_TRACE_LINE(547);
  int64_t pi = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(548);
  while ((pi < num_params)) {
    m_buf.push_back(0.0);
    v_buf.push_back(0.0);
    pi = (pi + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(554);
  auto num_steps = cfg.num_steps;
  BEN_TRACE_LINE(555);
  int64_t step = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(556);
  while ((step < num_steps)) {
    g_reset(g, num_params);
    auto doc = docs[(step % n_docs)];
    ben::Array<int64_t> tokens;
    tokens.push_back(bos);
    int64_t ci = static_cast<int64_t>(0LL);
    auto dlen = __ben_field_or_len(doc);
    while ((ci < dlen)) {
      auto b = ben::str_byte_at(doc, ci);
      if (((b >= static_cast<int64_t>(97LL)) && (b <= static_cast<int64_t>(122LL)))) {
        tokens.push_back((b - static_cast<int64_t>(97LL)));
      }
      ci = (ci + static_cast<int64_t>(1LL));
    }
    tokens.push_back(bos);
    auto n_pos = (__ben_field_or_len(tokens) - static_cast<int64_t>(1LL));
    if ((n_pos > block_size)) {
      n_pos = block_size;
    }
    ben::Array<ben::Array<int64_t>> keys;
    ben::Array<ben::Array<int64_t>> vals;
    auto sum_loss = g_val(g, 0.0);
    int64_t pos_id = static_cast<int64_t>(0LL);
    while ((pos_id < n_pos)) {
      auto tok = tokens[pos_id];
      auto target = tokens[(pos_id + static_cast<int64_t>(1LL))];
      auto logits = gpt_step(g, tok, pos_id, keys, vals, weights, n_head, head_dim);
      auto probs = softmax(g, logits);
      auto log_p = g_log(g, probs[target]);
      auto neg_log_p = g_scale(g, log_p, (-1.0));
      sum_loss = g_add(g, sum_loss, neg_log_p);
      pos_id = (pos_id + static_cast<int64_t>(1LL));
    }
    auto loss = g_scale(g, sum_loss, (1.0 / static_cast<double>(n_pos)));
    g_backward(g, loss);
    auto lr_t = (learning_rate * (1.0 - (static_cast<double>(step) / static_cast<double>(num_steps))));
    auto b1_corr = (1.0 - ben::math_pow(beta1, static_cast<double>((step + static_cast<int64_t>(1LL)))));
    auto b2_corr = (1.0 - ben::math_pow(beta2, static_cast<double>((step + static_cast<int64_t>(1LL)))));
    int64_t p = static_cast<int64_t>(0LL);
    while ((p < num_params)) {
      auto gr = g.grad[p];
      auto m_new = ((beta1 * m_buf[p]) + ((1.0 - beta1) * gr));
      auto v_new = ((beta2 * v_buf[p]) + (((1.0 - beta2) * gr) * gr));
      m_buf.set(p, m_new);
      v_buf.set(p, v_new);
      auto m_hat = (m_new / b1_corr);
      auto v_hat = (v_new / b2_corr);
      auto upd = (g.data[p] - ((lr_t * m_hat) / (ben::math_sqrt(v_hat) + eps_adam)));
      g.data.set(p, upd);
      p = (p + static_cast<int64_t>(1LL));
    }
    if ((((step == static_cast<int64_t>(0LL)) || (((step + static_cast<int64_t>(1LL)) % static_cast<int64_t>(50LL)) == static_cast<int64_t>(0LL))) || ((step + static_cast<int64_t>(1LL)) == num_steps))) {
      auto step_num = (step + static_cast<int64_t>(1LL));
      auto loss_val = g.data[loss];
      ben::print((ben::String("step ") + ben::to_str(step_num) + ben::String(" / ") + ben::to_str(num_steps) + ben::String(" | loss ") + ben::to_str(loss_val)));
    }
    step = (step + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(615);
  auto temperature = 0.5;
  BEN_TRACE_LINE(616);
  ben::print(ben::String("--- inference (generated names) ---"));
  BEN_TRACE_LINE(617);
  int64_t s_idx = static_cast<int64_t>(0LL);
  BEN_TRACE_LINE(618);
  while ((s_idx < cfg.num_samples)) {
    g_reset(g, num_params);
    ben::Array<ben::Array<int64_t>> keys;
    ben::Array<ben::Array<int64_t>> vals;
    auto tok = bos;
    auto name = ben::String("");
    int64_t pos = static_cast<int64_t>(0LL);
    while ((pos < block_size)) {
      auto logits = gpt_step(g, tok, pos, keys, vals, weights, n_head, head_dim);
      ben::Array<int64_t> scaled;
      int64_t k = static_cast<int64_t>(0LL);
      while ((k < vocab_size)) {
        scaled.push_back(g_scale(g, logits[k], (1.0 / temperature)));
        k = (k + static_cast<int64_t>(1LL));
      }
      auto probs = softmax(g, scaled);
      ben::Array<double> pvals;
      k = static_cast<int64_t>(0LL);
      while ((k < vocab_size)) {
        pvals.push_back(g.data[probs[k]]);
        k = (k + static_cast<int64_t>(1LL));
      }
      tok = sample_weighted(rng, pvals);
      if ((tok == bos)) {
        break;
      }
      name = (name + ben::str_from_byte((static_cast<int64_t>(97LL) + tok)));
      pos = (pos + static_cast<int64_t>(1LL));
    }
    auto sn = (s_idx + static_cast<int64_t>(1LL));
    ben::print((ben::String("sample ") + ben::to_str(sn) + ben::String(": ") + ben::to_str(name)));
    s_idx = (s_idx + static_cast<int64_t>(1LL));
  }
  BEN_TRACE_LINE(646);
  return ben::Unit{};
}

