#include "sequence_core.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <random>

using namespace seq;

static SequenceModel tinyModel() {
 // Hand-sized model: W and U are identity-like with known constants, bias fixed.
 std::vector<float> w(K * H, 0.f), u(H * H, 0.f), b(H);
 for (size_t h = 0; h < H; ++h) {
  w[h * H + h] = 0.5f;             // x[h] contributes half
  u[h * H + h] = 0.25f;            // previous hidden[h] contributes a quarter
  b[h] = h == 0 ? -1.f : 0.1f;     // one ReLU-zeroing channel
 }
 return SequenceModel(w, u, b);
}

int main() {
 // 1. Hand-computed first two steps on channel 0 (bias -1, weights .5 and .25).
 {
  SequenceModel m = tinyModel();
  std::vector<float> x(2 * K, 0.f);
  x[0] = 4.f;                       // x_0[0] = 4
  x[K + 0] = 2.f;                   // x_1[0] = 2
  auto y = runWindow(m, x.data(), 2);
  float h0 = -1.f + 4.f * 0.5f;    // 1.0
  float h1 = -1.f + 2.f * 0.5f + h0 * 0.25f; // 0.25
  assert(y[0] == h0);
  assert(y[H] == h1);
  // Channel 1: bias 0.1, zero inputs -> 0.1 then 0.125.
  assert(y[1] == 0.1f);
  assert(y[H + 1] == 0.1f + 0.1f * 0.25f);
  // Double reference agrees within fp32 tolerance.
  auto ref = referenceWindow(m, x.data(), 2);
  for (size_t i = 0; i < y.size(); ++i) assert(std::abs(y[i] - float(ref[i])) <= 1e-5f * (1.f + float(std::abs(ref[i]))));
 }

 // 2. Causality: changing a later position must not change earlier positions.
 {
  SequenceModel m;
  std::mt19937 rng(7);
  std::vector<float> a(6 * K), b(6 * K);
  for (float& v : a) v = float(int(rng() % 201) - 100) / 100.f;
  b = a;
  for (size_t k = 0; k < K; ++k) b[5 * K + k] += 0.7f;
  auto ya = runWindow(m, a.data(), 6), yb = runWindow(m, b.data(), 6);
  for (size_t t = 0; t < 5; ++t)
   for (size_t h = 0; h < H; ++h) assert(ya[t * H + h] == yb[t * H + h]);
  bool changed = false;
  for (size_t h = 0; h < H; ++h) changed |= ya[5 * H + h] != yb[5 * H + h];
  assert(changed);
 }

 // 3. Whole arrival vs segmented arrival: bit-identical per-position outputs.
 {
  SequenceModel m;
  std::mt19937 rng(11);
  const size_t T = 20;
  std::vector<float> whole(T * K);
  for (float& v : whole) v = float(int(rng() % 2001) - 1000) / 1000.f;
  auto expected = runWindow(m, whole.data(), T);
  std::vector<std::vector<size_t>> cutPlans = {{1, 1, 1, 17}, {7, 13}, {20}, {3, 2, 5, 1, 9}};
  for (const auto& cuts : cutPlans) {
   SessionState s("s", DEFAULT_MAX_CONTEXT);
   size_t off = 0;
   for (size_t add : cuts) {
    std::vector<float> seg(whole.begin() + off * K, whole.begin() + (off + add) * K);
    SegmentPlan plan;
    RejectReason r = appendSegment(s, seg, false, plan);
    assert(r == RejectReason::None);
    auto rows = sessionSegmentOutputs(m, s, plan);
    assert(rows.size() == add * H);
    for (size_t i = 0; i < rows.size(); ++i) assert(rows[i] == expected[(off * H) + i]);
    off += add;
   }
   assert(off == T);
  }
 }

 // 4. Interleaved sessions never share context: each session equals its own whole run.
 {
  SequenceModel m;
  std::mt19937 rng(23);
  SessionState a("a", DEFAULT_MAX_CONTEXT), b("b", DEFAULT_MAX_CONTEXT);
  std::vector<float> va(9 * K), vb(9 * K);
  for (float& v : va) v = float(int(rng() % 2001) - 1000) / 1000.f;
  for (float& v : vb) v = float(int(rng() % 2001) - 1000) / 1000.f;
  auto ea = runWindow(m, va.data(), 9), eb = runWindow(m, vb.data(), 9);
  size_t ia = 0, ib = 0;
  auto push = [&](SessionState& s, const std::vector<float>& full, size_t t, const std::vector<float>& expect) {
   std::vector<float> one(full.begin() + t * K, full.begin() + (t + 1) * K);
   SegmentPlan plan;
   assert(appendSegment(s, one, false, plan) == RejectReason::None);
   auto rows = sessionSegmentOutputs(m, s, plan);
   for (size_t h = 0; h < H; ++h) assert(rows[h] == expect[t * H + h]);
  };
  for (size_t round = 0; round < 3; ++round) {
   push(a, va, ia++, ea); push(b, vb, ib++, eb);
   push(b, vb, ib++, eb); push(a, va, ia++, ea);
   push(a, va, ia++, ea); push(b, vb, ib++, eb);
  }
 }

 // 5. Truncation: explicit repeatable result equal to a one-shot run of the retained window;
 //    hard rejection when truncation is not requested.
 {
  SequenceModel m;
  std::mt19937 rng(31);
  const size_t limit = 5, T = 8;
  std::vector<float> full(T * K);
  for (float& v : full) v = float(int(rng() % 2001) - 1000) / 1000.f;
  SessionState s("s", limit);
  SegmentPlan plan;
  std::vector<float> first(full.begin(), full.begin() + 6 * K);
  assert(appendSegment(s, first, false, plan) == RejectReason::LimitExceeded);
  assert(s.retained() == 0 && s.totalAccepted == 0); // rejected append changed nothing
  std::vector<float> pre(full.begin(), full.begin() + 3 * K);
  assert(appendSegment(s, pre, false, plan) == RejectReason::None);
  std::vector<float> rest(full.begin() + 3 * K, full.end());
  assert(appendSegment(s, rest, true, plan) == RejectReason::None);
  assert(plan.dropped == 3 && plan.truncated && s.retained() == limit);
  auto retained = runWindow(m, full.data() + 3 * K, limit);
  auto rows = sessionSegmentOutputs(m, s, plan);
  assert(rows.size() == 5 * H);
  for (size_t i = 0; i < rows.size(); ++i) assert(rows[i] == retained[i]);
  // One-shot truncation yields the identical retained rows and metadata.
  OneShotOutcome one;
  assert(runOneShot(m, full, limit, true, one) == RejectReason::None);
  assert(one.dropped == 3 && one.start == 3 && one.truncated);
  assert(one.outputs == retained);
  // Without truncation the over-limit one-shot request is rejected.
  OneShotOutcome refused;
  assert(runOneShot(m, full, limit, false, refused) == RejectReason::LimitExceeded);
  assert(refused.outputs.empty());
 }

 // 6. Empty / malformed / non-finite / bad limits are rejected deterministically.
 {
  SequenceModel m;
  SessionState s("s", DEFAULT_MAX_CONTEXT);
  SegmentPlan plan;
  std::vector<float> empty;
  assert(appendSegment(s, empty, false, plan) == RejectReason::EmptySequence);
  std::vector<float> ragged(K + 1, 0.f);
  assert(appendSegment(s, ragged, false, plan) == RejectReason::EmptySequence);
  std::vector<float> bad(K, std::numeric_limits<float>::infinity());
  assert(appendSegment(s, bad, false, plan) == RejectReason::NonFinite);
  OneShotOutcome one;
  assert(runOneShot(m, bad, DEFAULT_MAX_CONTEXT, false, one) == RejectReason::NonFinite);
  assert(runOneShot(m, std::vector<float>(K, 0.f), 0, false, one) == RejectReason::InvalidLimit);
  assert(runOneShot(m, std::vector<float>(K, 0.f), LIMIT_MAX + 1, false, one) == RejectReason::InvalidLimit);
  assert(validToken("ok-1_x") && !validToken("") && !validToken(std::string(81, 'a')) && !validToken("bad id"));
  // Repeat the same rejection twice: same reason, unchanged state.
  for (int i = 0; i < 2; ++i) {
   RejectReason r = appendSegment(s, std::vector<float>((DEFAULT_MAX_CONTEXT + 1) * K, 0.f), false, plan);
   assert(r == RejectReason::LimitExceeded && s.retained() == 0);
  }
 }

 // 7. Determinism across repeated runs and the fixed-seed model matches its own digest inputs.
 {
  SequenceModel m1, m2;
  assert(m1.w == m2.w && m1.u == m2.u && m1.bias == m2.bias);
  std::vector<float> x(10 * K);
  for (size_t i = 0; i < x.size(); ++i) x[i] = replayValue(2, i / K, i % K);
  assert(runWindow(m1, x.data(), 10) == runWindow(m2, x.data(), 10));
  assert(modelWorkingSetBytes() == (K * H + H * H + H) * 4);
 }

 // 8. The contractive recurrent model stays finite and bounded at the full context limit.
 {
  SequenceModel m;
  std::mt19937 rng(41);
  std::vector<float> longSeq(LIMIT_MAX * K);
  for (float& v : longSeq) v = float(int(rng() % 2001) - 1000) / 1000.f;
  auto y = runWindow(m, longSeq.data(), LIMIT_MAX);
  float peak = 0;
  for (float v : y) { assert(std::isfinite(v)); peak = std::max(peak, std::abs(v)); }
  assert(peak < 1e6f);
  // Re-running the same long sequence whole and as one session segment gives identical rows.
  SessionState s("long", LIMIT_MAX);
  SegmentPlan plan;
  assert(appendSegment(s, longSeq, false, plan) == RejectReason::None);
  auto segmented = runWindow(m, s.history.data(), s.retained());
  assert(segmented == y);
 }

 std::cout << "sequence core: causality, whole/segment parity, isolation, truncation and rejections passed\n";
 return 0;
}
