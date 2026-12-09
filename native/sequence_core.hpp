#pragma once
// Portable, platform-independent core for variable-length causal context inference.
// No Foundation/Metal here: the CPU service, the Metal service and every test share
// these exact semantics so whole-vs-segmented arrivals produce identical positions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace seq {

constexpr size_t K = 64;   // input vector width per position
constexpr size_t H = 32;   // hidden/output width per position
constexpr size_t DEFAULT_MAX_CONTEXT = 128;
constexpr size_t LIMIT_MIN = 1;
constexpr size_t LIMIT_MAX = 1024;
constexpr uint32_t MODEL_SEED = 20261209;

enum class RejectReason {
 None,
 InvalidId,
 InvalidLimit,
 LimitMismatch,
 EmptySequence,
 BadWidth,
 NonFinite,
 LimitExceeded
};

inline const char* reasonText(RejectReason r) {
 switch (r) {
  case RejectReason::InvalidId: return "invalid_id";
  case RejectReason::InvalidLimit: return "invalid_context_limit";
  case RejectReason::LimitMismatch: return "context_limit_mismatch";
  case RejectReason::EmptySequence: return "empty_sequence";
  case RejectReason::BadWidth: return "invalid_sequence_width";
  case RejectReason::NonFinite: return "nonfinite_value";
  case RejectReason::LimitExceeded: return "context_limit_exceeded";
  default: return "none";
 }
}

inline bool validToken(const std::string& s) {
 if (s.empty() || s.size() > 80) return false;
 for (unsigned char c : s)
  if (!std::isalnum(c) && c != '-' && c != '_') return false;
 return true;
}

inline bool validLimit(size_t limit) { return limit >= LIMIT_MIN && limit <= LIMIT_MAX; }

struct SequenceModel {
 std::array<float, K * H> w{};      // input weights, index [k*H+h]
 std::array<float, H * H> u{};      // recurrent weights, index [p*H+h]
 std::array<float, H> bias{};
 SequenceModel() {
  // Fixed xorshift32 stream (seed shared with the project baseline).
  uint32_t state = MODEL_SEED;
  auto next = [&]() {
   state ^= state << 13; state ^= state >> 17; state ^= state << 5;
   return float(int(state % 2001) - 1000) / 1000.f;
  };
  for (float& v : w) v = next();
  // Recurrent matrix is scaled into a contractive range so the ReLU recurrence stays
  // finite and well-conditioned across the full 1024-position context limit; an
  // unscaled random 32x32 matrix has spectral radius well above 1 and diverges.
  constexpr float recurrentScale = 0.05f;
  for (float& v : u) v = next() * recurrentScale;
  for (float& v : bias) v = next();
 }
 // Test-only constructor with caller-supplied parameters.
 SequenceModel(std::vector<float> wv, std::vector<float> uv, std::vector<float> bv) {
  if (wv.size() != w.size() || uv.size() != u.size() || bv.size() != bias.size())
   throw std::invalid_argument("sequence model parameter size mismatch");
  std::copy(wv.begin(), wv.end(), w.begin());
  std::copy(uv.begin(), uv.end(), u.begin());
  std::copy(bv.begin(), bv.end(), bias.begin());
 }
};

// One causal step. prev points to H floats; at position 0 the caller passes zeros.
// The accumulation order (bias, input loop, recurrent loop, scalar fp32) is part of
// the contract: the Metal kernel and the CPU path use the identical order.
inline void stepForward(const SequenceModel& m, const float* x, const float* prev, float* out) {
 for (size_t h = 0; h < H; ++h) {
  float acc = m.bias[h];
  for (size_t k = 0; k < K; ++k) acc += x[k] * m.w[k * H + h];
  for (size_t p = 0; p < H; ++p) acc += prev[p] * m.u[p * H + h];
  out[h] = acc > 0.f ? acc : 0.f;
 }
}

// Runs a whole sequence starting from a zero hidden state. Output layout: T rows of H.
inline std::vector<float> runWindow(const SequenceModel& m, const float* x, size_t positions) {
 std::vector<float> out(positions * H);
 std::array<float, H> prev{};
 std::array<float, H> cur{};
 for (size_t t = 0; t < positions; ++t) {
  stepForward(m, x + t * K, prev.data(), cur.data());
  std::copy(cur.begin(), cur.end(), out.begin() + t * H);
  prev = cur;
 }
 return out;
}

// Independent double-accumulation reference for the same recurrence.
inline std::vector<double> referenceWindow(const SequenceModel& m, const float* x, size_t positions) {
 std::vector<double> out(positions * H);
 std::array<double, H> prev{};
 for (size_t t = 0; t < positions; ++t) {
  for (size_t h = 0; h < H; ++h) {
   double acc = m.bias[h];
   for (size_t k = 0; k < K; ++k) acc += double(x[t * K + k]) * double(m.w[k * H + h]);
   for (size_t p = 0; p < H; ++p) acc += prev[p] * double(m.u[p * H + h]);
   out[t * H + h] = std::max(0.0, acc);
  }
  for (size_t h = 0; h < H; ++h) prev[h] = out[t * H + h];
 }
 return out;
}

inline float replayValue(size_t seqId, size_t t, size_t k) {
 size_t h = seqId * 73856093u ^ (t + 1) * 19349663u ^ (k + 3) * 83492791u;
 return float(int(h % 201) - 100) / 100.f;
}

struct SegmentPlan {
 size_t start = 0;        // global timeline index of the first returned row
 size_t dropped = 0;      // positions discarded from the front by this call
 bool truncated = false;  // any discard ever happened on this window/call
 size_t window = 0;       // retained window length after the append
 size_t segment = 0;      // newly appended position count
};

struct SessionState {
 std::string id;
 size_t limit = DEFAULT_MAX_CONTEXT;
 std::vector<float> history;            // retained positions, row-major K floats each, <= limit
 size_t totalAccepted = 0;              // positions ever accepted, including dropped ones
 size_t totalDropped = 0;               // positions discarded by explicit truncation
 bool everTruncated = false;
 SessionState() = default;
 SessionState(std::string id_, size_t limit_) : id(std::move(id_)), limit(limit_) {}
 size_t retained() const { return history.size() / K; }
};

// Validates and appends a segment to a session. On rejection the session is left
// untouched and a RejectReason other than None is returned.
inline RejectReason appendSegment(SessionState& s, const std::vector<float>& flat,
                                  bool truncate, SegmentPlan& plan) {
 plan = SegmentPlan{};
 if (flat.empty() || flat.size() % K != 0) return RejectReason::EmptySequence;
 const size_t add = flat.size() / K;
 for (float v : flat) if (!std::isfinite(v)) return RejectReason::NonFinite;
 const size_t cur = s.retained();
 if (cur + add > s.limit && !truncate) return RejectReason::LimitExceeded;
 size_t drop = 0;
 if (cur + add > s.limit) {
  drop = cur + add - s.limit;
  s.history.erase(s.history.begin(), s.history.begin() + drop * K);
  s.totalDropped += drop;
  s.everTruncated = true;
 }
 s.history.insert(s.history.end(), flat.begin(), flat.end());
 s.totalAccepted += add;
 plan.start = s.totalAccepted - add;
 plan.dropped = drop;
 plan.truncated = drop > 0;
 plan.window = s.retained();
 plan.segment = add;
 return RejectReason::None;
}

struct OneShotOutcome {
 std::vector<float> outputs;           // rows for the retained (sub)sequence
 size_t start = 0;
 size_t dropped = 0;
 bool truncated = false;
};

// A self-contained sequence request: no session state is read or written.
inline RejectReason runOneShot(const SequenceModel& m, const std::vector<float>& flat,
                               size_t limit, bool truncate, OneShotOutcome& out) {
 if (flat.empty() || flat.size() % K != 0) return RejectReason::EmptySequence;
 for (float v : flat) if (!std::isfinite(v)) return RejectReason::NonFinite;
 if (!validLimit(limit)) return RejectReason::InvalidLimit;
 const size_t total = flat.size() / K;
 size_t drop = 0;
 const float* begin = flat.data();
 if (total > limit) {
  if (!truncate) return RejectReason::LimitExceeded;
  drop = total - limit;
  begin += drop * K;
 }
 const size_t kept = total - drop;
 out.outputs = runWindow(m, begin, kept);
 out.start = drop;
 out.dropped = drop;
 out.truncated = drop > 0;
 return RejectReason::None;
}

// Recomputes the retained window of a session from a zero hidden state, then returns
// only the rows belonging to the newest segment. Deterministic under truncation.
inline std::vector<float> sessionSegmentOutputs(const SequenceModel& m, const SessionState& s,
                                                const SegmentPlan& plan) {
 std::vector<float> window = runWindow(m, s.history.data(), s.retained());
 const size_t keep = plan.segment * H;
 std::vector<float> rows(keep);
 std::copy(window.end() - keep, window.end(), rows.begin());
 return rows;
}

inline size_t modelWorkingSetBytes() {
 return (K * H + H * H + H) * sizeof(float);
}
inline size_t sessionWorkingSetBytes(const SessionState& s) {
 return s.history.capacity() * sizeof(float) + H * sizeof(float);
}

} // namespace seq
