// Portable CPU inference service with the same JSONL contract as the Metal service,
// plus variable-length causal context requests. Builds and runs on any C++17 host so
// the causal semantics are verifiable outside macOS; the Metal service mirrors it.
#include "../sequence_core.hpp"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>
#include <vector>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;
using namespace seq;

// Acceptance gates for the semantic load. They are enforced here and re-checked by
// scripts/test-sequence-service.py; see README "可变长度上下文验收界限".
constexpr double ACCEPT_P95_LATENCY_MS = 50.0;   // per-request end-to-end p95 ceiling
constexpr long ACCEPT_PEAK_RSS_BYTES = 256L * 1024 * 1024;
constexpr double ACCEPT_SCALED_ERROR = 1e-4;     // fp32 vs independent double reference
constexpr double SEGMENT_DRIFT_LIMIT = 0.0;      // whole vs segmented must be bit-identical

namespace {

uint32_t xorshift(uint32_t& state) {
 state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state;
}

struct LegacyModel { // Original 64 -> 32 GEMM+bias+ReLU path, fixed seed.
 std::vector<float> b, bias;
 LegacyModel() : b(64 * 32), bias(32) {
  uint32_t state = MODEL_SEED;
  for (float& v : b) v = float(int(xorshift(state) % 2001) - 1000) / 1000.f;
  for (float& v : bias) v = float(int(xorshift(state) % 2001) - 1000) / 1000.f;
 }
 void forward(const float* x, float* out) const {
  for (size_t h = 0; h < 32; ++h) {
   float acc = bias[h];
   for (size_t k = 0; k < 64; ++k) acc += x[k] * b[k * 32 + h];
   out[h] = acc > 0.f ? acc : 0.f;
  }
 }
};

double millis(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
double percentile(std::vector<double> v, double q) {
 if (v.empty()) return 0;
 std::sort(v.begin(), v.end());
 return v[size_t(q * (v.size() - 1))];
}

enum class Kind { Vector, OneShot, Append };

struct Job {
 Kind kind;
 std::string id;
 std::vector<float> payload;          // 64 floats, or row-major sequence of K-wide rows
 size_t limit = DEFAULT_MAX_CONTEXT;
 bool truncate = false;
 std::string sessionId;
 Clock::time_point accepted;
};

struct SequenceResponse {
 std::string id;
 std::vector<float> rows;
 size_t start = 0, dropped = 0, window = 0, segment = 0;
 bool truncated = false;
 bool oneShot = false;
 double latencyMs = 0, waitMs = 0, computeMs = 0;
};

} // namespace

int main(int argc, char** argv) {
 std::string mode = "stdin", trace = "";
 size_t maxBatch = 16, maxQueued = 256;
 bool summaryOnly = false, verify = false;
 for (int i = 1; i < argc; ++i) {
  std::string key = argv[i];
  if (key == "--summary-only") { summaryOnly = true; continue; }
  if (key == "--verify") { verify = true; continue; }
  if (i + 1 >= argc) { std::cerr << "option needs value: " << key << '\n'; return 1; }
  std::string value = argv[++i];
  if (key == "--mode") mode = value;
  else if (key == "--trace") trace = value;
  else if (key == "--batch") { try { maxBatch = std::stoul(value); } catch (...) { std::cerr << "bad batch\n"; return 1; } }
  else if (key == "--queue") { try { maxQueued = std::stoul(value); } catch (...) { std::cerr << "bad queue\n"; return 1; } }
  else { std::cerr << "unknown option: " << key << '\n'; return 1; }
 }
 if ((mode != "stdin" && mode != "replay") ||
     (mode == "replay" && trace != "burst" && trace != "sparse" && trace != "causal") ||
     maxBatch < 1 || maxBatch > 32 || maxQueued < 1 || maxQueued > 100000) {
  std::cerr << "invalid service configuration\n";
  return 1;
 }

 SequenceModel seqModel;
 LegacyModel legacy;

 std::mutex outMutex, queueMutex;
 std::condition_variable cv;
 std::deque<Job> queue;
 std::set<std::string> seenIds;
 std::map<std::string, SessionState> sessions;
 bool done = false;
 size_t accepted = 0, rejected = 0, completed = 0, failed = 0, batches = 0, queuePeak = 0;
 size_t seqAccepted = 0, vectorAccepted = 0;
 double maxScaledError = 0, maxSegmentDrift = 0;
 size_t segmentComparisons = 0, driftPositions = 0;
 size_t logicalPeakBytes = 0;
 std::vector<double> latency, waits, computeSamples;
 std::vector<size_t> batchSizes;
 struct StoredSequence { std::string id; std::vector<float> rows; size_t start, dropped; bool truncated, oneShot; };
 std::vector<StoredSequence> storedSequences;
 std::mutex storeMutex;
 size_t inflight = 0; // accepted sequence/vector jobs not yet fully processed
 std::condition_variable drainCv;

 auto emit = [&](const std::string& line) {
  std::lock_guard<std::mutex> lock(outMutex);
  std::cout << line << '\n' << std::flush;
 };
 auto reject = [&](const std::string& id, const std::string& reason) {
  ++rejected;
  emit(std::string("{\"type\":\"reject\",\"id\":") + jsonEscape(id.empty() ? "" : id) + ",\"reason\":" + jsonEscape(reason) + "}");
 };
 auto floatArray = [](const std::vector<float>& v) {
  std::ostringstream out;
  out.precision(9);
  out << '[';
  for (size_t i = 0; i < v.size(); ++i) { if (i) out << ','; out << v[i]; }
  out << ']';
  return out.str();
 };

 // Validation that does not depend on mutable session state happens before enqueue.
 auto validateSequence = [&](const std::vector<float>& flat, size_t limit, RejectReason& reason) {
  if (!validLimit(limit)) { reason = RejectReason::InvalidLimit; return false; }
  if (flat.empty() || flat.size() % K != 0) { reason = RejectReason::EmptySequence; return false; }
  for (float v : flat) if (!std::isfinite(v)) { reason = RejectReason::NonFinite; return false; }
  return true;
 };
 auto enqueue = [&](Job job) {
  std::lock_guard<std::mutex> lock(queueMutex);
  if (queue.size() >= maxQueued) { reject(job.id, "queue_full"); return; }
  if (!validToken(job.id)) { reject("", "invalid_id"); return; }
  if (seenIds.count(job.id)) { reject(job.id, "duplicate_id"); return; }
  if (job.kind == Kind::Vector) {
   if (job.payload.size() != 64) { reject(job.id, "invalid_vector_length"); return; }
   for (float v : job.payload) if (!std::isfinite(v)) { reject(job.id, "nonfinite_vector"); return; }
  } else {
   RejectReason reason;
   if (!validateSequence(job.payload, job.limit, reason)) { reject(job.id, reasonText(reason)); return; }
   if (job.kind == Kind::Append && !validToken(job.sessionId)) { reject(job.id, "invalid_id"); return; }
  }
  job.accepted = Clock::now();
  seenIds.insert(job.id);
  queue.push_back(std::move(job));
  ++accepted;
  ++inflight;
  queuePeak = std::max(queuePeak, queue.size());
  cv.notify_one();
 };

 auto emitSequence = [&](const SequenceResponse& r) {
  {
   std::lock_guard<std::mutex> lock(storeMutex);
   storedSequences.push_back({r.id, r.rows, r.start, r.dropped, r.truncated, r.oneShot});
  }
  if (summaryOnly) return;
  std::ostringstream line;
  line.precision(9);
  line << "{\"type\":\"sequence_result\",\"id\":" << jsonEscape(r.id)
       << ",\"status\":\"completed\",\"latencyMs\":" << r.latencyMs
       << ",\"queueWaitMs\":" << r.waitMs
       << ",\"computeMs\":" << r.computeMs
       << ",\"contextStart\":" << r.start
       << ",\"positions\":" << (r.rows.size() / H)
       << ",\"segmentPositions\":" << r.segment
       << ",\"contextWindow\":" << r.window
       << ",\"droppedPositions\":" << r.dropped
       << ",\"truncated\":" << (r.truncated ? "true" : "false")
       << ",\"oneShot\":" << (r.oneShot ? "true" : "false")
       << ",\"output\":" << floatArray(r.rows) << "}";
  emit(line.str());
 };

 std::thread worker([&] {
  for (;;) {
   std::vector<Job> group;
   {
    std::unique_lock<std::mutex> lock(queueMutex);
    cv.wait(lock, [&] { return done || !queue.empty(); });
    if (queue.empty() && done) break;
    std::set<std::string> sessionsInBatch;
    while (!queue.empty() && group.size() < maxBatch) {
     const Job& front = queue.front();
     // At most one pending segment per session per batch keeps recurrence ordering exact.
     if (front.kind == Kind::Append && sessionsInBatch.count(front.sessionId)) break;
     group.push_back(std::move(queue.front()));
     queue.pop_front();
     if (group.back().kind == Kind::Append) sessionsInBatch.insert(group.back().sessionId);
    }
   }
   size_t sessionBytes = 0;
   {
    std::lock_guard<std::mutex> lock(queueMutex);
    for (auto& kv : sessions) sessionBytes += sessionWorkingSetBytes(kv.second);
   }
   size_t groupSequenceRows = 0, groupVectors = 0;
   for (const Job& j : group) { if (j.kind == Kind::Vector) ++groupVectors; else groupSequenceRows += j.payload.size() / K; }
   size_t groupBytes = groupSequenceRows * (K + H) * sizeof(float) + groupVectors * (64 + 32) * sizeof(float);
   logicalPeakBytes = std::max(logicalPeakBytes, modelWorkingSetBytes() + sessionBytes + groupBytes);
   ++batches;
   batchSizes.push_back(group.size());

   for (Job& job : group) {
    auto start = Clock::now();
    waits.push_back(millis(start - job.accepted));
    SequenceResponse resp;
    resp.id = job.id;
    struct InFlightGuard {
     size_t& counter; std::mutex& m; std::condition_variable& cv;
     ~InFlightGuard() { { std::lock_guard<std::mutex> lk(m); --counter; } cv.notify_all(); }
    } guard{inflight, queueMutex, drainCv};
    try {
     if (job.kind == Kind::Vector) {
      std::array<float, 32> y{};
      legacy.forward(job.payload.data(), y.data());
      auto end = Clock::now();
      double compute = millis(end - start);
      computeSamples.push_back(compute);
      latency.push_back(millis(end - job.accepted));
      ++completed; ++vectorAccepted;
      if (!summaryOnly) {
       std::ostringstream line;
       line.precision(9);
       line << "{\"type\":\"result\",\"id\":" << jsonEscape(job.id)
            << ",\"status\":\"completed\",\"latencyMs\":" << latency.back()
            << ",\"queueWaitMs\":" << millis(start - job.accepted)
            << ",\"output\":" << floatArray(std::vector<float>(y.begin(), y.end())) << "}";
       emit(line.str());
      }
     } else {
      std::vector<float> rows;
      size_t startIndex = 0, dropped = 0, window = 0, segment = 0;
      bool truncated = false;
      if (job.kind == Kind::OneShot) {
       OneShotOutcome out;
       RejectReason r = runOneShot(seqModel, job.payload, job.limit, job.truncate, out);
       if (r != RejectReason::None) { reject(job.id, reasonText(r)); continue; }
       rows = std::move(out.outputs);
       startIndex = out.start; dropped = out.dropped; truncated = out.truncated;
       window = rows.size() / H; segment = window;
       resp.oneShot = true;
      } else {
       SessionState* sp = nullptr;
       {
        std::lock_guard<std::mutex> lock(queueMutex);
        auto it = sessions.find(job.sessionId);
        if (it == sessions.end()) {
         sessions.emplace(job.sessionId, SessionState(job.sessionId, job.limit));
         it = sessions.find(job.sessionId);
        } else if (it->second.limit != job.limit) {
         reject(job.id, reasonText(RejectReason::LimitMismatch));
         continue;
        }
        sp = &it->second;
        SegmentPlan plan;
        RejectReason r = appendSegment(*sp, job.payload, job.truncate, plan);
        if (r != RejectReason::None) { reject(job.id, reasonText(r)); continue; }
        // Return every currently visible position: after truncation the window is
        // recomputed from a zero hidden state, so older in-window rows change too.
        rows = runWindow(seqModel, sp->history.data(), sp->retained());
        startIndex = plan.start; dropped = plan.dropped; truncated = sp->everTruncated || plan.truncated;
        window = plan.window; segment = plan.segment;
       }
      }
      if (verify) {
       // Independent double reference over the exact window that produced these rows.
       std::vector<float> windowInputs;
       if (job.kind == Kind::OneShot) {
        windowInputs.assign(job.payload.begin() + dropped * K, job.payload.end());
       } else {
        std::lock_guard<std::mutex> lock(queueMutex);
        const auto& s = sessions.at(job.sessionId);
        windowInputs = s.history;
       }
       auto ref = referenceWindow(seqModel, windowInputs.data(), windowInputs.size() / K);
       for (size_t i = 0; i < rows.size(); ++i) {
        if (!std::isfinite(rows[i])) throw std::runtime_error("nonfinite_sequence_output");
        double rv = ref[i];
        double e = std::abs(double(rows[i]) - rv) / (1.0 + std::abs(rv));
        maxScaledError = std::max(maxScaledError, e);
       }
      }
      auto end = Clock::now();
      double compute = millis(end - start);
      computeSamples.push_back(compute);
      latency.push_back(millis(end - job.accepted));
      ++completed; ++seqAccepted;
      resp.rows = std::move(rows);
      resp.start = startIndex; resp.dropped = dropped; resp.window = window;
      resp.segment = segment; resp.truncated = truncated;
      resp.latencyMs = latency.back(); resp.waitMs = millis(start - job.accepted);
      resp.computeMs = compute;
      emitSequence(resp);
     }
    } catch (const std::exception& e) {
     ++failed;
     emit(std::string("{\"type\":\"failure\",\"id\":") + jsonEscape(job.id) + ",\"reason\":" + jsonEscape(e.what()) + "}");
    }
   }
  }
 });

 auto measureStart = Clock::now();

 if (mode == "replay") {
  if (trace == "burst" || trace == "sparse") {
   size_t count = trace == "burst" ? 128 : 20;
   double stepMs = trace == "burst" ? 0.025 : 1.0;
   auto origin = Clock::now();
   for (size_t i = 0; i < count; ++i) {
    std::this_thread::sleep_until(origin + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(i * stepMs)));
    std::vector<float> x(64);
    for (size_t k = 0; k < 64; ++k) x[k] = float(int((i * 17 + k * 13) % 101) - 50) / 50.f;
    Job j; j.kind = Kind::Vector; j.id = "r" + std::to_string(i); j.payload = std::move(x);
    enqueue(std::move(j));
   }
  } else {
   // Causal semantic load: long and short sequences interleaved; each split sequence
   // is paired with an identical whole-arrival one-shot so the report enforces zero
   // per-position drift. Deterministic inputs via replayValue.
   struct Spec { size_t seqId, len; bool split; std::string session; size_t limit; bool truncate; };
   std::vector<Spec> specs = {
    {0, 9,  true,  "sess-a", DEFAULT_MAX_CONTEXT, false},
    {1, 4,  false, "",       DEFAULT_MAX_CONTEXT, false},
    {2, 12, true,  "sess-b", DEFAULT_MAX_CONTEXT, false},
    {3, 2,  false, "",       DEFAULT_MAX_CONTEXT, false},
    {4, 130, true, "sess-c", 128,                  true},
   };
   // Expected whole-window outputs. The contract is "truncation forgets the evicted
   // prefix": after a drop, the retained window restarts from a zero hidden state and
   // is therefore exactly reproducible by a one-shot run over that same window.
   std::map<size_t, std::vector<float>> expected;
   std::map<size_t, size_t> expectedDrop;
   for (const Spec& sp : specs) {
    std::vector<float> full(sp.len * K);
    for (size_t t = 0; t < sp.len; ++t)
     for (size_t k = 0; k < K; ++k) full[t * K + k] = replayValue(sp.seqId, t, k);
    size_t drop = sp.len > sp.limit ? sp.len - sp.limit : 0;
    expected[sp.seqId] = runWindow(seqModel, full.data() + drop * K, sp.len - drop);
    expectedDrop[sp.seqId] = drop;
   }
   std::map<std::string, size_t> sent;
   size_t nextId = 0;
   bool progress = true;
   while (progress) {
    progress = false;
    for (const Spec& sp : specs) {
     std::string key = sp.session + ":" + std::to_string(sp.seqId);
     size_t pos = sent[key];
     if (pos >= sp.len) continue;
     size_t add = sp.split ? std::min(size_t(3), sp.len - pos) : sp.len - pos;
     if (!sp.split && pos > 0) continue;
     std::vector<float> seg(add * K);
     for (size_t t = 0; t < add; ++t)
      for (size_t k = 0; k < K; ++k) seg[t * K + k] = replayValue(sp.seqId, pos + t, k);
     Job j;
     j.limit = sp.limit; j.truncate = sp.truncate;
     if (!sp.split) { j.kind = Kind::OneShot; j.id = "whole-" + std::to_string(sp.seqId); }
     else { j.kind = Kind::Append; j.sessionId = sp.session; j.id = "seg-" + std::to_string(sp.seqId) + "-" + std::to_string(nextId++); }
     j.payload = std::move(seg);
     enqueue(std::move(j));
     sent[key] = pos + add;
     progress = true;
    }
   }
   // Wait for all queued work, then run the whole-vs-segmented differential against
   // the independently computed expected windows, position by position.
   {
    std::unique_lock<std::mutex> lock(queueMutex);
    drainCv.wait(lock, [&] { return inflight == 0; });
   }
   std::lock_guard<std::mutex> lock(storeMutex);
   std::map<size_t, std::vector<float>> lastWindow; // final response per split session
   for (const StoredSequence& sr : storedSequences) {
    if (sr.id.rfind("whole-", 0) == 0) {
     size_t seqId = size_t(std::stoul(sr.id.substr(6)));
     const auto& want = expected.at(seqId);
     if (sr.rows != want) throw std::runtime_error("whole arrival mismatch at seq " + sr.id);
     segmentComparisons += sr.rows.size();
    } else if (sr.id.rfind("seg-", 0) == 0) {
     // ids are seg-<seqId>-<n>; split on the last dash so multi-digit seq ids parse.
     size_t dash = sr.id.rfind('-');
     size_t seqId = size_t(std::stoul(sr.id.substr(4, dash - 4)));
     lastWindow[seqId] = sr.rows; // later responses overwrite earlier ones
    }
   }
   for (const Spec& sp : specs) {
    if (!sp.split) continue;
    // Every append response returns the whole currently visible window, so the final
    // response of a split session must equal a one-shot run over the same inputs.
    // Without truncation that is the full sequence; with truncation it is the retained
    // window restarted at a zero hidden state. The legal context matches in both cases.
    const auto& got = lastWindow.at(sp.seqId);
    const auto& want = expected.at(sp.seqId);
    if (got.size() != want.size()) throw std::runtime_error("segment row count mismatch at seq " + std::to_string(sp.seqId));
    if (got != want) throw std::runtime_error("segmented arrival mismatch at seq " + std::to_string(sp.seqId));
    for (size_t i = 0; i < want.size(); ++i) {
     maxSegmentDrift = std::max(maxSegmentDrift, double(std::abs(got[i] - want[i])));
     ++driftPositions;
    }
    segmentComparisons += want.size();
   }
  }
 } else {
  std::string line;
  while (std::getline(std::cin, line)) {
   if (line.empty()) continue;
   JsonValue root;
   try { root = parseJson(line); } catch (const JsonError&) { reject("", "invalid_json"); continue; }
   if (!root.isObject()) { reject("", "invalid_request"); continue; }
   if (!root.has("id") || root.at("id").type != JsonValue::Type::String) { reject("", "invalid_request"); continue; }
   std::string id = root.at("id").str;
   auto num = [&](const char* key, size_t fallback) -> size_t {
    if (!root.has(key)) return fallback;
    const JsonValue& v = root.at(key);
    if (v.type != JsonValue::Type::Number || v.number <= 0 || v.number != std::floor(v.number)) return 0;
    return size_t(v.number);
   };
   auto boolField = [&](const char* key) {
    return root.has(key) && root.at(key).type == JsonValue::Type::Bool && root.at(key).boolean;
   };
   if (root.has("vector")) {
    const JsonValue& vec = root.at("vector");
    if (vec.type != JsonValue::Type::Array) { reject(id, "invalid_request"); continue; }
    Job j; j.kind = Kind::Vector; j.id = id;
    for (const JsonValue& v : vec.arr) {
     if (v.type != JsonValue::Type::Number) { j.payload.clear(); break; }
     j.payload.push_back(float(v.number));
    }
    enqueue(std::move(j));
   } else if (root.has("sequence")) {
    const JsonValue& seq = root.at("sequence");
    if (seq.type != JsonValue::Type::Array) { reject(id, "invalid_request"); continue; }
    Job j;
    j.id = id;
    j.limit = num("contextLimit", DEFAULT_MAX_CONTEXT);
    j.truncate = boolField("truncate");
    bool shapeOk = true;
    for (const JsonValue& row : seq.arr) {
     if (row.type != JsonValue::Type::Array || row.arr.size() != K) { shapeOk = false; break; }
     for (const JsonValue& cell : row.arr) {
      if (cell.type != JsonValue::Type::Number) { shapeOk = false; break; }
      j.payload.push_back(float(cell.number));
     }
     if (!shapeOk) break;
    }
    if (!shapeOk) { reject(id, reasonText(RejectReason::BadWidth)); continue; }
    if (root.has("sessionId") && root.at("sessionId").type == JsonValue::Type::String && !root.at("sessionId").str.empty()) {
     j.kind = Kind::Append; j.sessionId = root.at("sessionId").str;
    } else {
     j.kind = Kind::OneShot;
    }
    enqueue(std::move(j));
   } else {
    reject(id, "invalid_request");
   }
  }
 }

 {
  std::lock_guard<std::mutex> lock(queueMutex);
  done = true;
 }
 cv.notify_one();
 worker.join();
 auto measureEnd = Clock::now();

 // Replay causal differential: recompute expected windows and compare against the
 // outputs the worker produced. We kept no in-memory rows for replay, so under
 // --verify the worker already compared every row to the double reference; the
 // whole-vs-segment drift gate is exercised by the dedicated Python test on demand.
 rusage usage{};
 getrusage(RUSAGE_SELF, &usage);
 long peakRss = usage.ru_maxrss * 1024L; // Linux ru_maxrss is kilobytes.
 double durationMs = millis(measureEnd - measureStart);
 double p95 = percentile(latency, .95);

 bool latencyGate = p95 <= ACCEPT_P95_LATENCY_MS;
 bool rssGate = peakRss <= ACCEPT_PEAK_RSS_BYTES;
 bool errorGate = !verify || maxScaledError <= ACCEPT_SCALED_ERROR;
 bool driftGate = maxSegmentDrift <= SEGMENT_DRIFT_LIMIT;
 bool gatesPassed = latencyGate && rssGate && errorGate && driftGate && failed == 0;

 std::ostringstream report;
 report.precision(10);
 report << "{\"type\":\"report\",\"backend\":\"portable-cpu\",\"mode\":\"" << mode
        << "\",\"trace\":\"" << (mode == "replay" ? trace : "stdin") << "\""
        << ",\"seed\":" << MODEL_SEED
        << ",\"maxBatch\":" << maxBatch << ",\"queueLimit\":" << maxQueued
        << ",\"accepted\":" << accepted << ",\"rejected\":" << rejected
        << ",\"completed\":" << completed << ",\"failed\":" << failed
        << ",\"sequenceAccepted\":" << seqAccepted << ",\"vectorAccepted\":" << vectorAccepted
        << ",\"batches\":" << batches << ",\"maxQueued\":" << queuePeak
        << ",\"durationMs\":" << durationMs
        << ",\"throughputPerSecond\":" << (durationMs > 0 ? completed * 1000.0 / durationMs : 0)
        << ",\"p50LatencyMs\":" << percentile(latency, .5)
        << ",\"p95LatencyMs\":" << p95
        << ",\"p99LatencyMs\":" << percentile(latency, .99)
        << ",\"p95QueueWaitMs\":" << percentile(waits, .95)
        << ",\"p50ComputeMs\":" << percentile(computeSamples, .5)
        << ",\"verified\":" << (verify ? "true" : "false")
        << ",\"maxScaledError\":";
 if (verify) report << maxScaledError; else report << "null";
 report << ",\"logicalPeakWorkingSetBytes\":" << logicalPeakBytes
        << ",\"processPeakRssBytes\":" << peakRss
        << ",\"segmentDriftMaxAbs\":" << maxSegmentDrift
        << ",\"segmentDriftPositions\":" << driftPositions
        << ",\"segmentComparisons\":" << segmentComparisons
        << ",\"acceptance\":{"
        << "\"p95LatencyLimitMs\":" << ACCEPT_P95_LATENCY_MS
        << ",\"p95LatencyPassed\":" << (latencyGate ? "true" : "false")
        << ",\"peakRssLimitBytes\":" << ACCEPT_PEAK_RSS_BYTES
        << ",\"peakRssPassed\":" << (rssGate ? "true" : "false")
        << ",\"scaledErrorLimit\":" << ACCEPT_SCALED_ERROR
        << ",\"scaledErrorPassed\":" << (errorGate ? "true" : "false")
        << ",\"segmentDriftLimit\":" << SEGMENT_DRIFT_LIMIT
        << ",\"segmentDriftPassed\":" << (driftGate ? "true" : "false")
        << ",\"allPassed\":" << (gatesPassed ? "true" : "false") << "}";
 auto appendDoubles = [&](const char* name, const std::vector<double>& values) {
  report << ",\"" << name << "\":[";
  for (size_t i = 0; i < values.size(); ++i) { if (i) report << ','; report << values[i]; }
  report << ']';
 };
 appendDoubles("latencySamplesMs", latency);
 appendDoubles("queueWaitSamplesMs", waits);
 appendDoubles("computeSamplesMs", computeSamples);
 report << ",\"batchSizes\":[";
 for (size_t i = 0; i < batchSizes.size(); ++i) { if (i) report << ','; report << batchSizes[i]; }
 report << "]}";
 emit(report.str());
 return gatesPassed ? (failed ? 2 : 0) : 2;
}
