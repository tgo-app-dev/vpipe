#include "pipeline/pipeline-runtime.h"
#include "common/graph.h"
#include "common/memory-owner.h"
#include "common/thread-pool.h"
#include "common/vertex.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "pipeline/clock-domain.h"
#include "pipeline/edge-reader.h"
#include "pipeline/feedback-rx-stage.h"
#include "pipeline/feedback-tx-stage.h"
#include "pipeline/oport-buffer.h"
#include "pipeline/pipeline.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/memory-plan.h"
#include "pipeline/resource-claim-delivery.h"
#include "pipeline/resource-plan.h"
#include "pipeline/runtime-context.h"
#include "pipeline/stage.h"
#include "stages/call-stage.h"
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

using namespace std;

namespace vpipe {

// Pipeline-wide barrier between initialize() and process(). Every
// stage driver calls arrive() exactly once after its initialize()
// returns (success or exception) and then co_awaits wait(); no
// driver proceeds to the process() loop until all N stages have
// arrived. The wait is coroutine-friendly: a driver that has to
// block frees its worker thread by suspending; the last arrive()
// re-schedules every parked driver via the session ThreadPool so the
// barrier never deadlocks the pool even when N exceeds worker count.
class InitBarrier {
public:
  // `on_open` runs once, on whichever thread completes the barrier,
  // before the parked drivers are re-scheduled. It is the "the graph has
  // settled" hook: every initialize() has returned, so every model this
  // run will load has loaded.
  InitBarrier(unsigned expected, ThreadPool* pool,
              std::function<void()> on_open = {})
    : _expected(expected)
    , _pool(pool)
    , _on_open(std::move(on_open))
  {}

  // Signal that one stage's initialize() has returned. When the last
  // stage arrives, every parked waiter is re-scheduled on the pool.
  void arrive()
  {
    std::vector<std::coroutine_handle<>> wake;
    bool opened = false;
    {
      std::lock_guard<std::mutex> lk(_mu);
      ++_arrived;
      if (_arrived >= _expected && !_open) {
        _open = true;
        wake.swap(_waiters);
        opened = true;
      }
    }
    // Outside the lock: the hook takes other locks (the model manager's)
    // and must not do so while holding this one.
    if (opened && _on_open) { _on_open(); }
    for (auto h : wake) {
      _pool->schedule(h);
    }
  }

  struct Awaiter {
    InitBarrier* barrier;

    bool await_ready() const noexcept
    {
      std::lock_guard<std::mutex> lk(barrier->_mu);
      return barrier->_open;
    }

    bool await_suspend(std::coroutine_handle<> h)
    {
      std::lock_guard<std::mutex> lk(barrier->_mu);
      if (barrier->_open) {
        return false;
      }
      barrier->_waiters.push_back(h);
      return true;
    }

    void await_resume() const noexcept {}
  };

  Awaiter wait() noexcept { return Awaiter{this}; }

private:
  std::mutex                            _mu;
  std::vector<std::coroutine_handle<>>  _waiters;
  unsigned                              _arrived  = 0;
  unsigned                              _expected = 0;
  bool                                  _open     = false;
  ThreadPool*                           _pool     = nullptr;
  std::function<void()>                 _on_open;
};

PipelineRuntime::PipelineRuntime(Pipeline*                 pipeline,
                                 const SessionContextIntf* session)
  : SessionMember(session)
  , _pipeline(pipeline)
{
}

void
PipelineRuntime::close_plan()
{
  std::lock_guard<std::mutex> lk(_plan_mu);
  _plan_live = false;
}

void
PipelineRuntime::revise(const Stage* stage, const StageMemory& m)
{
  std::lock_guard<std::mutex> lk(_plan_mu);
  // Clearing the sink at stop closes the door, but a revision already in
  // flight can be past it -- the stage read a non-null sink and has not
  // called through yet. This is the second half of that: after the plan
  // is closed a late arrival is dropped rather than recomputing against
  // a graph that is no longer running.
  if (stage == nullptr) { return; }
  if (!_plan_live) {
    session()->log_debug(fmt(
        "memory-plan: revision from '{}' arrived after the plan closed; "
        "dropped", stage->id()));
    return;
  }
  for (std::size_t i = 0; i < _plan_stages.size(); ++i) {
    if (_plan_stages[i] != stage) { continue; }
    if (i >= _plan_mem.size()) { return; }
    _plan_mem[i] = m;
    // Vertex::id() returns BY VALUE; binding it to the reference
    // parameter keeps it alive for the call without a .c_str() on a
    // temporary, which is correct here but reads like a bug.
    replan_locked_(stage->id());
    return;
  }
  // SAID, never dropped quietly. A revision that reaches nothing is a
  // stage correcting a figure the plan will keep reporting wrong, and
  // the symptom -- a plan that stays at its declared guess -- looks
  // exactly like a stage that had nothing to correct.
  session()->log_debug(fmt(
      "memory-plan: revision from '{}' names no stage in this plan; "
      "dropped", stage->id()));
}

void
PipelineRuntime::replan_locked_(const std::string& why)
{
  const std::size_t was_floor = _plan.peak_floor;
  const std::size_t was_preload = _plan.peak_preload;
  const bool first = _plan.steps.empty();
  _plan = compute_memory_plan(_plan_stages, _plan_edges, _plan_mem);

  // Reported when the PEAK moves, not on every revision. A graph whose
  // stages each correct themselves once would otherwise produce a line
  // per stage saying nothing changed, and the number worth watching is
  // the one the box has to survive.
  //
  // Compared in MEGABYTES, which is the hysteresis: the figures are
  // reported in megabytes, so a revision that does not move the printed
  // number has nothing to say.
  if (!first && (_plan.peak_floor >> 20) == (was_floor >> 20) &&
      (_plan.peak_preload >> 20) == (was_preload >> 20)) {
    return;
  }
  std::ostringstream by;
  for (const MemoryPlanStep& st : _plan.steps) {
    if (st.at_floor == 0 && st.at_preload == 0) { continue; }
    if (by.tellp() > 0) { by << ", "; }
    by << st.stage_id << ' ' << (st.at_floor >> 20) << " MB";
  }
  session()->info(fmt(
      "memory-plan ({}): peak {} MB at '{}' streaming, {} MB at '{}' "
      "preloaded, over {} stages in running order{} ({})",
      why, _plan.peak_floor >> 20, _plan.tightest_floor,
      _plan.peak_preload >> 20, _plan.tightest_preload, _plan.steps.size(),
      _plan.ordered ? "" : " -- NOT ordered, the graph has a cycle, so this "
                           "is declaration order and not a bound",
      by.str()));
}

PipelineRuntime::~PipelineRuntime()
{
  if (_running.load(memory_order_acquire)) {
    try {
      stop();
    } catch (...) {
      // Best effort: a destructor must not propagate.
    }
  }
  // Member destruction order (reverse declaration): _drivers
  // destructs first, calling .destroy() on each handle. Drivers are
  // at final_suspend by now, so the framework just frees the frame.
}

namespace {

// Driver coroutine. One per Stage. Drives the full
// initialize/process/drain lifecycle: initialize() once after
// everything is wired; a pipeline-wide barrier that holds every
// driver until all N stages have returned from initialize();
// process() in a loop until the runtime stops or the stage signals
// done; drain() once before output edges are closed. On exit the
// driver closes outputs (so downstream sees EOS) and signals
// completion via the supplied counter / mutex / cv.
Job
stage_driver_(Stage*                    stage,
              RuntimeContext*           ctx,
              InitBarrier*              init_barrier,
              std::atomic<unsigned>*    completed,
              std::mutex*               done_mu,
              std::condition_variable*  done_cv);

// ---------------------------------------------------------------------
// Inlining pre-phase: flatten the root pipeline by recursively
// replacing every CallStage with the body of the called sub-graph.
// Produces a flat list of *real* stages plus an upstream rewrite map
// the edge-build phase uses to "look through" erased phantom
// vertices (call-stages and the called graphs' iport/oport
// carriers).
// ---------------------------------------------------------------------

struct Endpoint {
  Vertex*  v = nullptr;
  unsigned p = 0;
  bool operator==(const Endpoint& o) const noexcept
  { return v == o.v && p == o.p; }
};

struct EndpointHash {
  size_t operator()(const Endpoint& e) const noexcept
  {
    size_t h = std::hash<Vertex*>{}(e.v);
    h ^= std::hash<unsigned>{}(e.p) +
         0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};

struct FlattenCtx {
  // Output: real stages that will run, in flatten-order.
  vector<Stage*> flat;

  // Upstream rewrite: map raw {phantom_vertex, oport_on_phantom}
  // to a closer-to-real {vertex, oport}. Resolution chases until
  // the source is no longer a key; the result is a real stage in
  // `flat` (validated at edge-build time).
  unordered_map<Endpoint, Endpoint, EndpointHash> src_rewrite;

  // Vertices erased during flatten: call-stages and iport/oport
  // carriers from every inlined graph. They never appear in
  // `flat`, never have a driver, never have an EdgeBuffer.
  unordered_set<Vertex*> erased;

  // Cycle detection (recursive call graph).
  unordered_set<const Graph*> in_progress;
  // Duplicate-call detection (each pipeline may be inlined at
  // most once per launch).
  unordered_set<const Graph*> already_inlined;
};

// Resolve a (vertex, oport) pair through the rewrite chain to its
// real producer. Iterates until no more rewrite applies; in a
// well-formed flatten the loop terminates in O(call-nesting depth).
Endpoint
resolve_src_(Endpoint e,
             const unordered_map<Endpoint, Endpoint, EndpointHash>&
                 rewrite)
{
  while (true) {
    auto it = rewrite.find(e);
    if (it == rewrite.end()) {
      return e;
    }
    e = it->second;
  }
}

bool
is_carrier_(const Graph& g, Vertex* v)
{
  for (const InEdge& e : g.iports()) {
    if (e.v == v) return true;
  }
  for (const OutEdge& e : g.oports()) {
    if (e.v == v) return true;
  }
  return false;
}

// Walk `g`, recursing into every call-stage's referenced sub-graph
// in turn. Populates `fx.flat`, `fx.src_rewrite`, `fx.erased`. On
// any error, emits one warn and returns false.
//
// `g` is taken non-const because we iterate with the non-const
// vertex iterator (the const iterator yields `const Vertex*` and
// our flat list and rewrite map both want plain `Vertex*`). We
// don't mutate the graph itself.
bool
flatten_(Graph*                    g,
         FlattenCtx&               fx,
         const SessionContextIntf* session)
{
  if (fx.in_progress.count(g)) {
    session->warn(fmt(
        "PipelineRuntime: pipeline '{}' calls itself (transitive "
        "or direct); refusing to launch", g->id()));
    return false;
  }
  if (fx.already_inlined.count(g)) {
    session->warn(fmt(
        "PipelineRuntime: pipeline '{}' is referenced by more "
        "than one call-stage; the first-cut inliner allows each "
        "callee to be inlined at most once per launch",
        g->id()));
    return false;
  }
  fx.in_progress.insert(g);
  fx.already_inlined.insert(g);

  // Carriers vanish from the flat graph -- they're pure markers
  // for the graph's external port boundary.
  for (const InEdge& e : g->iports()) {
    fx.erased.insert(e.v);
  }
  for (const OutEdge& e : g->oports()) {
    fx.erased.insert(e.v);
  }

  for (auto it = g->begin(); it != g->end(); ++it) {
    Vertex* v = *it;
    if (is_carrier_(*g, v)) {
      continue;
    }

    auto* cs = dynamic_cast<CallStage*>(v);
    if (!cs) {
      auto* s = dynamic_cast<Stage*>(v);
      if (!s) {
        session->warn(fmt(
            "PipelineRuntime: pipeline '{}' has non-Stage vertex; "
            "skipped", g->id()));
        continue;
      }
      fx.flat.push_back(s);
      continue;
    }

    // Resolve the called pipeline by lexical scope.
    const Graph* callee =
        lexical_lookup_pipeline(g, cs->called_pipeline_id());
    if (!callee) {
      session->warn(fmt(
          "PipelineRuntime: call-stage '{}' references unknown "
          "pipeline '{}' (no enclosing scope provides it)",
          cs->id(), cs->called_pipeline_id()));
      return false;
    }
    if (cs->num_iports() != callee->num_iports()) {
      session->warn(fmt(
          "PipelineRuntime: call-stage '{}' has {} iport(s) but "
          "callee '{}' declares {} iport(s)",
          cs->id(), cs->num_iports(),
          callee->id(), callee->num_iports()));
      return false;
    }
    if (cs->num_oports() != callee->num_oports()) {
      session->warn(fmt(
          "PipelineRuntime: call-stage '{}' has {} oport(s) but "
          "callee '{}' declares {} oport(s)",
          cs->id(), cs->num_oports(),
          callee->id(), callee->num_oports()));
      return false;
    }

    fx.erased.insert(cs);

    // Wire CallStage iports -> callee iports.
    // CS.iport[i] has InEdge{U, up} (the external upstream).
    // callee.iport[i] is InEdge{Cin, cp}: every internal stage
    // that reads {Cin, cp} now should read {U, up} instead.
    for (unsigned i = 0; i < cs->num_iports(); ++i) {
      const InEdge& cs_iport  = cs->iport_edges()[i];
      const InEdge& cee_iport = callee->iports()[i];
      if (!cs_iport.v) {
        session->warn(fmt(
            "PipelineRuntime: call-stage '{}' iport {} is unwired",
            cs->id(), i));
        return false;
      }
      fx.src_rewrite[Endpoint{cee_iport.v, cee_iport.p}] =
          Endpoint{cs_iport.v, cs_iport.p};
    }

    // Wire callee oports -> CallStage downstream.
    // callee.oport[j] is OutEdge{Cout, cq}: Cout's iport[cq] is
    // wired back to the real internal producer (P, pp). Anyone
    // reading {CS, j} externally should now read {P, pp}.
    for (unsigned j = 0; j < cs->num_oports(); ++j) {
      const OutEdge& cee_oport = callee->oports()[j];
      Vertex* cout = cee_oport.v;
      unsigned cq  = cee_oport.p;
      if (!cout || cq >= cout->num_iports()) {
        session->warn(fmt(
            "PipelineRuntime: callee '{}' oport[{}] carrier is "
            "malformed (carrier null or iport index out of range)",
            callee->id(), j));
        return false;
      }
      const InEdge& prod = cout->iport_edges()[cq];
      if (!prod.v) {
        session->warn(fmt(
            "PipelineRuntime: callee '{}' oport[{}] carrier "
            "iport[{}] has no internal producer wired",
            callee->id(), j, cq));
        return false;
      }
      fx.src_rewrite[Endpoint{cs, j}] =
          Endpoint{prod.v, prod.p};
    }

    // The const-cast is safe: `callee` is owned by some live
    // Graph in our session and was always non-const at insertion
    // time. lexical_lookup_pipeline is const-qualified so it can
    // be reused on read-only paths, but here we need a non-const
    // pointer to iterate via the non-const vertex iterator.
    if (!flatten_(const_cast<Graph*>(callee), fx, session)) {
      return false;
    }
  }

  fx.in_progress.erase(g);
  return true;
}

}

bool
PipelineRuntime::launch()
{
  // The whole build is guarded: every malformed-graph fault below reports by
  // throwing (payload type / tag mismatch, a missing oport buffer, ...), and
  // an uncaught one would call std::terminate and kill the host process --
  // for the web-ui, the operator's entire session. Nothing has been scheduled
  // when these fire (the checks all precede Phase 4), and the caller drops
  // the runtime on false, so returning is a clean unwind.
  try {
    return launch_();
  } catch (const std::exception& e) {
    session()->warn(fmt(
      "PipelineRuntime: cannot launch '{}': {}", _pipeline->id(), e.what()));
    return false;
  } catch (...) {
    session()->warn(fmt(
      "PipelineRuntime: cannot launch '{}': unknown error",
      _pipeline->id()));
    return false;
  }
}

bool
PipelineRuntime::launch_()
{
  if (_launched) {
    session()->warn(fmt(
      "PipelineRuntime: launch() called twice on '{}'; ignored",
      _pipeline->id()));
    return false;
  }
  _launched = true;

  // Phase 0: flatten. Inline every CallStage's body in-place and
  // collect the upstream rewrites we need to skip past phantoms.
  FlattenCtx fx;
  if (!flatten_(_pipeline, fx, session())) {
    return false;
  }
  vector<Stage*>&        stages = fx.flat;
  unordered_set<Vertex*> stage_set(stages.begin(), stages.end());
  if (stages.empty()) {
    session()->warn(fmt(
      "PipelineRuntime: pipeline '{}' has no stages",
      _pipeline->id()));
    return false;
  }

  // Resolve every real-stage iport to its (real_src, real_src_p).
  // The result feeds clock-domain analysis, edge-buffer build, and
  // the per-stage in_bufs construction. Each (resolved) entry must
  // land on a stage that's actually in `stages` -- otherwise the
  // graph is malformed (e.g. an iport reads from a carrier that
  // wasn't filled by any inlined call-stage).
  using EdgeKey = tuple<Vertex*, unsigned, Vertex*, unsigned>;
  vector<vector<Endpoint>> iport_src; // [stage_idx][iport] = real src
  iport_src.resize(stages.size());
  vector<LogicalEdge> logical_edges;
  for (size_t si = 0; si < stages.size(); ++si) {
    Stage* s = stages[si];
    iport_src[si].resize(s->num_iports());
    for (unsigned i = 0; i < s->num_iports(); ++i) {
      const InEdge& raw = s->iport_edges()[i];
      if (!raw.v) {
        // A DISCONNECTED (optional) iport: no producer. Keep the
        // positional slot -- it gets a null-parent EdgeReader below
        // (permanent EOS) -- but contribute no clock-domain edge.
        iport_src[si][i] = Endpoint{nullptr, 0};
        continue;
      }
      Endpoint src = resolve_src_({raw.v, raw.p}, fx.src_rewrite);
      if (stage_set.find(src.v) == stage_set.end()) {
        session()->warn(fmt(
          "PipelineRuntime: stage '{}' iport {} cannot resolve to a "
          "real producer (resolved upstream is not in the flat "
          "stage list -- usually a malformed call-stage / carrier "
          "graph)", s->id(), i));
        return false;
      }
      iport_src[si][i] = src;
      auto* src_stage = dynamic_cast<Stage*>(src.v);
      if (src_stage) {
        logical_edges.push_back(
            LogicalEdge{src_stage, src.p, s, i});
      }
    }
  }

  // Also include any oport-side fanout edges that aren't already
  // covered by the iport-side resolution above. Symmetric edges
  // (producer's fanout matched by consumer's iport) appear once
  // either way; asymmetric fanouts (e.g. a directly-attached
  // fanout that the consumer doesn't list as an upstream, used in
  // some clock-domain cycle tests) only appear on the oport side.
  // Including them here keeps clock-domain analysis seeing the
  // full topology even though edge_idx is iport-driven.
  {
    set<tuple<Stage*, unsigned, Stage*, unsigned>> seen;
    for (const LogicalEdge& e : logical_edges) {
      seen.insert({e.src, e.src_oport, e.dst, e.dst_iport});
    }
    for (Stage* s : stages) {
      for (unsigned p = 0; p < s->num_oports(); ++p) {
        for (const OutEdge& oe : s->oport_edges(p)) {
          auto* dst = dynamic_cast<Stage*>(oe.v);
          if (!dst) {
            continue;
          }
          if (stage_set.find(dst) == stage_set.end()) {
            continue;
          }
          auto key = make_tuple(s, p, dst, oe.p);
          if (seen.insert(key).second) {
            logical_edges.push_back(LogicalEdge{s, p, dst, oe.p});
          }
        }
      }
    }
  }


  // Phase 2a: allocate one OportBuffer per (producer, oport). Every
  // oport gets one, even if it has no consumers wired up -- a stage's
  // close_outputs() still needs something to call close() on for an
  // unwired oport, and producers can write opportunistically (the
  // buffer drops on the floor with no cursors attached).
  map<pair<Vertex*, unsigned>, OportBuffer*> oport_idx;
  for (Stage* s : stages) {
    for (unsigned p = 0; p < s->num_oports(); ++p) {
      const auto& pol = s->oport_policy(p);
      auto buf = make_unique<OportBuffer>(session(), pol);
      oport_idx[{s, p}] = buf.get();
      _oport_bufs.push_back(std::move(buf));
    }
  }

  // Phase 2b: allocate one EdgeReader per consumer iport, attaching
  // a fresh cursor to the producer's OportBuffer. iport_src reflects
  // the inlined graph so we never wire to a phantom vertex.
  map<EdgeKey, EdgeReader*> reader_idx;
  for (size_t si = 0; si < stages.size(); ++si) {
    Stage* s = stages[si];
    for (unsigned i = 0; i < s->num_iports(); ++i) {
      Endpoint src = iport_src[si][i];
      // Disconnected (optional) iport: no producer buffer. Give it a
      // null-parent EdgeReader that reads as permanent EOS, and index
      // it under the same {nullptr,0,s,i} key phase 3 rebuilds.
      if (!src.v) {
        auto reader = make_unique<EdgeReader>(nullptr, 0);
        reader_idx[{nullptr, 0, s, i}] = reader.get();
        _readers.push_back(std::move(reader));
        _edge_labels.push_back(EdgeBufferStat{
            std::string("(unwired)"), 0, s->id(), i,
            /*backlog=*/0, /*capacity=*/0, /*dropped=*/0,
            /*closed=*/true});
        continue;
      }
      // Type-compatibility check: producer's oport_payload_type vs
      // consumer's iport_payload_type. If both declare a type they
      // must match. Untyped (nullptr) on either side is permitted
      // (legacy / test stages, untyped passthrough).
      Stage* prod = dynamic_cast<Stage*>(src.v);
      if (prod) {
        const std::type_info* pt =
            prod->oport_payload_type(src.p);
        const std::type_info* ct = s->iport_payload_type(i);
        // Compare by mangled name, not type_info identity: a plugin
        // .dylib defines its own typeid objects, so `*pt != *ct` (value
        // compare) can misfire across images. The fast pointer check
        // short-circuits the common in-image case; the name() strcmp is
        // the cross-image fallback the project's tests already use.
        if (pt && ct && pt != ct
            && std::strcmp(pt->name(), ct->name()) != 0) {
          throw std::runtime_error(
              "PipelineRuntime: payload type mismatch on edge "
              + prod->id() + "[" + std::to_string(src.p) + "] -> "
              + s->id() + "[" + std::to_string(i) + "]: producer "
              + pt->name() + " vs consumer " + ct->name());
        }
        // Deeper check: payload TAGS (a finer constraint on top of the
        // beat type; OR semantics). Untagged on either side is permitted.
        const std::string_view ptg = prod->oport_payload_tags(src.p);
        const std::string_view ctg = s->iport_payload_tags(i);
        if (!port_tags_compatible(ptg, ctg)) {
          throw std::runtime_error(
              "PipelineRuntime: payload tag mismatch on edge "
              + prod->id() + "[" + std::to_string(src.p) + "] -> "
              + s->id() + "[" + std::to_string(i) + "]: producer tags {"
              + std::string(ptg) + "} vs consumer tags {"
              + std::string(ctg) + "}");
        }
      }
      OportBuffer* obuf = oport_idx.at({src.v, src.p});
      unsigned cur_idx  = obuf->attach_cursor();
      auto reader = make_unique<EdgeReader>(obuf, cur_idx);
      reader_idx[{src.v, src.p, s, i}] = reader.get();
      _readers.push_back(std::move(reader));
      // Label this edge (parallel to _readers) for edge_buffer_stats().
      _edge_labels.push_back(EdgeBufferStat{
          prod ? prod->id() : std::string("?"), src.p, s->id(), i,
          /*backlog=*/0, /*capacity=*/0, /*dropped=*/0, /*closed=*/false});
    }
  }

  // Phase 3: build per-stage RuntimeContext. in_readers come from
  // reader_idx (one cursor per iport); out_bufs come from oport_idx
  // (one shared buffer per oport).
  _contexts.reserve(stages.size());
  for (size_t si = 0; si < stages.size(); ++si) {
    Stage* s = stages[si];

    vector<EdgeReader*> in_readers;
    in_readers.reserve(s->num_iports());
    for (unsigned i = 0; i < s->num_iports(); ++i) {
      Endpoint src = iport_src[si][i];
      EdgeKey key{src.v, src.p, s, i};
      in_readers.push_back(reader_idx.at(key));
    }

    vector<OportBuffer*> out_bufs;
    out_bufs.reserve(s->num_oports());
    for (unsigned p = 0; p < s->num_oports(); ++p) {
      out_bufs.push_back(oport_idx.at({s, p}));
    }

    _contexts.push_back(make_unique<RuntimeContext>(
      std::move(in_readers), std::move(out_bufs), &_stop));
  }

  // Phase 3.5: every stage's REQUIRED services must exist.
  //
  // Checked here, before the resource plan and before any driver, so a
  // graph that cannot possibly run is refused while nothing has been
  // acquired -- rather than each stage discovering a null pointer part
  // way through its own initialize(), by which point the launch has
  // committed and the failure reads as whatever that stage did next.
  //
  // The runtime resolves these by id and never names a service type:
  // find_service is a string lookup, so adding a service does not reach
  // this file. See Stage::declare_services.
  {
    SessionServicesIntf* svc =
      session() ? session()->services() : nullptr;
    bool missing = false;
    for (Stage* s : stages) {
      for (const ServiceReq& r : s->declare_services()) {
        if (!r.required || r.id.empty()) { continue; }
        if (svc != nullptr && svc->find_service(r.id) != nullptr) {
          continue;
        }
        session()->warn(fmt(
            "PipelineRuntime: {} stage '{}' requires service '{}', which "
            "this session does not provide; refusing to launch",
            _pipeline->id(), s->id(), r.id));
        missing = true;
      }
    }
    if (missing) { return false; }
  }

  // Phase 3.6: constant folding.
  //
  // A source whose beat is fixed by configuration is knowable before
  // anything runs, so its consumers can have it before they are asked
  // what they intend to acquire. Without this, a graph that names its
  // model once in a `model-select` source leaves every model-holding
  // stage with an empty hf_dir at declare_resources() time, and the
  // planning phase below plans nothing at all -- see
  // Stage::constant_output for the full argument.
  //
  // Ordering: strictly before Phase 4, because the whole point is that
  // declare_resources() has already seen these.
  //
  // Iterated to a fixpoint rather than done in one sweep, so a stage
  // that becomes constant only AFTER receiving a constant propagates
  // too. `applied` keys each delivery by edge, which both makes
  // apply_constant fire at most once per iport and bounds the loop:
  // every pass either delivers something new or is the last. Cycles
  // need no special case -- a stage on a feedback edge cannot answer
  // constant_output, so the constant subgraph is acyclic by
  // construction -- but the pass count is bounded by the edge count
  // regardless, so a stage that wrongly reports a varying output
  // cannot spin here.
  {
    set<pair<Stage*, unsigned>> applied;
    size_t                      folded = 0;
    for (bool progress = true; progress;) {
      progress = false;
      for (size_t si = 0; si < stages.size(); ++si) {
        Stage* s = stages[si];
        for (unsigned i = 0; i < s->num_iports(); ++i) {
          if (applied.count({s, i}) != 0) { continue; }
          Endpoint src = iport_src[si][i];
          if (!src.v) { continue; }          // unwired optional iport
          Stage* prod = dynamic_cast<Stage*>(src.v);
          if (prod == nullptr) { continue; }
          std::optional<FlexData> k = prod->constant_output(src.p);
          if (!k) { continue; }
          s->apply_constant(i, *k);
          applied.insert({s, i});
          ++folded;
          progress = true;
        }
      }
    }
    if (folded > 0) {
      session()->log_debug(fmt(
          "constant-fold: delivered {} constant beat(s) to consumers "
          "before planning", folded));
    }
  }

  // Phase 3.7: clock-domain analysis, then feedback-pair validation.
  // Observational + validation: log the partitioning at info level so
  // users can see how their graph was carved into clock domains, and
  // reject the launch if any single domain contains a directed cycle
  // (those need a {drain, feed} stage pair, which is future work). The
  // explicit edge list is the post-inlining logical topology -- using it
  // (instead of raw oport_edges()) keeps the analysis correct when
  // call-stages have been erased.
  //
  // AFTER CONSTANT FOLDING, and that ordering is load-bearing. A stage
  // may report a clock group that depends on what it is configured to
  // do -- vae-decode's frame oport is a rate change for a VIDEO
  // checkpoint and one-to-one for an IMAGE one -- and for the graphs
  // that matter the checkpoint arrives as a model-select constant, not
  // in the stage's own config. Asked before Phase 3.6, every such stage
  // has to answer from an empty configuration and the analysis is of a
  // graph nobody is going to run.
  //
  // Still BEFORE Phase 4: both checks below refuse the launch, and
  // refusing after begin_plan would leave a planner bracketed open.
  ClockDomainAssignment cd = compute_clock_domains(stages, logical_edges);
  {
    ostringstream summary;
    summary << "PipelineRuntime: pipeline '" << _pipeline->id()
            << "' has " << cd.num_domains << " clock domain"
            << (cd.num_domains == 1 ? "" : "s");
    for (unsigned d = 0; d < cd.num_domains; ++d) {
      summary << "; domain " << d << " = {";
      bool first = true;
      for (Stage* s : cd.stages_in_domain[d]) {
        if (!first) summary << ", ";
        summary << s->id();
        first = false;
      }
      summary << "}";
    }
    if (!cd.crossers.empty()) {
      summary << "; crossers = {";
      bool first = true;
      for (Stage* s : cd.crossers) {
        if (!first) summary << ", ";
        summary << s->id();
        first = false;
      }
      summary << "}";
    }
    string s = summary.str();
    session()->info(fmt("{}", s));
  }
  if (cd.intra_domain_cycle) {
    session()->warn(fmt(
      "PipelineRuntime: pipeline '{}' has a directed cycle within a "
      "single clock domain (first stage on cycle: '{}'); intra-domain "
      "feedback requires a {{drain, feed}} stage pair, which is not "
      "yet supported. Refusing to launch.",
      _pipeline->id(),
      cd.cycle_stage ? cd.cycle_stage->id() : "?"));
    return false;
  }

  // Feedback-pair validation. Every feedback-tx stage names
  // (via config.from) the feedback-rx stage it relays. The pair forms
  // a logical one-beat-delay register that only makes sense when both
  // endpoints already participate in the same clock domain via the
  // rest of the graph (the "register" lives inside one clock, not
  // across two). Verify rx exists and tx.oport=0 + rx.iport=0 fell
  // into the same domain.
  for (Stage* s : stages) {
    auto* tx = dynamic_cast<FeedbackTxStage*>(s);
    if (!tx) { continue; }
    FeedbackRxStage* rx = tx->rx();
    if (!rx) {
      // initialize() will not have run yet; resolve here so we can
      // perform the clock-domain check before launch. Re-uses
      // tx's stored from_id.
      const std::string& from_id = tx->from_id();
      for (Stage* candidate : stages) {
        if (candidate->id() != from_id) { continue; }
        rx = dynamic_cast<FeedbackRxStage*>(candidate);
        break;
      }
    }
    if (!rx) {
      session()->warn(fmt(
        "PipelineRuntime: pipeline '{}': feedback-tx '{}' names "
        "feedback-rx '{}' but no such stage exists in the pipeline. "
        "Refusing to launch.",
        _pipeline->id(), tx->id(), tx->from_id()));
      return false;
    }
    auto it_tx = cd.port_domain.find(
        PortKey{tx, PortKey::Kind::Out, 0});
    auto it_rx = cd.port_domain.find(
        PortKey{rx, PortKey::Kind::In, 0});
    if (it_tx == cd.port_domain.end()
        || it_rx == cd.port_domain.end()) {
      session()->warn(fmt(
        "PipelineRuntime: pipeline '{}': feedback pair tx='{}' / "
        "rx='{}' missing from clock-domain map (tx oport or rx iport "
        "unwired?). Refusing to launch.",
        _pipeline->id(), tx->id(), rx->id()));
      return false;
    }
    if (it_tx->second != it_rx->second) {
      session()->warn(fmt(
        "PipelineRuntime: pipeline '{}': feedback pair tx='{}' (domain "
        "{}) and rx='{}' (domain {}) are in different clock domains; "
        "feedback edges must stay within one clock domain. Refusing "
        "to launch.",
        _pipeline->id(), tx->id(), it_tx->second,
        rx->id(), it_rx->second));
      return false;
    }
  }

  // Whose each stage's memory is (common/memory-owner.h), from what it
  // declares below: its largest checkpoint -- a DiT beside its LoRAs, a
  // chat's model -- and its type; a stage holding none, its type alone.
  std::vector<MemoryOwnerId> stage_owners(stages.size(), kNoMemoryOwner);

  // Phase 4: resource planning, then spawn drivers.
  //
  // This has to happen BEFORE any driver starts, because initialize() is
  // where resource-holding stages both size the box and acquire. Run
  // concurrently with nothing declared, each of them sees whichever
  // peers happen to have acquired already -- so the same graph decides
  // differently run to run, and a stage cannot account for something
  // held by a peer it has no configuration link to. Planning first
  // replaces that race with a complete picture.
  //
  // What the runtime owns here is the ORDERING, and only that: every
  // planner is bracketed and every claim delivered before the init
  // barrier opens. What a claim MEANS belongs to its planner -- see
  // pipeline/resource-plan.h and Stage::declare_resources.
  {
    const std::vector<ResourcePlanner*> planners =
      ResourcePlannerRegistry::get().all();
    // Unconditional, and on every registered planner rather than only
    // the ones this graph claims against: begin_plan is where a planner
    // drops the PREVIOUS launch's state, which it still has to do for a
    // graph that claims nothing of its kind.
    for (ResourcePlanner* p : planners) { p->begin_plan(session()); }
    for (Stage* s : stages) {
      for (const ResourceClaim& c : s->declare_resources()) {
        if (c.key.empty()) { continue; }
        ResourcePlanner* p =
          ResourcePlannerRegistry::get().find(c.kind);
        if (p == nullptr) {
          // Never quietly: an unplanned claim means this stage is about
          // to acquire something nothing is accounting for, which is
          // exactly the race the phase exists to prevent -- and it fails
          // as non-deterministic sizing, which no test reliably catches.
          session()->warn(fmt(
              "PipelineRuntime: {} stage '{}' claims resource kind '{}' "
              "with no registered planner; it will go unaccounted",
              _pipeline->id(), s->id(), c.kind));
          continue;
        }
        // The claim itself for a host planner, which reads its `extra`
        // (resource-claim-delivery.h).
        DeliveringResourceClaim delivering(c);
        p->claim(session(), c.key, c.phase, c.last_phase, c.floor_bytes);
      }
    }
    // Second sweep: decisions, once every stage's declaration is on the
    // record. Separate from the first for one reason -- a stage that
    // sizes the box must not get a different answer depending on where
    // the flattener put it. See Stage::decide_resources.
    for (Stage* s : stages) {
      for (const ResourceClaim& c : s->decide_resources()) {
        if (c.key.empty()) { continue; }
        ResourcePlanner* p =
          ResourcePlannerRegistry::get().find(c.kind);
        if (p == nullptr) {
          session()->warn(fmt(
              "PipelineRuntime: {} stage '{}' decides resource kind '{}' "
              "with no registered planner; it will go unaccounted",
              _pipeline->id(), s->id(), c.kind));
          continue;
        }
        p->decide(session(), c.key, c.phase);
      }
    }
    // Every planner gets its end_plan, even after one refuses: they
    // report as well as decide, and a refusal that suppressed the other
    // planners' figures would hide the numbers a user needs to see WHY.
    bool planned = true;
    for (ResourcePlanner* p : planners) {
      if (!p->end_plan(session())) { planned = false; }
    }
    // The TOPOLOGICAL plan, beside the phase one.
    //
    // Reported rather than enforced while the two are being compared:
    // this one derives lifetimes from the edges instead of from phase
    // names a stage asserts, so where they disagree it is the phase
    // model that is guessing -- but only stages that have been ported to
    // declare_memory() contribute, and an unported graph reads as empty
    // rather than as free.
    {
      std::vector<StageMemory> mem;
      mem.reserve(stages.size());
      bool any = false;
      for (Stage* s : stages) {
        mem.push_back(s->declare_memory());
        const StageMemory& m = mem.back();
        if (!m.holdings.empty() || m.scratch > 0 || !m.outputs.empty()) {
          any = true;
        }
        const StageHolding* big = nullptr;
        for (const StageHolding& h : m.holdings) {
          if (!h.source.empty() && (big == nullptr ||
                                    h.preload > big->preload)) {
            big = &h;
          }
        }
        // the checkpoint as the model manager names it (its canonical
        // path), so a stage's buffers and its model's load sit under one
        // dir in the memory report whatever spelling the graph used
        std::string src;
        if (big != nullptr) {
          std::error_code ec;
          const auto c = std::filesystem::canonical(big->source, ec);
          src = ec ? big->source : c.string();
        }
        stage_owners[mem.size() - 1] = memory_owner(src, s->type_name());
      }
      if (any) {
        // KEPT for the launch, not computed and dropped. Half of what
        // the plan wants to know is not knowable before a beat -- an
        // arena's geometry, a streaming model's real resident set -- so
        // the snapshot has to be correctable, and a correction is only
        // worth making if something holds the result.
        std::lock_guard<std::mutex> lk(_plan_mu);
        _plan_stages = stages;
        _plan_edges = logical_edges;
        _plan_mem = std::move(mem);
        _plan_live = true;
        replan_locked_(std::string("declared"));
      }
    }
    if (!planned) {
      session()->error(fmt(
          "PipelineRuntime: pipeline '{}' refused by the resource plan; "
          "nothing was loaded", _pipeline->id()));
      return false;
    }
  }

  _expected = static_cast<unsigned>(stages.size());
  // NOTE: a plan is NOT torn down when the barrier opens; it stands for
  // the whole launch. For weights the reason is that a weight set only
  // accounts for what it CACHED, and the LMs read uncached -- their
  // weights live in the model's own members -- so dropping the estimates
  // would make a multi-GB checkpoint read as near-zero the instant it
  // finished loading. A holder that genuinely keeps less says so itself
  // (for weights, GenerativeModelManager::revise_declaration).
  _init_barrier = std::make_unique<InitBarrier>(
      _expected, session()->thread_pool());
  // Mark every driven stage running before any driver is scheduled, so
  // a concurrent editor sees the pipeline as live the instant launch
  // commits. stop() clears these once the drivers have drained.
  _live_stages = stages;
  for (size_t i = 0; i < stages.size(); ++i) {
    Stage* s = stages[i];
    StageLifecycleAccess::set_running(s, true);
    // The revise channel, for exactly the span the plan exists over. A
    // stage outlives the launch it ran in, so a sink left behind would
    // be a dangling pointer the next beat writes through.
    StageLifecycleAccess::set_memory_sink(s, this);
    // A command inbox for every stage that declares commands, published
    // on the stage (where callers find it) and on its context (where the
    // stage reads it) before any driver runs. Same span as the running
    // flag, for the same reason as the sink.
    if (!spec_commands(s->spec()).empty()) {
      auto inbox = make_shared<CommandInbox>(
          s->id(), session()->thread_pool());
      _contexts[i]->attach_commands(inbox.get());
      StageLifecycleAccess::set_command_inbox(s, inbox);
      _inboxes.push_back(std::move(inbox));
    }
  }
  // Stamped with the flag that makes the pipeline live, so the span
  // stop() reports is exactly the span _running is true for.
  _started = std::chrono::steady_clock::now();
  _running.store(true, memory_order_release);
  _drivers.reserve(stages.size());
  for (size_t i = 0; i < stages.size(); ++i) {
    Job driver = stage_driver_(stages[i], _contexts[i].get(),
                               _init_barrier.get(),
                               &_completed, &_done_mu, &_done_cv);
    // Tag the driver coroutine with the stage's gvid so its first
    // resume-slice (and any later ones) attribute to the stage -- its
    // time, and the memory it allocates to its owner.
    const std::uint32_t tag = VertexGraphAccess::gvid(stages[i]);
    if (stage_owners[i] != kNoMemoryOwner) {
      set_tag_memory_owner(session(), tag, stage_owners[i]);
      _memory_tags.push_back(tag);
    }
    driver.set_perf_tag(tag);
    auto h = driver.handle();
    _drivers.push_back(std::move(driver));
    session()->thread_pool()->schedule(h);
  }
  return true;
}

std::vector<PipelineRuntime::EdgeBufferStat>
PipelineRuntime::edge_buffer_stats() const
{
  std::vector<EdgeBufferStat> out;
  out.reserve(_readers.size());
  for (std::size_t k = 0; k < _readers.size(); ++k) {
    EdgeReader*       r = _readers[k].get();
    const OportBuffer* b = r ? r->parent() : nullptr;
    EdgeBufferStat e = _edge_labels[k];   // label fields prefilled
    e.backlog  = r ? r->backlog() : 0u;
    e.capacity = b ? b->capacity() : 0u;
    e.dropped  = r ? r->dropped() : 0u;
    e.closed   = b ? b->closed() : false;
    out.push_back(std::move(e));
  }
  return out;
}

void
PipelineRuntime::pause()
{
  _stop.store(true, memory_order_release);
}

void
PipelineRuntime::stop()
{
  pause();
  // Cancel every command first: a stage suspended on one -- waiting for
  // the next command, or HOLDING its output until a caller closes one --
  // is woken here, and would otherwise keep wait_idle() waiting on a
  // caller that may never come back.
  for (auto& inbox : _inboxes) {
    inbox->shutdown("the pipeline is stopping");
  }
  // Wake any drivers currently suspended on a buffer wait list.
  for (auto& buf : _oport_bufs) {
    buf->close();
  }
  wait_idle();
  // EXCHANGED, not stored: this is also the test for whether there is
  // anything to report. stop() is reachable on a runtime that never
  // launched, and again from the destructor after an explicit stop, and
  // neither of those is a run that ended.
  const bool was_running = _running.exchange(false, memory_order_acq_rel);
  // Drivers have drained: the stages are quiescent and safe to rewire
  // again, so drop the running flag we set at launch.
  for (Stage* s : _live_stages) {
    StageLifecycleAccess::set_running(s, false);
    StageLifecycleAccess::set_memory_sink(s, nullptr);
    StageLifecycleAccess::set_command_inbox(s, nullptr);
  }
  for (const std::uint32_t tag : _memory_tags) {
    clear_tag_memory_owner(session(), tag);
  }
  _memory_tags.clear();
  close_plan();
  // HOW LONG IT RAN, at INFO and once per launch.
  //
  // Launch to stop, which is wall clock and includes any pause: what
  // this answers is "how long has this been up", and a paused pipeline
  // is still up, still holding its models and still occupying the box.
  // The stages' own throughput figures are the place a caller asks how
  // much of that time was spent working.
  //
  // Last in stop(), after the drivers are drained and the plan closed,
  // so it reads as the end of the run rather than as one more step in
  // it.
  if (was_running) {
    const std::chrono::duration<double> ran =
        std::chrono::steady_clock::now() - _started;
    session()->info(fmt(
        "PipelineRuntime: pipeline '{}' ran for {}",
        _pipeline->id(), human_duration(ran.count())));
  }
}

// Spin until every driver coroutine has stopped touching its frame.
// `_completed.fetch_add(...)` in stage_driver_ runs INSIDE the
// coroutine body before the implicit co_return, so by the time
// _completed reaches _expected the coroutine has signalled "done"
// but has not yet transitioned to the suspended-at-final_suspend
// state. Destroying the Job in that window (e.g. when ~PipelineRuntime
// tears down `_drivers`) destroys the coroutine frame while it is
// still executing its return epilogue -- libmalloc reports this
// later as a "memory corruption of free block" abort.
//
// THIS WAITS ON `quiescent()`, NOT `done()`, and the difference is the
// whole point. `done()` turns true one frame-access too early -- the
// coroutine flips into the done state and only then runs
// FinalAwaiter::await_suspend, which reads the promise -- so spinning
// on it closed most of the window and left a real one. MEASURED with
// ThreadSanitizer on a model-fetch stopped mid-download: a `.destroy`
// here racing a `.resume` on a pool worker over the driver frame, plus
// an unsynchronized read of the frame's done-state. `quiescent()` is
// published with release as the coroutine's last frame write and read
// here with acquire, so observing it means the frame is genuinely ours.
//
// The window is microseconds; yield is enough.
void
PipelineRuntime::wait_drivers_suspended_()
{
  for (const Job& d : _drivers) {
    while (!d.quiescent()) {
      std::this_thread::yield();
    }
  }
}

void
PipelineRuntime::wait_idle()
{
  {
    unique_lock<mutex> lk(_done_mu);
    _done_cv.wait(lk, [this] {
      return _completed.load(memory_order_acquire) >= _expected;
    });
  }
  wait_drivers_suspended_();
}

bool
PipelineRuntime::wait_idle(int timeout_ms)
{
  bool ok;
  {
    unique_lock<mutex> lk(_done_mu);
    auto pred = [this] {
      return _completed.load(memory_order_acquire) >= _expected;
    };
    if (timeout_ms < 0) {
      _done_cv.wait(lk, pred);
      ok = true;
    } else {
      ok = _done_cv.wait_for(
          lk, std::chrono::milliseconds(timeout_ms), pred);
    }
  }
  if (ok) {
    wait_drivers_suspended_();
  }
  return ok;
}

namespace {

Job
stage_driver_(Stage*                    stage,
              RuntimeContext*           ctx,
              InitBarrier*              init_barrier,
              std::atomic<unsigned>*    completed,
              std::mutex*               done_mu,
              std::condition_variable*  done_cv)
{
  const SessionContextIntf* session = stage->session();
  // Tag this stage's coroutines with its gvid so the ThreadPool can
  // attribute each worker resume-slice (schedule/unschedule) to it.
  const std::uint32_t gvid = VertexGraphAccess::gvid(stage);

  bool init_ok = false;
  // A stage that recorded a configuration problem at construction
  // (fail_config) is skipped here rather than at construction time, so
  // a graph can be built/inspected/edited before required fields are
  // supplied. Its initialize()/process() do not run; it still arrives
  // at the barrier and drains so peers don't hang.
  // Clear whatever the PREVIOUS launch left on this stage. Runs before
  // initialize() and regardless of config validity: a stage sitting out
  // this run on a bad config must still not carry last run's state into
  // the one after. See Stage::reset_run_state.
  try {
    stage->reset_run_state();
  } catch (const exception& e) {
    session->warn(fmt(
      "stage '{}' reset_run_state: {}", stage->id(), e.what()));
  } catch (...) {
    session->warn(fmt(
      "stage '{}' reset_run_state: non-std exception", stage->id()));
  }

  if (!stage->config_error().empty()) {
    session->warn(fmt(
      "stage '{}' invalid config: {}; skipping initialize/process",
      stage->id(), stage->config_error()));
  } else {
    try {
      Job j = stage->initialize(*ctx);
      j.set_perf_tag(gvid);
      co_await std::move(j);
      init_ok = true;
      // initialize() ran against the current wiring -- any pending
      // "rewired since last init" flag set by move_iport_to is now
      // satisfied.
      StageLifecycleAccess::set_needs_init(stage, false);
    } catch (const exception& e) {
      session->warn(fmt(
        "stage '{}' initialize: {}; skipping process, entering drain",
        stage->id(), e.what()));
    } catch (...) {
      session->warn(fmt(
        "stage '{}' initialize: non-std exception; skipping process, "
        "entering drain",
        stage->id()));
    }
  }

  // Pipeline-wide barrier: no stage's process() runs until every
  // stage in this pipeline has returned from initialize() (success
  // or exception). Stages that failed init still arrive so their
  // peers don't hang; they just skip the process() loop below.
  init_barrier->arrive();
  co_await init_barrier->wait();

  if (init_ok) {
    try {
      while (!ctx->stop_requested() && !ctx->done()) {
        Job j = stage->process(*ctx);
        j.set_perf_tag(gvid);
        co_await std::move(j);
      }
    } catch (const exception& e) {
      session->warn(fmt(
        "stage '{}' process: {}; entering drain",
        stage->id(), e.what()));
    } catch (...) {
      session->warn(fmt(
        "stage '{}' process: non-std exception; entering drain",
        stage->id()));
    }
  }

  // drain runs even if initialize/process failed so stages can
  // release in-flight resources (encoder buffers, file trailers,
  // ...) without leaking.
  try {
    Job j = stage->drain(*ctx);
    j.set_perf_tag(gvid);
    co_await std::move(j);
  } catch (const exception& e) {
    session->warn(fmt(
      "stage '{}' drain: {}; continuing",
      stage->id(), e.what()));
  } catch (...) {
    session->warn(fmt(
      "stage '{}' drain: non-std exception; continuing",
      stage->id()));
  }

  // Nothing reads this stage's commands any more: refuse new ones and
  // cancel any it left open, so no caller waits on a stage that ended.
  ctx->shut_commands(fmt("stage '{}' has finished", stage->id())());
  ctx->close_outputs();
  // And it reads no more: a producer still writing to it -- the stage
  // failed mid-run -- is not held back by it (OportBuffer::
  // leave_cursor), so the pipeline can end.
  ctx->leave_inputs();

  {
    lock_guard<mutex> lk(*done_mu);
    completed->fetch_add(1, memory_order_release);
  }
  done_cv->notify_all();

  co_return;
}

}

}
