// multi-chat-stage.cc -- the multi-client chat stage, its context tree,
// and ContextManager::branch_at (the tree's split on the model's pages).
//
// The tree, the page accounting and the config run without a model. The
// end-to-end cases are env-gated on VPIPE_QWEN35_TEST_MODEL_PATH (a
// Qwen3.5 checkpoint: recurrent layers, so contexts branch at their ends
// and the system turn is an anchor). VPIPE_MULTI_CHAT_DENSE_MODEL names a
// chat model whose every layer is paged attention (Llama, Ministral) for
// the cut-anywhere case.

#include "minitest.h"

#include "apple-silicon/metal-compute/metal-compute.h"

#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/stage-command.h"
#include "pipeline/typed-stage.h"
#include "stages/chat-context-tree.h"
#include "common/media-line.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"
#include "stages/multi-chat-stage.h"
#include "generative-models/context-manager.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/qwen3/copy-index.h"
#include "common/flex-bag.h"
#include "heap-peak.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <cctype>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using namespace vpipe;

namespace {

// ---- the tree ---------------------------------------------------------

vector<int32_t>
seq_(int a, int n)
{
  vector<int32_t> v;
  for (int i = 0; i < n; ++i) { v.push_back(a + i); }
  return v;
}

// ---- a pipeline around the stage ----------------------------------------

class RequestSource : public TypedStage<RequestSource> {
public:
  static constexpr const char* kTypeName = "ut-multi-chat-requests";
  using TypedStage::TypedStage;
  vector<FlexData> requests;
  Job process(RuntimeContext& ctx) override
  {
    if (_i >= requests.size()) { ctx.signal_done(); co_return; }
    co_await ctx.write(0, make_payload<FlexDataPayload>(requests[_i++]));
  }
private:
  size_t _i = 0;
};

class Sink : public TypedStage<Sink> {
public:
  static constexpr const char* kTypeName = "ut-multi-chat-sink";
  using TypedStage::TypedStage;
  vector<FlexData> take()
  {
    lock_guard<mutex> g(_mu);
    return _got;
  }
  Job process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (const auto* p = dynamic_cast<const FlexDataPayload*>(in.get())) {
      lock_guard<mutex> g(_mu);
      _got.push_back(p->data);
    }
  }
private:
  mutex            _mu;
  vector<FlexData> _got;
};

FlexData
obj_(initializer_list<pair<string, FlexData>> kv)
{
  FlexData o = FlexData::make_object();
  for (const auto& [k, v] : kv) { o.as_object().insert(k, v); }
  return o;
}

FlexData
s_(const string& v) { return FlexData::make_string(v); }

string
str_(const FlexData& o, const char* k)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return {}; }
  const FlexData v = o.as_object().at(k);
  return string(v.as_string());
}

int64_t
int_(const FlexData& o, const char* k)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return -1; }
  return o.as_object().at(k).as_int(-1);
}

struct Run {
  bool             launched = false;
  vector<FlexData> replies, stream;
  int              widest = 0;
  long             steps = 0;
  int              most_ctx = 0;
  MultiChatStage::Throughput tp;
  MultiChatStage::SpecCounts sc;
  string           drafter;
};

// The stage over `requests`, its config `cfg` (hf_dir added).
Run
run_(const char* model, FlexData cfg, vector<FlexData> requests)
{
  Run out;
  Session  sess;
  Pipeline pl("multi-chat", &sess);
  auto src = make_unique<RequestSource>(&sess, "req", vector<InEdge>{},
                                        FlexData::make_object());
  src->allocate_oports(1);
  src->requests = std::move(requests);
  auto* srcp = static_cast<RequestSource*>(pl.insert_stage(std::move(src)));
  cfg.as_object().insert_or_assign("hf_dir", s_(model));
  auto mc = make_unique<MultiChatStage>(
      &sess, "chat", vector<InEdge>{{srcp, 0}}, std::move(cfg));
  auto* chat = static_cast<MultiChatStage*>(pl.insert_stage(std::move(mc)));
  auto* rep = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
      &sess, "rep", vector<InEdge>{{chat, 0}}, FlexData::make_object())));
  auto* str = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
      &sess, "str", vector<InEdge>{{chat, 1}}, FlexData::make_object())));
  PipelineRuntime rt(&pl, &sess);
  out.launched = rt.launch();
  if (!out.launched) { return out; }
  rt.wait_idle();
  rt.stop();
  out.replies = rep->take();
  out.stream = str->take();
  out.widest = chat->widest_step();
  out.steps = chat->decode_steps();
  out.most_ctx = chat->most_contexts();
  out.tp = chat->throughput();
  out.sc = chat->spec_counts();
  out.drafter = chat->spec_drafter();
  return out;
}

map<string, FlexData>
by_request_(const vector<FlexData>& rs)
{
  map<string, FlexData> m;
  for (const auto& r : rs) { m[str_(r, "request")] = r; }
  return m;
}

}  // namespace

// ---- the context tree ---------------------------------------------------

TEST(chat_context_tree, the_longest_prefix_wins_and_cuts_only_where_asked)
{
  chat::ContextTree t;
  const int a = t.add("a", -1, seq_(0, 10));
  const int b = t.add("", -1, seq_(0, 4));
  vector<int32_t> p = seq_(0, 7);
  p.push_back(99);
  // cut anywhere: `a` shares 7 of its 10
  auto m = t.best_prefix(p, true);
  EXPECT_TRUE(m.node == a && m.len == 7 && !m.whole);
  // at node ends only: `b` is a whole prefix, `a` is not
  m = t.best_prefix(p, false);
  EXPECT_TRUE(m.node == b && m.len == 4 && m.whole);
  // a busy node is never taken whole
  t.get(b)->busy = true;
  m = t.best_prefix(p, false);
  EXPECT_TRUE(m.node == -1);
  // nothing shared
  m = t.best_prefix(seq_(50, 3), true);
  EXPECT_TRUE(m.node == -1 && m.len == 0);
}

TEST(chat_context_tree, keys_move_and_eviction_spares_what_is_needed)
{
  chat::ContextTree t;
  const int a = t.add("conv", -1, seq_(0, 3));
  const int b = t.add("", a, seq_(0, 5));
  const int c = t.add("", -1, seq_(9, 2), /*anchor=*/true);
  EXPECT_TRUE(t.find_key("conv") == a);
  t.bind_key(b, "conv");               // the key moves to b
  EXPECT_TRUE(t.find_key("conv") == b);
  EXPECT_TRUE(t.get(a)->key.empty());
  t.get(a)->pins = 1;                  // a queued request needs a
  auto order = t.eviction_order();
  // anonymous first (a is pinned: spared), then anchors, then keyed
  ASSERT_TRUE(order.size() == 2);
  EXPECT_TRUE(order[0] == c && order[1] == b);
  t.remove(a);
  EXPECT_TRUE(t.get(b)->parent == -1);
}

// ---- ContextManager::branch_at -----------------------------------------

namespace {
bool
fill_(genai::ContextManager& cm, genai::ContextId id, int n)
{
  while (n > 0) {
    const int k = min(n, cm.next_append_capacity(id));
    if (!cm.append(id, k).valid()) { return false; }
    n -= k;
  }
  return true;
}
}  // namespace

TEST(context_manager, branch_at_shares_the_pages_below_the_point)
{
  genai::ContextManager::Spec sp;
  sp.page_tokens = 16;
  sp.max_pages = 32;
  genai::ContextManager cm(sp, nullptr);
  ASSERT_TRUE(cm.can_branch_at());
  const auto p = cm.acquire_root();
  ASSERT_TRUE(fill_(cm, p, 40));             // pages 16 + 16 + 8
  ASSERT_TRUE(cm.page_count_of(p) == 3);
  EXPECT_TRUE(cm.exclusive_pages(p) == 3);
  const uint32_t free0 = cm.free_page_count();
  // a child of the first 20 tokens: the first page whole, the second
  // cut to 4 -- shared, nothing new claimed
  const auto c = cm.branch_at(p, 20);
  ASSERT_TRUE(c.valid());
  EXPECT_TRUE(cm.seq_len_of(c) == 20);
  EXPECT_TRUE(cm.page_count_of(c) == 2);
  const auto cv = cm.pages_valid_of(c);
  EXPECT_TRUE(cv.size() == 2 && cv[0] == 16 && cv[1] == 4);
  EXPECT_TRUE(cm.free_page_count() == free0);
  EXPECT_TRUE(cm.exclusive_pages(p) == 1);  // only its third page alone
  EXPECT_TRUE(cm.exclusive_pages(c) == 0);
  // the child's next token takes a fresh page (the cut page is shared)
  const auto s = cm.append(c, 1);
  ASSERT_TRUE(s.valid());
  EXPECT_TRUE(s.position == 20 && s.slot_offset == 0);
  EXPECT_TRUE(cm.exclusive_pages(c) == 1);
  // the parent keeps writing its own tail, untouched by the child
  const auto ps = cm.append(p, 1);
  EXPECT_TRUE(ps.valid() && ps.position == 40 && ps.slot_offset == 8);
  // the whole parent: an ordinary branch; past it: refused
  EXPECT_TRUE(cm.branch_at(p, 41).valid());
  EXPECT_TRUE(!cm.branch_at(p, 42).valid());
  const auto e = cm.branch_at(p, 0);
  EXPECT_TRUE(e.valid() && cm.seq_len_of(e) == 0);
  // releasing gives back exactly what it held alone
  const uint32_t before = cm.free_page_count();
  cm.release(c);
  EXPECT_TRUE(cm.free_page_count() == before + 1);
}

// A GDN ring's shadow slots go back to the manager's pool when freed and
// are handed to the next ring of ANY context: the slots held are the rings
// open at once, not every context that ever opened one. The state each
// context keeps is its own throughout.
TEST(context_manager, ring_slots_are_pooled_across_contexts)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  genai::ContextManager::Spec sp;
  sp.page_tokens = 16;
  sp.max_pages = 64;
  sp.n_layers = 3;
  sp.n_kv_heads = 2;
  sp.head_dim = 64;
  sp.metal = mc;
  sp.is_linear_layer = {true, false, true};
  sp.ssm_conv_kernel = 4;
  sp.ssm_conv_dim = 256;
  sp.ssm_num_k_heads = 2;
  sp.ssm_num_v_heads = 4;
  sp.ssm_k_head_dim = 32;
  sp.ssm_v_head_dim = 32;
  genai::ContextManager cm(sp, &sess);
  const std::size_t slot = 2 * ((std::size_t)3 * 256 * 2 +   // 2 layers
                                (std::size_t)4 * 32 * 32 * 4);
  vector<genai::ContextId> ids;
  for (int i = 0; i < 6; ++i) {
    ids.push_back(cm.acquire_root());
    ASSERT_TRUE(fill_(cm, ids.back(), 5));
  }
  const std::size_t base = cm.resident_bytes();
  // six contexts in turn, each ringed (depth 2: two shadow slots) and
  // freed: two slots held, not twelve
  for (const auto& id : ids) {
    ASSERT_TRUE(cm.gdn_ring_begin(id, 2));
    const auto* w = cm.ssm_write(id, 0);
    ASSERT_TRUE(w != nullptr && w != cm.ssm_read(id, 0));
    cm.gdn_ring_end(id);
    cm.gdn_ring_free(id);
  }
  std::printf("[context_manager] %zu bytes of rings after six in turn "
              "(a ring %zu)\n", cm.resident_bytes() - base, 2 * slot);
  EXPECT_TRUE(cm.resident_bytes() - base == 2 * slot);
  // three open at once: six slots, then back in the pool (no more made)
  for (int i = 0; i < 3; ++i) { ASSERT_TRUE(cm.gdn_ring_begin(ids[i], 2)); }
  EXPECT_TRUE(cm.resident_bytes() - base == 6 * slot);
  for (int i = 0; i < 3; ++i) {
    cm.gdn_ring_end(ids[(size_t)i]);
    cm.gdn_ring_free(ids[(size_t)i]);
  }
  EXPECT_TRUE(cm.resident_bytes() - base == 6 * slot);
  // a ring that advanced keeps its written state as the context's own,
  // and the slot it came from serves another context afterwards
  ASSERT_TRUE(cm.gdn_ring_begin(ids[4], 2));
  // (the accessors return the context's slot; the ring swaps buffers
  // through it, so compare the buffers)
  const void* st0 = cm.ssm_read(ids[4], 0)->contents();
  const auto* wr = cm.ssm_write(ids[4], 0);
  std::memset(wr->contents(), 0x5a, wr->byte_size());
  const void* wrb = wr->contents();
  cm.gdn_ring_advance(ids[4]);
  cm.gdn_ring_end(ids[4]);
  cm.gdn_ring_free(ids[4]);
  const void* now = cm.ssm_read(ids[4], 0)->contents();
  EXPECT_TRUE(now == wrb && now != st0 &&
              static_cast<const unsigned char*>(now)[7] == 0x5a);
  // ...and the buffer it had held went to the pool: the next ring takes it
  ASSERT_TRUE(cm.gdn_ring_begin(ids[3], 2));
  bool reused = false;
  for (int k = 1; k <= 2; ++k) {
    reused = reused || cm.ssm_slot(ids[3], 0, k)->contents() == st0 ||
             cm.ssm_slot(ids[3], 2, k)->contents() == st0;
  }
  EXPECT_TRUE(reused);
  cm.gdn_ring_end(ids[3]);
  cm.gdn_ring_free(ids[3]);
  // a ring open cannot be freed
  ASSERT_TRUE(cm.gdn_ring_begin(ids[5], 2));
  const std::size_t open = cm.resident_bytes();
  cm.gdn_ring_free(ids[5]);
  EXPECT_TRUE(cm.ssm_write(ids[5], 0) != cm.ssm_read(ids[5], 0));
  EXPECT_TRUE(cm.resident_bytes() == open);
  cm.gdn_ring_end(ids[5]);
}

TEST(context_manager, branch_at_refuses_to_cut_a_recurrent_state)
{
  genai::ContextManager::Spec sp;
  sp.page_tokens = 16;
  sp.max_pages = 8;
  sp.n_layers = 2;
  sp.is_linear_layer = {true, false};
  genai::ContextManager cm(sp, nullptr);
  EXPECT_TRUE(!cm.can_branch_at());
  const auto p = cm.acquire_root();
  ASSERT_TRUE(fill_(cm, p, 20));
  EXPECT_TRUE(!cm.branch_at(p, 10).valid());
  const auto w = cm.branch_at(p, 20);        // at its end: a branch
  EXPECT_TRUE(w.valid() && cm.seq_len_of(w) == 20);
}

// ---- the stage -----------------------------------------------------------

// A context-copy index holds at most what it states a token (the stage
// books a decoding turn's at it): distinct 6-grams (a node each) and
// repetitive text, built as a speculative decode builds it.
TEST(copy_index, holds_what_it_states)
{
  for (const int kind : {0, 1}) {
    const int N = 200000;
    std::size_t grown = 0;
    {
      genai::CopyIndex ci;
      std::uint32_t r = 12345;
      grown = vpipe::test::heap_peak_growth([&] {
        for (int i = 0; i < N; i += 4) {
          for (int j = 0; j < 4; ++j) {
            r = r * 1664525u + 1013904223u;
            ci.h.push_back((std::int32_t)((r >> 8) % (kind ? 50u : 200000u)));
          }
          ci.sync();
        }
      });
    }
    const double per = (double)grown / N;
    std::printf("[copy_index] %s: %.1f bytes a token (stated %zu)\n",
                kind ? "repetitive" : "distinct", per,
                genai::CopyIndex::kBytesPerToken);
    EXPECT_TRUE(per > 40.0 && per <= (double)genai::CopyIndex::kBytesPerToken);
  }
}

TEST(multi_chat_stage, config_is_checked)
{
  Session sess;
  {
    MultiChatStage st(&sess, "c", {}, obj_({{"hf_dir", s_("/tmp/x")}}));
    EXPECT_TRUE(st.config_error().empty());
    EXPECT_TRUE(st.max_batch() == 16 && st.max_contexts() == 64);
    EXPECT_TRUE(!st.sub_agents() && st.max_agent_depth() == 1);
  }
  {
    MultiChatStage st(&sess, "c", {},
                      obj_({{"hf_dir", s_("/tmp/x")},
                            {"max_batch", FlexData::make_int(0)}}));
    EXPECT_TRUE(!st.config_error().empty());
  }
  {
    MultiChatStage st(&sess, "c", {},
                      obj_({{"hf_dir", s_("/tmp/x")},
                            {"i8_prefill_tier", s_("bogus")}}));
    EXPECT_TRUE(!st.config_error().empty());
  }
}

// Clients decode together: their turns batch, and each reply is the one
// it gets decoding alone (greedy; the single-row GEMV in both arms).
TEST(multi_chat_stage, clients_batch_and_reply_as_alone)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  if (std::getenv("VPIPE_MULTI_CHAT_KSPLIT_DEFAULT") == nullptr) {
    ::setenv("VPIPE_QMV_KSPLIT", "1", 1);
  }
  const char* qs[] = {
      "In two sentences, describe a lighthouse at night.",
      "In two sentences, explain why the sky is blue.",
      "In two sentences, describe the taste of a lemon.",
      "In two sentences, say what a compiler does.",
  };
  vector<FlexData> reqs;
  for (int i = 0; i < 4; ++i) {
    reqs.push_back(obj_({{"client", s_("c" + to_string(i))},
                         {"request", s_("r" + to_string(i))},
                         {"text", s_(qs[i])},
                         {"max_new_tokens", FlexData::make_int(64)}}));
  }
  FlexData cfg = obj_({{"speculative", s_("off")},
                       {"max_pages", FlexData::make_int(256)},
                       {"compute_dtype", s_("f16")},
                       {"disable_thinking", FlexData::make_bool(true)},
                       {"system", s_("You are terse.")}});
  const Run together = run_(model, cfg, reqs);
  ASSERT_TRUE(together.launched);
  // one at a time on the batched kernel (batch_invariant): the property
  // a client relies on -- its reply does not depend on who else decodes
  FlexData cfg1 = cfg;
  cfg1.as_object().insert_or_assign("max_batch", FlexData::make_int(1));
  cfg1.as_object().insert_or_assign("batch_invariant",
                                    FlexData::make_bool(true));
  const Run alone = run_(model, cfg1, reqs);
  // ...and on the single-row decode kernel (the default for a lone
  // turn): another summation order, so a near tie may split -- reported
  FlexData cfg2 = cfg;
  cfg2.as_object().insert_or_assign("max_batch", FlexData::make_int(1));
  const Run single = run_(model, cfg2, reqs);
  ::unsetenv("VPIPE_QMV_KSPLIT");
  ASSERT_TRUE(together.replies.size() == 4 && alone.replies.size() == 4);
  auto t = by_request_(together.replies);
  auto a = by_request_(alone.replies);
  auto g = by_request_(single.replies);
  int same = 0, same_single = 0;
  for (int i = 0; i < 4; ++i) {
    const string k = "r" + to_string(i);
    std::printf("[multi_chat] %s together '%s'\n", k.c_str(),
                str_(t[k], "content").c_str());
    EXPECT_TRUE(str_(t[k], "client") == "c" + to_string(i));
    EXPECT_TRUE(!str_(t[k], "text").empty());
    same += str_(t[k], "text") == str_(a[k], "text");
    same_single += str_(t[k], "text") == str_(g[k], "text");
  }
  std::printf("[multi_chat] widest step %d (alone %d), steps %ld / %ld, "
              "%d of 4 identical on the batched kernel alone, %d of 4 on "
              "the single-row kernel\n", together.widest, alone.widest,
              together.steps, alone.steps, same, same_single);
  EXPECT_TRUE(together.widest == 4);
  EXPECT_TRUE(alone.widest == 1);
  EXPECT_TRUE(together.steps * 3 < alone.steps);
  EXPECT_TRUE(same == 4);
  // every request but the first reads the system turn from the anchor
  int shared = 0;
  for (auto& [_, r] : t) { shared += int_(r, "reused") > 0; }
  EXPECT_TRUE(shared >= 3);
}

// A conversation continues where it left off, a fork starts from it
// without changing it, and both read only what is new.
TEST(multi_chat_stage, conversations_continue_and_fork_on_shared_pages)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  vector<FlexData> reqs = {
      obj_({{"request", s_("a1")}, {"context", s_("a")},
            {"text", s_("My name is Ada. Reply with OK.")},
            {"max_new_tokens", FlexData::make_int(16)}}),
      obj_({{"request", s_("a2")}, {"context", s_("a")},
            {"text", s_("What is my name? One word.")},
            {"max_new_tokens", FlexData::make_int(16)}}),
      obj_({{"request", s_("b1")}, {"context", s_("b")}, {"fork", s_("a")},
            {"text", s_("Spell my name backwards. One word.")},
            {"max_new_tokens", FlexData::make_int(16)}}),
  };
  const Run r = run_(model, obj_({{"max_pages", FlexData::make_int(256)},
                                  {"compute_dtype", s_("f16")},
                       {"disable_thinking", FlexData::make_bool(true)}}),
                     reqs);
  ASSERT_TRUE(r.launched && r.replies.size() == 3);
  auto m = by_request_(r.replies);
  for (const char* k : {"a1", "a2", "b1"}) {
    std::printf("[multi_chat] %s '%s' reused %lld read %lld ctx %lld\n", k,
                str_(m[k], "content").c_str(),
                (long long)int_(m[k], "reused"),
                (long long)int_(m[k], "prompt_tokens"),
                (long long)int_(m[k], "ctx_pos"));
  }
  // a2 continues a1's context in place; b1 forks a2's end
  EXPECT_TRUE(int_(m["a2"], "reused") == int_(m["a1"], "ctx_pos"));
  EXPECT_TRUE(int_(m["b1"], "reused") == int_(m["a2"], "ctx_pos"));
  EXPECT_TRUE(str_(m["a2"], "content").find("Ada") != string::npos);
}

// A request's `agents` fan out: each task decodes in a branch of its
// prompt, batched, and the answers come back in its record.
TEST(multi_chat_stage, agents_fan_out_in_branches)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  FlexData tasks = FlexData::make_array();
  for (const char* t : {"Name a fruit. One word.", "Name a colour. One word.",
                        "Name an animal. One word."}) {
    tasks.as_array().push_back(s_(t));
  }
  vector<FlexData> reqs = {
      obj_({{"request", s_("fan")}, {"context", s_("brief")},
            {"text", s_("We are writing a children's picture book.")},
            {"agents", tasks}, {"max_new_tokens", FlexData::make_int(16)}}),
  };
  const Run r = run_(model, obj_({{"speculative", s_("off")},
                       {"max_pages", FlexData::make_int(256)},
                                  {"compute_dtype", s_("f16")},
                       {"disable_thinking", FlexData::make_bool(true)}}),
                     reqs);
  ASSERT_TRUE(r.launched && r.replies.size() == 1);
  const FlexData rec = r.replies[0];
  ASSERT_TRUE(rec.as_object().contains("agents"));
  const FlexData ag = rec.as_object().at("agents");
  ASSERT_TRUE(ag.is_array() && ag.as_array().size() == 3);
  for (size_t i = 0; i < 3; ++i) {
    const FlexData a = ag.as_array()[i];
    std::printf("[multi_chat] agent %zu '%s' -> '%s'\n", i,
                str_(a, "task").c_str(), str_(a, "answer").c_str());
    EXPECT_TRUE(!str_(a, "answer").empty());
  }
  EXPECT_TRUE(str_(rec, "finish") == "stop");
  EXPECT_TRUE(r.widest == 3);
}

// The model calls run_agents itself. Whether it does is the model's
// choice: printed, and checked only when it did.
TEST(multi_chat_stage, the_model_delegates_to_sub_agents)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  vector<FlexData> reqs = {
      obj_({{"request", s_("d")},
            {"text", s_("Use the run_agents tool with three tasks -- the "
                        "capital of France, of Japan and of Kenya -- then "
                        "list the three answers.")},
            {"max_new_tokens", FlexData::make_int(256)}}),
  };
  const Run r = run_(model, obj_({{"max_pages", FlexData::make_int(512)},
                                  {"compute_dtype", s_("f16")},
                       {"disable_thinking", FlexData::make_bool(true)},
                                  {"sub_agents", FlexData::make_bool(true)}}),
                     reqs);
  ASSERT_TRUE(r.launched && r.replies.size() == 1);
  const FlexData rec = r.replies[0];
  const FlexData ag = rec.as_object().at("agents");
  std::printf("[multi_chat] rounds %lld agents %zu finish %s\n%s\n",
              (long long)int_(rec, "rounds"), ag.as_array().size(),
              str_(rec, "finish").c_str(), str_(rec, "text").c_str());
  if (int_(rec, "rounds") > 0) {
    EXPECT_TRUE(ag.as_array().size() >= 1);
    EXPECT_TRUE(str_(rec, "finish") == "stop");
  }
}

// Requests as commands: each caller gets its own record; `contexts`
// lists the tree with the pages each node holds alone.
TEST(multi_chat_stage, commands_answer_each_caller)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  Session  sess;
  Pipeline pl("multi-chat-cmd", &sess);
  FlexData cfg = obj_({{"hf_dir", s_(model)},
                       {"max_pages", FlexData::make_int(256)},
                       {"compute_dtype", s_("f16")},
                       {"disable_thinking", FlexData::make_bool(true)}});
  auto* chat = static_cast<MultiChatStage*>(pl.insert_stage(
      make_unique<MultiChatStage>(&sess, "chat", vector<InEdge>{},
                                  std::move(cfg))));
  PipelineRuntime rt(&pl, &sess);
  ASSERT_TRUE(rt.launch());
  vector<shared_ptr<StageCommand>> cmds;
  for (int i = 0; i < 3; ++i) {
    cmds.push_back(open_stage_command(
        *chat, "chat",
        obj_({{"client", s_("k" + to_string(i))},
              {"context", s_("k" + to_string(i))},
              {"text", s_("Count from 1 to " + to_string(3 + i)
                          + ", digits only.")},
              {"max_new_tokens", FlexData::make_int(24)}}),
        {}));
  }
  for (int i = 0; i < 3; ++i) {
    const auto state = cmds[(size_t)i]->wait(120000);
    if (state != CommandState::Replied) {
      std::printf("[multi_chat] cmd %d: %s\n", i,
                  cmds[(size_t)i]->error().c_str());
    }
    ASSERT_TRUE(state == CommandState::Replied);
    const FlexData r = cmds[(size_t)i]->result();
    std::printf("[multi_chat] cmd %d '%s'\n", i,
                str_(r, "content").c_str());
    EXPECT_TRUE(str_(r, "client") == "k" + to_string(i));
  }
  auto lst = open_stage_command(*chat, "contexts", FlexData::make_object(),
                                {});
  ASSERT_TRUE(lst->wait(10000) == CommandState::Replied);
  const FlexData res = lst->result();
  const FlexData nodes = res.as_object().at("contexts");
  int keyed = 0;
  for (size_t i = 0; i < nodes.as_array().size(); ++i) {
    const FlexData n = nodes.as_array()[i];
    keyed += !str_(n, "key").empty();
    std::printf("[multi_chat] node %lld key '%s' tokens %lld alone %lld "
                "anchor %d\n", (long long)int_(n, "id"),
                str_(n, "key").c_str(), (long long)int_(n, "tokens"),
                (long long)int_(n, "exclusive_pages"),
                (int)n.as_object().at("anchor").as_bool());
  }
  EXPECT_TRUE(keyed == 3);
  auto rel = open_stage_command(*chat, "release",
                                obj_({{"context", s_("k0")}}), {});
  ASSERT_TRUE(rel->wait(10000) == CommandState::Replied);
  EXPECT_TRUE(int_(rel->result(), "count") == 1);
  rt.stop();
}

// ---- attachments ----------------------------------------------------------

namespace {

string
tmp_path_(const string& name)
{
  const char* t = std::getenv("TMPDIR");
  return string(t != nullptr ? t : "/tmp") + "/" + name;
}

// A solid-colour picture, as a binary PPM.
string
write_ppm_(const string& name, uint8_t r, uint8_t g, uint8_t b,
           int w = 256, int h = 256)
{
  const string p = tmp_path_(name);
  FILE* f = std::fopen(p.c_str(), "wb");
  if (f == nullptr) { return {}; }
  std::fprintf(f, "P6\n%d %d\n255\n", w, h);
  for (int i = 0; i < w * h; ++i) {
    const uint8_t px[3] = {r, g, b};
    std::fwrite(px, 1, 3, f);
  }
  std::fclose(f);
  return p;
}

bool
has_tool_(const char* t)
{
  return std::system((string("command -v ") + t + " >/dev/null 2>&1")
                         .c_str()) == 0;
}

string
lower_(string s)
{
  for (auto& c : s) { c = (char)std::tolower((unsigned char)c); }
  return s;
}

FlexData
part_(const char* type, const string& key, const string& v)
{
  return obj_({{"type", s_(type)}, {key, s_(v)}});
}

FlexData
arr_(initializer_list<FlexData> xs)
{
  FlexData a = FlexData::make_array();
  for (const auto& x : xs) { a.as_array().push_back(x); }
  return a;
}

FlexData
mc_cfg_()
{
  return obj_({{"max_pages", FlexData::make_int(512)},
               {"compute_dtype", s_("f16")},
               {"disable_thinking", FlexData::make_bool(true)}});
}

}  // namespace

// A picture in a request: read by the model's own tower, answered; the
// conversation goes on over it; a model without an audio tower drops the
// sound with a warning and answers the words.
TEST(multi_chat_stage, pictures_ride_requests)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  const string red = write_ppm_("vpipe-ut-mc-red.ppm", 220, 20, 20);
  const string blue = write_ppm_("vpipe-ut-mc-blue.ppm", 20, 40, 220);
  ASSERT_TRUE(!red.empty() && !blue.empty());
  const char* q = "What colour fills this picture? One word.";
  vector<FlexData> reqs = {
      obj_({{"request", s_("p1")}, {"context", s_("pic")},
            {"text", arr_({part_("image", "path", red), s_(q)})},
            {"max_new_tokens", FlexData::make_int(8)}}),
      // another client, another picture, at the same time
      obj_({{"request", s_("p2")},
            {"text", arr_({part_("image_url", "image_url",
                                 "file://" + blue),
                           s_(q)})},
            {"max_new_tokens", FlexData::make_int(8)}}),
      // a follow-up over the first picture
      obj_({{"request", s_("p3")}, {"context", s_("pic")},
            {"text", s_("Repeat the colour you named, in capitals.")},
            {"max_new_tokens", FlexData::make_int(8)}}),
      // sound to a model that cannot hear it
      obj_({{"request", s_("p4")},
            {"text", arr_({part_("audio", "path", red),
                           s_("Say hello. One word.")})},
            {"max_new_tokens", FlexData::make_int(8)}}),
  };
  const Run r = run_(model, mc_cfg_(), reqs);
  ASSERT_TRUE(r.launched && r.replies.size() == 4);
  auto m = by_request_(r.replies);
  for (const char* k : {"p1", "p2", "p3", "p4"}) {
    std::printf("[multi_chat] %s '%s' finish %s reused %lld read %lld "
                "ctx %lld\n", k, str_(m[k], "content").c_str(),
                str_(m[k], "finish").c_str(),
                (long long)int_(m[k], "reused"),
                (long long)int_(m[k], "prompt_tokens"),
                (long long)int_(m[k], "ctx_pos"));
  }
  EXPECT_TRUE(lower_(str_(m["p1"], "content")).find("red")
              != string::npos);
  EXPECT_TRUE(lower_(str_(m["p2"], "content")).find("blue")
              != string::npos);
  EXPECT_TRUE(str_(m["p3"], "content").find("RED") != string::npos);
  EXPECT_TRUE(int_(m["p3"], "reused") == int_(m["p1"], "ctx_pos"));
  // the picture's rows: more than its few words
  EXPECT_TRUE(int_(m["p1"], "prompt_tokens") > 40);
  EXPECT_TRUE(m["p4"].as_object().contains("warnings"));
  EXPECT_TRUE(str_(m["p4"], "finish") == "stop");
}

// A conversation resent whole, its picture in an earlier message: the
// tree knows the picture by its content, so everything up to the new
// turn is shared and only that is read.
TEST(multi_chat_stage, a_resent_conversation_shares_its_picture)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  const string red = write_ppm_("vpipe-ut-mc-red2.ppm", 220, 20, 20);
  const string blue = write_ppm_("vpipe-ut-mc-blue2.ppm", 20, 40, 220);
  const string q = "What colour fills this picture? One word.";
  Session  sess;
  Pipeline pl("multi-chat-resend", &sess);
  FlexData cfg = mc_cfg_();
  cfg.as_object().insert_or_assign("hf_dir", s_(model));
  auto* chat = static_cast<MultiChatStage*>(pl.insert_stage(
      make_unique<MultiChatStage>(&sess, "chat", vector<InEdge>{},
                                  std::move(cfg))));
  PipelineRuntime rt(&pl, &sess);
  ASSERT_TRUE(rt.launch());
  auto ask = [&](FlexData args) {
    auto c = open_stage_command(*chat, "chat", std::move(args), {});
    const bool ok = c->wait(120000) == CommandState::Replied;
    if (!ok) { std::printf("[multi_chat] %s\n", c->error().c_str()); }
    return ok ? c->result() : FlexData::make_object();
  };
  auto first = [&](const string& pic) {
    return obj_({{"role", s_("user")},
                 {"content", arr_({part_("image", "path", pic), s_(q)})}});
  };
  const FlexData a = ask(obj_({{"messages", arr_({first(red)})},
                               {"max_new_tokens", FlexData::make_int(8)}}));
  const string said = str_(a, "content");
  auto convo = [&](const string& pic) {
    return arr_({first(pic),
                 obj_({{"role", s_("assistant")}, {"content", s_(said)}}),
                 obj_({{"role", s_("user")},
                       {"content", s_("Repeat the colour you named, in "
                                      "capitals.")}})});
  };
  // the conversation resent with a new turn, then the same over another
  // picture
  const FlexData b = ask(obj_({{"messages", convo(red)},
                               {"max_new_tokens", FlexData::make_int(8)}}));
  const FlexData c = ask(obj_({{"messages", convo(blue)},
                               {"max_new_tokens", FlexData::make_int(8)}}));
  rt.stop();
  const pair<const char*, const FlexData*> all[] = {
      {"a", &a}, {"b", &b}, {"c", &c}};
  for (const auto& [k, r] : all) {
    std::printf("[multi_chat] %s '%s' reused %lld read %lld ctx %lld\n", k,
                str_(*r, "content").c_str(),
                (long long)int_(*r, "reused"),
                (long long)int_(*r, "prompt_tokens"),
                (long long)int_(*r, "ctx_pos"));
  }
  // b reads only its new turn: a's whole context is shared
  EXPECT_TRUE(int_(b, "reused") == int_(a, "ctx_pos"));
  EXPECT_TRUE(str_(b, "content").find("RED") != string::npos);
  // c's picture differs: nothing of a's context fits it
  EXPECT_TRUE(int_(c, "reused") < 10);
  EXPECT_TRUE(int_(c, "prompt_tokens") > 100);
}

// A video: frames at video_fps through the tower, laid into the
// template's own video turn.
TEST(multi_chat_stage, a_video_rides_a_request)
{
  if (!has_tool_("ffmpeg")) { return; }
  // a Qwen3-VL tower (frame pairs, one video block each) and Gemma-4's
  // (a frame a block, its own video placeholder)
  for (const char* env : {"VPIPE_QWEN35_TEST_MODEL_PATH",
                          "VPIPE_GEMMA4_TEST_MODEL_PATH"}) {
  const char* model = std::getenv(env);
  if (model == nullptr || *model == 0) { continue; }
  const string clip = tmp_path_("vpipe-ut-mc-clip.mp4");
  const string cmd =
      "ffmpeg -y -loglevel error -f lavfi -i color=c=red:s=256x256:d=2:r=8 "
      "-f lavfi -i color=c=blue:s=256x256:d=2:r=8 -filter_complex "
      "'[0:v][1:v]concat=n=2:v=1' -pix_fmt yuv420p '" + clip + "'";
  ASSERT_TRUE(std::system(cmd.c_str()) == 0);
  const Run r = run_(
      model, mc_cfg_(),
      {obj_({{"request", s_("v")},
             {"text", arr_({part_("video", "path", clip),
                            s_("The screen shows one colour, then "
                               "another. Name the two colours in order, "
                               "two words.")})},
             {"max_new_tokens", FlexData::make_int(12)}})});
  ASSERT_TRUE(r.launched && r.replies.size() == 1);
  const FlexData& rec = r.replies[0];
  const string c = lower_(str_(rec, "content"));
  std::printf("[multi_chat] video '%s' read %lld\n", c.c_str(),
              (long long)int_(rec, "prompt_tokens"));
  EXPECT_TRUE(c.find("red") != string::npos);
  EXPECT_TRUE(c.find("blue") != string::npos);
  EXPECT_TRUE(c.find("red") < c.find("blue"));
  }
}

// Sound, to a model that hears it (Gemma-4 e4b's audio tower), beside
// another client's picture.
TEST(multi_chat_stage, sound_rides_a_request)
{
  const char* model = std::getenv("VPIPE_GEMMA4_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0 || !has_tool_("say")) { return; }
  const string speech = tmp_path_("vpipe-ut-mc-speech.aiff");
  ASSERT_TRUE(std::system(("say -o '" + speech
                           + "' 'The secret word is pineapple.'")
                              .c_str()) == 0);
  const string red = write_ppm_("vpipe-ut-mc-red3.ppm", 220, 20, 20);
  const Run r = run_(
      model, mc_cfg_(),
      {obj_({{"request", s_("s")},
             {"text", arr_({part_("audio", "path", speech),
                            s_("What is the secret word? One word.")})},
             {"max_new_tokens", FlexData::make_int(8)}}),
       obj_({{"request", s_("i")},
             {"text", arr_({part_("image", "path", red),
                            s_("What colour fills this picture? One "
                               "word.")})},
             {"max_new_tokens", FlexData::make_int(8)}})});
  ASSERT_TRUE(r.launched && r.replies.size() == 2);
  auto m = by_request_(r.replies);
  for (const char* k : {"s", "i"}) {
    std::printf("[multi_chat] gemma %s '%s' finish %s warnings %d\n", k,
                str_(m[k], "content").c_str(), str_(m[k], "finish").c_str(),
                (int)m[k].as_object().contains("warnings"));
  }
  EXPECT_TRUE(lower_(str_(m["s"], "content")).find("pineapple")
              != string::npos);
  EXPECT_TRUE(lower_(str_(m["i"], "content")).find("red")
              != string::npos);
}

// ---- the plan -------------------------------------------------------------

// What a launch books -- the model's run arena (its page pool, every
// context's state, a batched step) and the vision tower's encode -- against
// the device's growth over a run of every kind: clients batched, agents
// fanned out, pictures and a video. The model is loaded first with the
// stage's spec, so the stage is handed it and only the run grows.
TEST(multi_chat_stage, a_run_allocates_what_it_books)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  const string red = write_ppm_("vpipe-ut-mc-bk-red.ppm", 220, 20, 20,
                                640, 480);
  const string blue = write_ppm_("vpipe-ut-mc-bk-blue.ppm", 20, 40, 220,
                                 512, 512);
  string clip;
  if (has_tool_("ffmpeg")) {
    clip = tmp_path_("vpipe-ut-mc-bk-clip.mp4");
    const string cmd =
        "ffmpeg -y -loglevel error -f lavfi -i "
        "color=c=red:s=320x240:d=4:r=8 -pix_fmt yuv420p '" + clip + "'";
    if (std::system(cmd.c_str()) != 0) { clip.clear(); }
  }
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mc != nullptr && mgr != nullptr);
  if (mc == nullptr || mgr == nullptr) { return; }
  (void)mc->memory_budget_settled(15000);
  genai::LoadSpec spec;
  spec.hf_dir = model;
  spec.compute_dtype = "f16";
  spec.page_tokens = 64;
  spec.max_pages = 512;
  auto held = mgr->load(spec);
  ASSERT_TRUE(held && held->valid());
  if (!held || !held->valid()) { return; }

  vector<FlexData> reqs;
  for (int i = 0; i < 12; ++i) {
    reqs.push_back(obj_({{"request", s_("t" + std::to_string(i))},
                         {"context", s_("k" + std::to_string(i))},
                         {"text", s_("Count from " + std::to_string(i) +
                                     " upward, in words.")},
                         {"max_new_tokens", FlexData::make_int(24)}}));
  }
  reqs.push_back(obj_({{"request", s_("ag")},
                       {"agents", arr_({s_("Name a fruit."),
                                        s_("Name a colour."),
                                        s_("Name an animal.")})},
                       {"text", s_("Three small questions.")},
                       {"max_new_tokens", FlexData::make_int(12)}}));
  reqs.push_back(obj_({{"request", s_("p1")},
                       {"text", arr_({part_("image", "path", red),
                                      s_("What colour? One word.")})},
                       {"max_new_tokens", FlexData::make_int(8)}}));
  reqs.push_back(obj_({{"request", s_("p2")},
                       {"text", arr_({part_("image", "path", blue),
                                      part_("image", "path", red),
                                      s_("Two colours? Two words.")})},
                       {"max_new_tokens", FlexData::make_int(8)}}));
  // a large picture: 4096 rows of the tower in one prefill
  const string big = write_ppm_("vpipe-ut-mc-bk-big.ppm", 30, 160, 40,
                                2048, 2048);
  reqs.push_back(obj_({{"request", s_("p3")},
                       {"text", arr_({part_("image", "path", big),
                                      s_("What colour? One word.")})},
                       {"max_new_tokens", FlexData::make_int(8)}}));
  if (!clip.empty()) {
    reqs.push_back(obj_({{"request", s_("v")},
                         {"text", arr_({part_("video", "path", clip),
                                        s_("What colour? One word.")})},
                         {"max_new_tokens", FlexData::make_int(8)}}));
  }
  const size_t n_req = reqs.size();

  Pipeline pl("multi-chat-plan", &sess);
  auto src = make_unique<RequestSource>(&sess, "req", vector<InEdge>{},
                                        FlexData::make_object());
  src->allocate_oports(1);
  src->requests = std::move(reqs);
  auto* srcp = static_cast<RequestSource*>(pl.insert_stage(std::move(src)));
  FlexData cfg = mc_cfg_();
  cfg.as_object().insert_or_assign("hf_dir", s_(model));
  auto* chat = static_cast<MultiChatStage*>(pl.insert_stage(
      make_unique<MultiChatStage>(&sess, "chat", vector<InEdge>{{srcp, 0}},
                                  std::move(cfg))));
  auto* rep = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
      &sess, "rep", vector<InEdge>{{chat, 0}}, FlexData::make_object())));
  (void)pl.insert_stage(make_unique<Sink>(
      &sess, "str", vector<InEdge>{{chat, 1}}, FlexData::make_object()));

  size_t booked = 0;
  for (const auto& c : chat->declare_resources()) {
    size_t b = 0;
    if (c.kind == model_memory::kScratchKind &&
        model_memory::scratch_key_parts(c.key, nullptr, &b)) {
      std::printf("[multi_chat] booked %s\n", c.key.c_str());
      booked += b;
    }
  }
  const size_t alloc0 = mc->memory_budget().allocated;
  std::atomic<size_t> peak{alloc0};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  PipelineRuntime rt(&pl, &sess);
  const bool launched = rt.launch();
  if (launched) { rt.wait_idle(); }
  const long widest = chat->widest_step();
  rt.stop();
  done.store(true);
  sampler.join();
  ASSERT_TRUE(launched);
  const auto replies = rep->take();
  ASSERT_TRUE(replies.size() == n_req);
  const size_t top = std::max(peak.load(), mc->memory_budget().allocated);
  const size_t grew = top > alloc0 ? top - alloc0 : 0;
  const size_t after = mc->memory_budget().allocated;
  // the booking's own terms at the contexts this run held: the run's
  // shape, not the worst case's slack
  size_t vision = 0;
  for (const auto& c : chat->declare_resources()) {
    size_t b = 0;
    string label;
    if (c.kind == model_memory::kScratchKind &&
        model_memory::scratch_key_parts(c.key, &label, &b) &&
        label.rfind("vision:", 0) == 0) {
      vision += b;
    }
  }
  const int held_ctx = chat->most_contexts();
  const size_t at_run = chat->run_bytes(held_ctx) + vision;
  std::printf("[multi_chat] %d contexts held (booked %d): %.1f MB at "
              "them\n", held_ctx, chat->booked_contexts(),
              at_run / 1048576.0);
  EXPECT_TRUE(held_ctx > 0 && held_ctx <= chat->booked_contexts());
  // the attachments: booked at least the most held at once, none held
  // once every reply is out
  std::printf("[multi_chat] attachments: %.2f MB held at most, %.2f MB "
              "booked (launch %.1f MB), %.2f MB after\n",
              chat->media_most() / 1048576.0,
              chat->media_booked() / 1048576.0,
              chat->media_launch_bytes() / 1048576.0,
              chat->media_held() / 1048576.0);
  EXPECT_TRUE(chat->media_most() > 0);
  EXPECT_TRUE(chat->media_booked() >= chat->media_most());
  EXPECT_TRUE(chat->media_held() == 0);
  EXPECT_TRUE(at_run >= grew);
  std::printf("[multi_chat] widest step %ld: the run grew %.1f MB past the "
              "load, booked %.1f MB (%.3fx); %.1f MB held after\n",
              widest, grew / 1048576.0, booked / 1048576.0,
              grew > 0 ? (double)booked / (double)grew : 0.0,
              (after > alloc0 ? after - alloc0 : 0) / 1048576.0);
  EXPECT_TRUE(grew > 0);
  EXPECT_TRUE(booked >= grew);
}

// max_contexts holds every context -- idle, running, agents: a request
// waits past it and agents start as others finish, each still answered.
TEST(multi_chat_stage, max_contexts_holds_every_context)
{
  const char* model = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  if (model == nullptr || *model == 0) { return; }
  FlexData cfg = mc_cfg_();
  cfg.as_object().insert_or_assign("max_contexts", FlexData::make_int(3));
  vector<FlexData> reqs = {
      obj_({{"request", s_("ag")},
            {"agents", arr_({s_("Name a fruit."), s_("Name a colour."),
                             s_("Name an animal."), s_("Name a tree.")})},
            {"text", s_("Four small questions.")},
            {"max_new_tokens", FlexData::make_int(10)}})};
  for (int i = 0; i < 3; ++i) {
    reqs.push_back(obj_({{"request", s_("t" + std::to_string(i))},
                         {"text", s_("Say the number " + std::to_string(i) +
                                     " in words.")},
                         {"max_new_tokens", FlexData::make_int(8)}}));
  }
  const Run r = run_(model, std::move(cfg), std::move(reqs));
  ASSERT_TRUE(r.launched && r.replies.size() == 4);
  auto m = by_request_(r.replies);
  std::printf("[multi_chat] max_contexts 3: %d held at most\n", r.most_ctx);
  EXPECT_TRUE(r.most_ctx > 0 && r.most_ctx <= 3);
  const FlexData ag = m["ag"];
  ASSERT_TRUE(ag.as_object().contains("agents"));
  const FlexData as = ag.as_object().at("agents");
  EXPECT_TRUE(as.as_array().size() == 4);
  for (size_t i = 0; i < as.as_array().size(); ++i) {
    const FlexData a = as.as_array()[i];
    std::printf("[multi_chat]   %s -> '%s' (%s)\n",
                str_(a, "task").c_str(), str_(a, "answer").c_str(),
                str_(a, "finish").c_str());
    // it ran (a stop or its budget), not "not run"
    EXPECT_TRUE(str_(a, "finish") != "error");
  }
  for (const char* k : {"t0", "t1", "t2"}) {
    EXPECT_TRUE(str_(m[k], "finish") == "stop");
  }
}

// SPECULATIVE DECODING UNDER CONCURRENT CLIENTS (env-gated:
// VPIPE_MULTI_CHAT_SPEC_MODEL, a model with a drafter -- an MTP head, a
// DFlash 2 drafter it carries; VPIPE_MULTI_CHAT_SPEC_DRAFT names a
// separate drafter). Each of N clients (VPIPE_MULTI_CHAT_SPEC_USERS,
// "1,2,3,4") sends its own prompt at once -- a slice of this file and a
// question about it, VPIPE_MULTI_CHAT_SPEC_CHARS long -- and decodes
// VPIPE_MULTI_CHAT_SPEC_TOKENS greedily. Every client's reply with the
// drafter, the turns interleaved round by round, is the reply its turn
// decodes alone one row at a time; the throughput of the forwards is
// printed for the plain batched step and the speculative rounds.
TEST(multi_chat_stage, speculative_turns_are_the_plain_ones)
{
  const char* model = std::getenv("VPIPE_MULTI_CHAT_SPEC_MODEL");
  if (model == nullptr || *model == 0) { return; }
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  // Every arm runs ONE decode route. Muse Glimmer used to decode on the
  // matrix units only while a drafter was attached, so the reference (no
  // drafter) summed on the ALU tiles and a near tie landed apart from the
  // speculative arm (MEASURED, M5 Ultra: the Go prompt's "`httptest`" /
  // "`net/http/httptest`" at char 163, every run alike; on one route, 4
  // of 4). It now takes the matrix units whatever is attached
  // (MetalMuseGlimmerModel::nax_rows_; VPIPE_MUSE_NAX_ROWS=0 moves every
  // arm to the ALU tiles together).
  auto env_int = [](const char* k, int d) {
    const char* e = std::getenv(k);
    return e != nullptr && *e != 0 ? std::atoi(e) : d;
  };
  const int tokens = env_int("VPIPE_MULTI_CHAT_SPEC_TOKENS", 256);
  const int chars = env_int("VPIPE_MULTI_CHAT_SPEC_CHARS", 6000);
  vector<int> users;
  {
    const char* e = std::getenv("VPIPE_MULTI_CHAT_SPEC_USERS");
    string u = e != nullptr && *e != 0 ? e : "1,2,3,4";
    size_t at = 0;
    while (at < u.size()) {
      const size_t c = u.find(',', at);
      users.push_back(std::atoi(u.substr(at, c - at).c_str()));
      if (c == string::npos) { break; }
      at = c + 1;
    }
  }
  int most = 0;
  for (int n : users) { most = std::max(most, n); }
  // the prompts: distinct slices of this file, each with its question
  string src;
  {
    // (VPIPE_MULTI_CHAT_SPEC_TEXT names another file: a box without
    // this source tree)
    const char* tf = std::getenv("VPIPE_MULTI_CHAT_SPEC_TEXT");
    FILE* f = std::fopen(tf != nullptr && *tf != 0 ? tf : __FILE__, "rb");
    ASSERT_TRUE(f != nullptr);
    if (f == nullptr) { return; }
    char b[4096];
    size_t k;
    while ((k = std::fread(b, 1, sizeof(b), f)) > 0) { src.append(b, k); }
    std::fclose(f);
  }
  const char* asks[] = {
      "Explain what this code does, function by function.",
      "List every test in this code and what each one checks.",
      "Rewrite the first function in this code in Python.",
      "Find possible bugs in this code and explain them.",
  };
  // VPIPE_MULTI_CHAT_SPEC_ASKS: the questions, '|' between (with
  // VPIPE_MULTI_CHAT_SPEC_CHARS=0, asked alone: a coding task, say)
  vector<string> ask_list(asks, asks + 4);
  if (const char* e = std::getenv("VPIPE_MULTI_CHAT_SPEC_ASKS")) {
    ask_list.clear();
    string u = e;
    size_t at = 0;
    while (at <= u.size()) {
      const size_t c = u.find('|', at);
      ask_list.push_back(u.substr(at, c == string::npos ? string::npos
                                                        : c - at));
      if (c == string::npos) { break; }
      at = c + 1;
    }
  }
  auto requests = [&](int n) {
    vector<FlexData> r;
    for (int i = 0; i < n; ++i) {
      const size_t off = (size_t)i * (src.size() / (size_t)std::max(most, 1));
      const string piece = src.substr(std::min(off, src.size()),
                                      (size_t)chars);
      const string& ask = ask_list[(size_t)i % ask_list.size()];
      r.push_back(obj_({{"request", s_("u" + std::to_string(i))},
                        {"text", s_(chars > 0 ? "```cpp\n" + piece +
                                                    "\n```\n\n" + ask
                                              : ask)},
                        {"max_new_tokens", FlexData::make_int(tokens)}}));
    }
    return r;
  };
  auto cfg = [&](const char* specm, int batch) {
    FlexData c = obj_({{"max_pages", FlexData::make_int(1024)},
                       {"compute_dtype", s_("f16")},
                       {"speculative", s_(specm)},
                       {"max_batch", FlexData::make_int(batch)}});
    if (const char* d = std::getenv("VPIPE_MULTI_CHAT_SPEC_DRAFT")) {
      c.as_object().insert_or_assign("draft_model", s_(d));
    }
    // VPIPE_MULTI_CHAT_SPEC_CONTEXTS / _PICTURE_TOKENS: the stage's
    // max_contexts / max_picture_tokens (a small box's settings)
    if (const int n = env_int("VPIPE_MULTI_CHAT_SPEC_CONTEXTS", 0); n > 0) {
      c.as_object().insert_or_assign("max_contexts", FlexData::make_int(n));
    }
    if (const int n = env_int("VPIPE_MULTI_CHAT_SPEC_PICTURE_TOKENS", 0);
        n > 0) {
      c.as_object().insert_or_assign("max_picture_tokens",
                                     FlexData::make_int(n));
    }
    // VPIPE_MULTI_CHAT_HOST_CFG: further stage keys as a host sets them
    // (a JSON object: memory_limit_mb, expert_cache_mb, ...)
    if (const char* j = std::getenv("VPIPE_MULTI_CHAT_HOST_CFG")) {
      const FlexData extra = FlexData::from_json(j);
      if (extra.is_object()) {
        for (const auto& [k, v] : extra.as_object()) {
          c.as_object().insert_or_assign(k, v);
        }
      }
    }
    // VPIPE_MULTI_CHAT_SPEC_EFFORT: the reasoning effort (off: answers
    // alone, where a rewrite copies most of what it was given)
    if (const char* e = std::getenv("VPIPE_MULTI_CHAT_SPEC_EFFORT")) {
      c.as_object().insert_or_assign("reasoning_effort", s_(e));
    }
    // VPIPE_MULTI_CHAT_SPEC_PREFILL_CHUNK: the rows a prefill step takes
    // (a prompt cut at other places prefills other bits: make it hold
    // every prompt whole where a reply near a tie must match)
    if (const char* e = std::getenv("VPIPE_MULTI_CHAT_SPEC_PREFILL_CHUNK")) {
      c.as_object().insert_or_assign("prefill_chunk",
                                     FlexData::make_int(std::atoi(e)));
    }
    return c;
  };
  auto report = [](const char* what, int n, const Run& r) {
    const auto& t = r.tp;
    std::printf("[multi-chat spec] %s, %d client(s): prefill %ld tokens "
                "in %.2f s (%.0f tok/s), decode %ld tokens in %.2f s "
                "(%.1f tok/s)", what, n, t.prefill_tokens, t.prefill_s,
                t.prefill_s > 0 ? t.prefill_tokens / t.prefill_s : 0.0,
                t.decode_tokens, t.decode_s,
                t.decode_s > 0 ? t.decode_tokens / t.decode_s : 0.0);
    if (r.sc.rounds > 0) {
      std::printf("; %s %ld rounds, %.2f tokens a round, %ld/%ld drafts "
                  "kept, %ld fallback(s)", r.drafter.c_str(), r.sc.rounds,
                  (double)r.sc.tokens / (double)r.sc.rounds,
                  r.sc.accepted, r.sc.drafted, r.sc.fallbacks);
    }
    std::printf("\n");
    std::fflush(stdout);
  };
  // the reference: every turn decoded one row at a time, no drafter
  Run ref = run_(model, cfg("off", 1), requests(most));
  ASSERT_TRUE(ref.launched && (int)ref.replies.size() == most);
  if (!ref.launched || (int)ref.replies.size() != most) { return; }
  report("reference (plain, one row a step)", most, ref);
  auto refm = by_request_(ref.replies);
  for (int n : users) {
    Run plain = run_(model, cfg("off", 16), requests(n));
    EXPECT_TRUE(plain.launched && (int)plain.replies.size() == n);
    report("plain batched", n, plain);
    // the batched step against each turn alone too (printed, not held)
    for (const auto& r : plain.replies) {
      const string id = str_(r, "request");
      const string a = str_(r, "content"), b = str_(refm[id], "content");
      if (a != b) {
        size_t k = 0;
        while (k < a.size() && k < b.size() && a[k] == b[k]) { ++k; }
        std::printf("[multi-chat spec] plain batched %s differs at char "
                    "%zu\n", id.c_str(), k);
      }
    }
    Run sp = run_(model, cfg("on", 16), requests(n));
    EXPECT_TRUE(sp.launched && (int)sp.replies.size() == n);
    report("speculative", n, sp);
    EXPECT_TRUE(!sp.drafter.empty() && sp.sc.rounds > 0);
    EXPECT_TRUE(sp.sc.fallbacks == 0);
    // token-exact against each turn decoded alone
    int same = 0;
    for (const auto& r : sp.replies) {
      const string id = str_(r, "request");
      const string a = str_(r, "content"), b = str_(refm[id], "content");
      if (a == b && int_(r, "decoded") == int_(refm[id], "decoded")) {
        ++same;
      } else {
        size_t k = 0;
        while (k < a.size() && k < b.size() && a[k] == b[k]) { ++k; }
        std::printf("[multi-chat spec] %s differs at char %zu of %zu / "
                    "%zu (decoded %lld / %lld)\n", id.c_str(), k, a.size(),
                    b.size(), (long long)int_(r, "decoded"),
                    (long long)int_(refm[id], "decoded"));
        const size_t k0 = k > 60 ? k - 60 : 0;
        std::printf("  spec: ...%s\n  ref:  ...%s\n",
                    a.substr(k0, 100).c_str(), b.substr(k0, 100).c_str());
      }
    }
    std::printf("[multi-chat spec] %d client(s): %d of %d replies the "
                "reference's\n", n, same, n);
    EXPECT_TRUE(same == n);
  }
}

// What a SPECULATIVE launch books against the device's growth over its
// run (VPIPE_MULTI_CHAT_SPEC_MODEL + VPIPE_MULTI_CHAT_SPEC_DRAFT): several
// clients decoding together in rounds -- batched verifies, draft trees,
// context copy, a drafter cache per conversation. The model and its
// drafter are loaded first with the stage's spec, so only the run grows.
// Held to the launch's booking (what peers size by) and to the booking as
// revised at load.
TEST(multi_chat_stage, a_speculative_run_allocates_what_it_books)
{
  const char* model = std::getenv("VPIPE_MULTI_CHAT_SPEC_MODEL");
  const char* draft = std::getenv("VPIPE_MULTI_CHAT_SPEC_DRAFT");
  if (model == nullptr || *model == 0 || draft == nullptr || *draft == 0) {
    return;
  }
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  ::setenv("VPIPE_QWEN_PREFILL_AUTOTUNE", "0", 1);
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mc != nullptr && mgr != nullptr);
  if (mc == nullptr || mgr == nullptr) { return; }
  (void)mc->memory_budget_settled(15000);
  genai::LoadSpec spec;
  spec.hf_dir = model;
  spec.compute_dtype = "f16";
  spec.page_tokens = 64;
  spec.max_pages = 512;
  bag::set_text(spec.extra, genai::load_spec::kDraftDir, draft);
  bag::set_integer(spec.extra, genai::load_spec::kDraftBits, 8);
  auto held = mgr->load(spec);
  ASSERT_TRUE(held && held->valid());
  if (!held || !held->valid()) { return; }

  // four clients at once: coding questions, and a rewrite of code they
  // were given (a reply that copies)
  const string code =
      "int gcd(int a, int b) { while (b) { int t = a % b; a = b; b = t; }"
      " return a; }\nint lcm(int a, int b) { return a / gcd(a, b) * b; }\n"
      "bool is_prime(int n) { if (n < 2) return false; for (int d = 2; "
      "d * d <= n; ++d) if (n % d == 0) return false; return true; }\n";
  const vector<string> asks = {
      "Write a Python function that merges two sorted lists, with a "
      "docstring and two tests.",
      "Write a C++ class for a fixed-size ring buffer with push, pop and "
      "size.",
      "Explain in three sentences what a hash map is.",
      code + "\nRewrite the code above with every variable renamed to a "
             "longer name. Output the complete code, nothing else."};
  vector<FlexData> reqs;
  for (size_t i = 0; i < asks.size(); ++i) {
    reqs.push_back(obj_({{"request", s_("s" + std::to_string(i))},
                         {"context", s_("c" + std::to_string(i))},
                         {"text", s_(asks[i])},
                         {"max_new_tokens", FlexData::make_int(192)}}));
  }
  const size_t n_req = reqs.size();
  Pipeline pl("multi-chat-spec-plan", &sess);
  auto src = make_unique<RequestSource>(&sess, "req", vector<InEdge>{},
                                        FlexData::make_object());
  src->allocate_oports(1);
  src->requests = std::move(reqs);
  auto* srcp = static_cast<RequestSource*>(pl.insert_stage(std::move(src)));
  FlexData cfg = mc_cfg_();
  cfg.as_object().insert_or_assign("hf_dir", s_(model));
  cfg.as_object().insert_or_assign("speculative", s_("on"));
  cfg.as_object().insert_or_assign("draft_model", s_(draft));
  cfg.as_object().insert_or_assign("max_batch", FlexData::make_int(16));
  auto* chat = static_cast<MultiChatStage*>(pl.insert_stage(
      make_unique<MultiChatStage>(&sess, "chat", vector<InEdge>{{srcp, 0}},
                                  std::move(cfg))));
  auto* rep = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
      &sess, "rep", vector<InEdge>{{chat, 0}}, FlexData::make_object())));
  (void)pl.insert_stage(make_unique<Sink>(
      &sess, "str", vector<InEdge>{{chat, 1}}, FlexData::make_object()));

  size_t booked = 0;
  vector<string> labels;
  for (const auto& c : chat->declare_resources()) {
    size_t b = 0;
    string label;
    if (c.kind == model_memory::kScratchKind &&
        model_memory::scratch_key_parts(c.key, &label, &b)) {
      std::printf("[multi_chat spec] booked %s\n", c.key.c_str());
      booked += b;
      labels.push_back(label);
    }
  }
  const size_t alloc0 = mc->memory_budget().allocated;
  std::atomic<size_t> peak{alloc0};
  std::atomic<bool> done{false};
  std::thread sampler([&] {
    while (!done.load()) {
      const size_t a = mc->memory_budget().allocated;
      if (a > peak.load()) { peak.store(a); }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });
  PipelineRuntime rt(&pl, &sess);
  const bool launched = rt.launch();
  if (launched) { rt.wait_idle(); }
  // the bookings as revised at load, before the stage lets them go
  size_t revised = 0;
  for (const auto& l : labels) { revised += mgr->declared_scratch(l); }
  const auto sc = chat->spec_counts();
  rt.stop();
  done.store(true);
  sampler.join();
  ASSERT_TRUE(launched);
  ASSERT_TRUE(rep->take().size() == n_req);
  const size_t top = std::max(peak.load(), mc->memory_budget().allocated);
  const size_t grew = top > alloc0 ? top - alloc0 : 0;
  std::printf("[multi_chat spec] %ld rounds, %.2f tokens a round: the run "
              "grew %.1f MB past the load; booked %.1f MB at launch "
              "(%.3fx), %.1f MB as revised (%.3fx)\n", sc.rounds,
              sc.rounds > 0 ? (double)sc.tokens / sc.rounds : 0.0,
              grew / 1048576.0, booked / 1048576.0,
              grew > 0 ? (double)booked / grew : 0.0, revised / 1048576.0,
              grew > 0 ? (double)revised / grew : 0.0);
  EXPECT_TRUE(sc.rounds > 0);
  EXPECT_TRUE(grew > 0);
  EXPECT_TRUE(booked >= grew);
  EXPECT_TRUE(revised >= grew);
}

// PREFILL THROUGHPUT (env-gated bench: VPIPE_MULTI_CHAT_PREFILL_MODEL).
// Each of N clients (VPIPE_MULTI_CHAT_PREFILL_CLIENTS, "1,4") sends a
// prompt of VPIPE_MULTI_CHAT_PREFILL_CHARS characters (this file repeated,
// or VPIPE_MULTI_CHAT_SPEC_TEXT) at once and decodes one token; printed:
// the prompts' tokens over the forwards' time, per `prefill_chunk`
// (VPIPE_MULTI_CHAT_PREFILL_CHUNKS, "1024,8192") and int8 tier
// (VPIPE_MULTI_CHAT_PREFILL_I8, "off,token"); VPIPE_MULTI_CHAT_PREFILL_NGRAM
// =1 holds an n-gram table in memory.
TEST(multi_chat_stage, prefill_bench)
{
  const char* model = std::getenv("VPIPE_MULTI_CHAT_PREFILL_MODEL");
  if (model == nullptr || *model == 0) { return; }
  ::setenv("VPIPE_QWEN_GQA_AUTOTUNE", "0", 1);
  auto list = [](const char* k, const char* d) {
    const char* e = std::getenv(k);
    const string u = e != nullptr && *e != 0 ? e : d;
    vector<string> out;
    size_t at = 0;
    while (at <= u.size()) {
      const size_t c = u.find(',', at);
      out.push_back(u.substr(at, c == string::npos ? string::npos : c - at));
      if (c == string::npos) { break; }
      at = c + 1;
    }
    return out;
  };
  const char* ce = std::getenv("VPIPE_MULTI_CHAT_PREFILL_CHARS");
  const size_t chars = ce != nullptr && *ce != 0 ? (size_t)std::atol(ce)
                                                 : (size_t)32000;
  string src;
  {
    const char* tf = std::getenv("VPIPE_MULTI_CHAT_SPEC_TEXT");
    FILE* f = std::fopen(tf != nullptr && *tf != 0 ? tf : __FILE__, "rb");
    ASSERT_TRUE(f != nullptr);
    if (f == nullptr) { return; }
    char b[4096];
    size_t k;
    while ((k = std::fread(b, 1, sizeof(b), f)) > 0) { src.append(b, k); }
    std::fclose(f);
  }
  const bool ngram = std::getenv("VPIPE_MULTI_CHAT_PREFILL_NGRAM") != nullptr;
  for (const string& nc : list("VPIPE_MULTI_CHAT_PREFILL_CLIENTS", "1,4")) {
    const int n = std::atoi(nc.c_str());
    vector<FlexData> reqs;
    for (int i = 0; i < n; ++i) {
      // a different prompt a client: the text from its own offset
      string p;
      size_t at = (size_t)i * 7919 % std::max<size_t>(src.size(), 1);
      while (p.size() < chars) {
        p += src.substr(at, chars - p.size());
        at = 0;
      }
      reqs.push_back(obj_({{"request", s_("p" + std::to_string(i))},
                           {"text", s_(p + "\n\nSummarize it.")},
                           {"max_new_tokens", FlexData::make_int(1)}}));
    }
    for (const string& ch : list("VPIPE_MULTI_CHAT_PREFILL_CHUNKS",
                                 "1024,8192")) {
      for (const string& tier : list("VPIPE_MULTI_CHAT_PREFILL_I8",
                                     "off,token")) {
        FlexData c = obj_({{"max_pages", FlexData::make_int(2048)},
                           {"compute_dtype", s_("f16")},
                           {"speculative", s_("off")},
                           {"prefill_chunk",
                            FlexData::make_int(std::atoi(ch.c_str()))}});
        if (tier != "off") {
          c.as_object().insert_or_assign("i8_prefill",
                                         FlexData::make_bool(true));
          c.as_object().insert_or_assign("i8_prefill_tier", s_(tier));
        }
        if (ngram) {
          c.as_object().insert_or_assign("ngram_resident",
                                         FlexData::make_bool(true));
        }
        // twice: the first run pays the tuners and first-use costs
        Run r;
        for (int rep = 0; rep < 2; ++rep) { r = run_(model, c, reqs); }
        EXPECT_TRUE(r.launched && (int)r.replies.size() == n);
        const auto& t = r.tp;
        std::printf("[multi-chat prefill] %d client(s), chunk %s, i8 %s: "
                    "%ld tokens in %.2f s (%.0f tok/s)\n", n, ch.c_str(),
                    tier.c_str(), t.prefill_tokens, t.prefill_s,
                    t.prefill_s > 0 ? t.prefill_tokens / t.prefill_s : 0.0);
        std::fflush(stdout);
      }
    }
  }
}

// ---- serving a host (multi-chat-host/1) ------------------------------------
//
// What a host that ran its turns through text-chat finds here: the memory
// keys, per-request speed / answer-only streaming / thinking mode, saving
// a context and reading it back, the stage's holdings in another launch's
// plan, cancel. VPIPE_MULTI_CHAT_HOST_MODEL names the model (else
// VPIPE_QWEN35_TEST_MODEL_PATH), VPIPE_MULTI_CHAT_HOST_DRAFT a DFlash
// drafter; VPIPE_MULTI_CHAT_HOST_CFG adds stage keys (a JSON object:
// memory_limit_mb, expert_cache_mb, ...).

namespace {

const char*
host_model_()
{
  const char* m = std::getenv("VPIPE_MULTI_CHAT_HOST_MODEL");
  if (m == nullptr || *m == 0) {
    m = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  }
  return m != nullptr && *m != 0 ? m : nullptr;
}

// The stage alone, its requests as commands, its stream and replies
// gathered.
struct HostRun {
  Session                     sess;
  Pipeline                    pl{"multi-chat-host", &sess};
  MultiChatStage*             chat = nullptr;
  Sink*                       rep = nullptr;
  Sink*                       str = nullptr;
  unique_ptr<PipelineRuntime> rt;

  bool
  start(FlexData cfg)
  {
    cfg.as_object().insert_or_assign("hf_dir", s_(host_model_()));
    if (!cfg.as_object().contains("compute_dtype")) {
      cfg.as_object().insert("compute_dtype", s_("f16"));
    }
    if (const char* d = std::getenv("VPIPE_MULTI_CHAT_HOST_DRAFT")) {
      cfg.as_object().insert_or_assign("draft_model", s_(d));
    }
    if (const char* j = std::getenv("VPIPE_MULTI_CHAT_HOST_CFG")) {
      const FlexData extra = FlexData::from_json(j);
      if (extra.is_object()) {
        for (const auto& [k, v] : extra.as_object()) {
          cfg.as_object().insert_or_assign(k, v);
        }
      }
    }
    chat = static_cast<MultiChatStage*>(pl.insert_stage(
        make_unique<MultiChatStage>(&sess, "chat", vector<InEdge>{},
                                    std::move(cfg))));
    rep = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
        &sess, "rep", vector<InEdge>{{chat, 0}}, FlexData::make_object())));
    str = static_cast<Sink*>(pl.insert_stage(make_unique<Sink>(
        &sess, "str", vector<InEdge>{{chat, 1}}, FlexData::make_object())));
    rt = make_unique<PipelineRuntime>(&pl, &sess);
    return rt->launch();
  }

  shared_ptr<StageCommand>
  send(const char* name, FlexData args)
  {
    return open_stage_command(*chat, name, std::move(args), {});
  }

  // A command's result, or {error} when it failed.
  FlexData
  ask(const char* name, FlexData args, int ms = 600000)
  {
    auto c = send(name, std::move(args));
    const auto state = c->wait(ms);
    if (state == CommandState::Replied) { return c->result(); }
    return obj_({{"error", s_(c->error().empty() ? string("no reply")
                                                 : c->error())}});
  }

  // Out-port 1's beats of `request`, in order.
  vector<FlexData>
  beats(const string& request)
  {
    vector<FlexData> v;
    for (const auto& b : str->take()) {
      if (str_(b, "request") == request) { v.push_back(b); }
    }
    return v;
  }

  ~HostRun()
  {
    if (rt) { rt->stop(); }
  }
};

string
joined_(const vector<FlexData>& beats)
{
  string s;
  for (const auto& b : beats) { s += str_(b, "text"); }
  return s;
}

string
trimmed_(string s)
{
  while (!s.empty() && isspace((unsigned char)s.back())) { s.pop_back(); }
  size_t i = 0;
  while (i < s.size() && isspace((unsigned char)s[i])) { ++i; }
  return s.substr(i);
}

}  // namespace

TEST(multi_chat_host, the_keys_are_checked)
{
  Session sess;
  {
    MultiChatStage st(&sess, "c", {},
                      obj_({{"hf_dir", s_("/tmp/x")},
                            {"memory_limit_mb", FlexData::make_int(20000)},
                            {"expert_cache_mb", FlexData::make_int(4000)},
                            {"stream_speed", FlexData::make_bool(true)},
                            {"stream_answer_only", FlexData::make_bool(true)},
                            {"mtp_model", s_("/tmp/mtp")},
                            {"vision_model", s_("/tmp/vis")},
                            {"wire_weights", FlexData::make_bool(false)}}));
    EXPECT_TRUE(st.config_error().empty());
    // nothing booked beside the model (no checkpoint there): the whole
    EXPECT_TRUE(st.model_limit_bytes_() == (size_t)20000 << 20);
  }
  {
    MultiChatStage st(&sess, "c", {},
                      obj_({{"hf_dir", s_("/tmp/x")},
                            {"memory_limit_mb", FlexData::make_int(-1)}}));
    EXPECT_TRUE(!st.config_error().empty());
  }
  {
    MultiChatStage st(&sess, "c", {},
                      obj_({{"hf_dir", s_("/tmp/x")},
                            {"far_memory", s_("nope")}}));
    EXPECT_TRUE(!st.config_error().empty());
  }
  // the host probes the feature
  EXPECT_TRUE(string(VPIPE_FEATURE_MULTI_CHAT_HOST) == "multi-chat-host/1");
  bool listed = false;
  for (auto f : host_features()) { listed |= f == "multi-chat-host/1"; }
  EXPECT_TRUE(listed);
}

// A standing holding (a graph still running) is declared again when
// another launch's plan drops every declaration, and is gone once
// withdrawn.
TEST(multi_chat_host, standing_holdings_outlive_another_launchs_plan)
{
  Session sess;
  auto* mgr = sess.services()->generative_model_manager();
  if (mgr == nullptr) { return; }
  const string dir = "/tmp/vpipe-standing-model";
  const size_t w = (size_t)5 << 30, a = (size_t)2 << 30;
  mgr->hold_standing("t", {{dir, w}}, {{"lm:" + dir, a}});
  mgr->clear_declarations();
  mgr->clear_scratch();
  EXPECT_TRUE(mgr->planned_weight_bytes(dir) == w);
  EXPECT_TRUE(mgr->declared_scratch("lm:" + dir) == a);
  EXPECT_TRUE(mgr->scratch_bytes(string()) >= a);
  EXPECT_TRUE(mgr->phase_footprint(string()) >= w);
  EXPECT_TRUE(mgr->standing_bytes() == w + a);
  // a launch declaring more of the same checkpoint: the larger counts
  mgr->declare_weights(dir, w * 2);
  EXPECT_TRUE(mgr->planned_weight_bytes(dir) == w * 2);
  mgr->drop_standing("t");
  mgr->clear_declarations();
  mgr->clear_scratch();
  EXPECT_TRUE(mgr->planned_weight_bytes(dir) == 0);
  EXPECT_TRUE(mgr->declared_scratch("lm:" + dir) == 0);
}

// Per request: the answer alone on the stream with the live speed, and
// another request beside it streaming as the stage's keys say.
TEST(multi_chat_host, a_request_streams_as_it_asks)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)}})));
  auto a = h.send("chat",
                  obj_({{"request", s_("a")}, {"context", s_("a")},
                        {"text", s_("What is 17 times 3? Answer in one "
                                    "short sentence.")},
                        {"disable_thinking", FlexData::make_bool(false)},
                        {"stream_speed", FlexData::make_bool(true)},
                        {"stream_answer_only", FlexData::make_bool(true)},
                        {"max_new_tokens", FlexData::make_int(2048)}}));
  auto b = h.send("chat",
                  obj_({{"request", s_("b")}, {"context", s_("b")},
                        {"text", s_("Name three colours.")},
                        {"disable_thinking", FlexData::make_bool(false)},
                        {"max_new_tokens", FlexData::make_int(2048)}}));
  ASSERT_TRUE(a->wait(600000) == CommandState::Replied);
  ASSERT_TRUE(b->wait(600000) == CommandState::Replied);
  const FlexData ra = a->result(), rb = b->result();
  const auto ba = h.beats("a"), bb = h.beats("b");
  const string sa = joined_(ba), sb = joined_(bb);
  std::printf("[multi_chat_host] a: %zu beats, stream '%s'\n", ba.size(),
              trimmed_(sa).c_str());
  std::printf("[multi_chat_host] a: record content '%s' (text %zu bytes)\n",
              trimmed_(str_(ra, "content")).c_str(),
              str_(ra, "text").size());
  // the record keeps the reasoning; the stream carries the answer alone
  const bool thought =
      str_(ra, "text").find(string(media_line::kThinkStart)) != string::npos;
  EXPECT_TRUE(thought && !trimmed_(str_(ra, "content")).empty());
  if (thought) {
    EXPECT_TRUE(sa.find(string(media_line::kThinkStart)) == string::npos);
    EXPECT_TRUE(sa.find(string(media_line::kThinkEnd)) == string::npos);
  }
  EXPECT_TRUE(trimmed_(sa) == trimmed_(str_(ra, "content")));
  // the speculative counts are the turn's own (0 with no drafter)
  EXPECT_TRUE(int_(ra, "spec_rounds") >= 0 && int_(ra, "drafted") >= 0 &&
              int_(ra, "accepted") <= int_(ra, "drafted"));
  std::printf("[multi_chat_host] a: %lld speculative rounds, %lld/%lld "
              "drafts kept\n", (long long)int_(ra, "spec_rounds"),
              (long long)int_(ra, "accepted"),
              (long long)int_(ra, "drafted"));
  // b streams everything, reasoning included, and no speed
  EXPECT_TRUE(trimmed_(sb) == trimmed_(str_(rb, "text")));
  bool b_speed = false;
  for (const auto& x : bb) { b_speed |= x.as_object().contains("speed"); }
  EXPECT_TRUE(!b_speed);
  // a's beats carry the speed: the prompt read, the decode's rate
  double prefill = -1, decode = -1, batch = -1;
  int beats_no_text = 0;
  for (const auto& x : ba) {
    if (!x.as_object().contains("speed")) { continue; }
    const FlexData sp = x.as_object().at("speed");
    const auto so = sp.as_object();
    if (so.contains("prefill_tps")) {
      prefill = so.at("prefill_tps").as_real(-1);
    }
    if (so.contains("decode_tps")) {
      decode = so.at("decode_tps").as_real(-1);
    }
    batch = std::max(batch, so.at("batch_decode_tps").as_real(-1));
    beats_no_text += str_(x, "text").empty();
  }
  std::printf("[multi_chat_host] a: prefill %.0f tok/s, decode %.1f tok/s, "
              "batch %.1f tok/s, %d beats of no text\n", prefill, decode,
              batch, beats_no_text);
  EXPECT_TRUE(prefill > 0 && decode > 0 && batch >= decode * 0.99);
  EXPECT_TRUE(ba.back().as_object().at("end_of_response").as_bool(false));
}

// The thinking mode per request, and a context kept to the mode its turns
// were rendered under.
TEST(multi_chat_host, thinking_per_request_keeps_contexts_apart)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)},
                            {"disable_thinking", FlexData::make_bool(true)}})));
  const FlexData on = h.ask(
      "chat", obj_({{"context", s_("t")},
                    {"text", s_("Is 91 a prime? One word.")},
                    {"disable_thinking", FlexData::make_bool(false)},
                    {"max_new_tokens", FlexData::make_int(512)}}));
  const FlexData off = h.ask(
      "chat", obj_({{"context", s_("u")},
                    {"text", s_("Is 91 a prime? One word.")},
                    {"max_new_tokens", FlexData::make_int(512)}}));
  std::printf("[multi_chat_host] thinking on: %zu bytes, content '%s'; "
              "off: %zu bytes, content '%s'\n", str_(on, "text").size(),
              trimmed_(str_(on, "content")).c_str(),
              str_(off, "text").size(),
              trimmed_(str_(off, "content")).c_str());
  const string think(media_line::kThinkStart);
  EXPECT_TRUE(str_(on, "text").find(think) != string::npos);
  // (a template with no "off" -- Muse Glimmer's -- thinks least there)
  EXPECT_TRUE(str_(on, "text") != str_(off, "text"));
  EXPECT_TRUE(str_(off, "text").find(think) == string::npos ||
              str_(on, "text").size() > str_(off, "text").size());
  // a follow-up of "t" under the stage's mode (thinking off) is refused...
  const FlexData mixed = h.ask(
      "chat", obj_({{"context", s_("t")}, {"text", s_("And 97?")}}));
  std::printf("[multi_chat_host] mixed: finish '%s' error '%s'\n",
              str_(mixed, "finish").c_str(), str_(mixed, "error").c_str());
  EXPECT_TRUE(str_(mixed, "finish") == "error");
  // ...and taken under its own
  const FlexData same = h.ask(
      "chat", obj_({{"context", s_("t")}, {"text", s_("And 97? One word.")},
                    {"disable_thinking", FlexData::make_bool(false)},
                    {"max_new_tokens", FlexData::make_int(512)}}));
  EXPECT_TRUE(str_(same, "finish") == "stop" ||
              str_(same, "finish") == "length");
  EXPECT_TRUE(int_(same, "reused") > 0);
}

// A context written out, let go and read back decodes on as if it had
// never left: its reply the one the same turns get kept.
TEST(multi_chat_host, a_saved_context_reads_back_as_it_was)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)},
                            {"disable_thinking", FlexData::make_bool(true)},
                            {"batch_invariant", FlexData::make_bool(true)}})));
  const string t1 = "My name is Ada and I keep three cats. Say hello.";
  const string t2 = "What is my name, and how many cats? One sentence.";
  auto turn = [&](const string& key, const string& text) {
    return h.ask("chat", obj_({{"context", s_(key)}, {"text", s_(text)},
                               {"max_new_tokens", FlexData::make_int(64)}}));
  };
  const FlexData k1 = turn("kept", t1), s1 = turn("saved", t1);
  EXPECT_TRUE(str_(k1, "text") == str_(s1, "text"));
  const string path = tmp_path_("multi-chat-saved.ctx");
  const FlexData before = h.ask("contexts", FlexData::make_object());
  const FlexData sv = h.ask(
      "save", obj_({{"context", s_("saved")}, {"path", s_(path)},
                    {"release", FlexData::make_bool(true)}}));
  std::printf("[multi_chat_host] saved %lld tokens in %lld bytes (%s)\n",
              (long long)int_(sv, "tokens"), (long long)int_(sv, "bytes"),
              str_(sv, "error").c_str());
  ASSERT_TRUE(int_(sv, "tokens") > 0 && int_(sv, "bytes") > 0);
  const FlexData after = h.ask("contexts", FlexData::make_object());
  const auto free_of = [](const FlexData& c) {
    return int_(c.as_object().at("pool"), "free_pages");
  };
  std::printf("[multi_chat_host] free pages %lld -> %lld after the "
              "release\n", (long long)free_of(before),
              (long long)free_of(after));
  EXPECT_TRUE(free_of(after) >= free_of(before));
  // gone from the tree
  bool held = false;
  const FlexData nodes = after.as_object().at("contexts");
  for (size_t i = 0; i < nodes.as_array().size(); ++i) {
    held |= str_(nodes.as_array()[i], "key") == "saved";
  }
  EXPECT_TRUE(!held);
  const FlexData rs = h.ask("restore", obj_({{"context", s_("saved")},
                                             {"path", s_(path)}}));
  std::printf("[multi_chat_host] restored %lld tokens (%s)\n",
              (long long)int_(rs, "tokens"), str_(rs, "error").c_str());
  ASSERT_TRUE(int_(rs, "tokens") == int_(sv, "tokens"));
  // a second restore under a held key is refused
  EXPECT_TRUE(!str_(h.ask("restore", obj_({{"context", s_("saved")},
                                          {"path", s_(path)}})),
                    "error").empty());
  const FlexData k2 = turn("kept", t2), s2 = turn("saved", t2);
  std::printf("[multi_chat_host] kept '%s'\n[multi_chat_host] read back "
              "'%s' (reused %lld)\n", trimmed_(str_(k2, "text")).c_str(),
              trimmed_(str_(s2, "text")).c_str(),
              (long long)int_(s2, "reused"));
  EXPECT_TRUE(str_(k2, "text") == str_(s2, "text"));
  EXPECT_TRUE(int_(s2, "reused") == int_(sv, "tokens"));
  std::remove(path.c_str());
}

// cancel ends a turn within a step, and its record says so.
TEST(multi_chat_host, cancel_ends_a_turn_within_a_step)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)},
                            {"disable_thinking", FlexData::make_bool(true)}})));
  auto c = h.send("chat", obj_({{"request", s_("long")},
                                {"text", s_("Write a long story about a "
                                            "lighthouse keeper.")},
                                {"max_new_tokens", FlexData::make_int(4000)}}));
  // wait for it to be decoding
  const auto t0 = chrono::steady_clock::now();
  while (h.beats("long").size() < 8
         && chrono::steady_clock::now() - t0 < chrono::seconds(300)) {
    std::this_thread::sleep_for(chrono::milliseconds(20));
  }
  const auto tc = chrono::steady_clock::now();
  const FlexData n = h.ask("cancel", obj_({{"request", s_("long")}}));
  ASSERT_TRUE(c->wait(60000) == CommandState::Replied);
  const double ms = chrono::duration<double, milli>(
      chrono::steady_clock::now() - tc).count();
  const FlexData r = c->result();
  std::printf("[multi_chat_host] cancelled %lld; record finish '%s' after "
              "%lld tokens, %.0f ms after the cancel\n",
              (long long)int_(n, "count"), str_(r, "finish").c_str(),
              (long long)int_(r, "decoded"), ms);
  EXPECT_TRUE(int_(n, "count") == 1);
  EXPECT_TRUE(str_(r, "finish") == "cancelled");
  EXPECT_TRUE(int_(r, "decoded") < 4000);
  EXPECT_TRUE(ms < 2000);
}

// While the graph runs, another launch's plan counts what it holds; the
// memory report names its buffers by use.
TEST(multi_chat_host, a_running_graph_counts_in_another_launch)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)},
                            {"disable_thinking", FlexData::make_bool(true)}})));
  (void)h.ask("chat", obj_({{"context", s_("m")}, {"text", s_("Hi.")},
                            {"max_new_tokens", FlexData::make_int(16)}}));
  auto* mgr = h.sess.services()->generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  const FlexData mem = h.ask("contexts", FlexData::make_object());
  const FlexData figs = mem.as_object().at("memory");
  std::printf("[multi_chat_host] the stage says: %s\n",
              figs.to_json().c_str());
  const size_t standing = mgr->standing_bytes();
  // under memory_limit_mb everything the stage books sits inside it
  const auto fig = [&](const char* k) {
    return figs.as_object().contains(k)
               ? (size_t)figs.as_object().at(k).as_int(0) : (size_t)0;
  };
  // the model's checkpoints, however they are claimed (a GGUF's files)
  EXPECT_TRUE(fig("weights") > 0 && fig("run") > 0);
  if (const size_t limit = fig("limit"); limit > 0) {
    const size_t all = fig("weights") + fig("draft_weights") + fig("run") +
                       fig("vision") + fig("media") + fig("spec");
    std::printf("[multi_chat_host] booked %zu MB within the %zu MB limit "
                "(weights as held %zu MB)\n", all >> 20, limit >> 20,
                fig("weights") >> 20);
    EXPECT_TRUE(all <= limit + (limit >> 6));
  }
  // another launch in the session: a graph of its own
  Pipeline pl2("other-lane", &h.sess);
  auto src = make_unique<RequestSource>(&h.sess, "req2", vector<InEdge>{},
                                        FlexData::make_object());
  src->allocate_oports(1);
  auto* srcp = static_cast<RequestSource*>(pl2.insert_stage(std::move(src)));
  (void)pl2.insert_stage(make_unique<Sink>(
      &h.sess, "sink2", vector<InEdge>{{srcp, 0}}, FlexData::make_object()));
  PipelineRuntime rt2(&pl2, &h.sess);
  ASSERT_TRUE(rt2.launch());
  rt2.wait_idle();
  const size_t weights = mgr->phase_footprint(string());
  const size_t scratch = mgr->scratch_bytes(string());
  std::printf("[multi_chat_host] standing %zu MB; the other launch's plan "
              "counts %zu MB of weights and %zu MB of arenas\n",
              standing >> 20, weights >> 20, scratch >> 20);
  EXPECT_TRUE(standing >= fig("weights") + fig("run"));
  EXPECT_TRUE(weights + scratch >= standing);
  rt2.stop();
  // the memory report: the model's bytes by use
  const FlexData rep = h.sess.memory_report();
  size_t kv = 0, weights_owned = 0, scratch_owned = 0, experts = 0;
  if (rep.as_object().contains("owned")) {
    const FlexData owned = rep.as_object().at("owned");
    for (size_t i = 0; i < owned.as_array().size(); ++i) {
      const FlexData e = owned.as_array()[i];
      const string use = str_(e, "use");
      const size_t b = (size_t)e.as_object().at("bytes").as_int(0);
      std::printf("[multi_chat_host] owned: %s / %s / %s: %zu MB\n",
                  str_(e, "dir").c_str(), str_(e, "kind").c_str(),
                  use.c_str(), b >> 20);
      (use == "kv" ? kv : use == "weights" ? weights_owned
                        : use == "experts" ? experts : scratch_owned) += b;
    }
  }
  EXPECT_TRUE(kv > 0 && weights_owned + experts > 0);
}

// `auto` loads no drafter where a MoE's expert cache holds under half its
// experts (a draft's rows read experts of their own); `on` still does.
TEST(multi_chat_host, auto_does_not_speculate_through_an_expert_cache)
{
  const char* model = host_model_();
  if (model == nullptr) { return; }
  HostRun h;
  ASSERT_TRUE(h.start(obj_({{"max_pages", FlexData::make_int(512)},
                            {"speculative", s_("auto")}})));
  const FlexData r = h.ask("chat", obj_({{"text", s_("Say hi.")},
                                         {"max_new_tokens",
                                          FlexData::make_int(16)}}));
  EXPECT_TRUE(str_(r, "finish") == "stop" || str_(r, "finish") == "length");
  const double share = h.chat->expert_share();
  const string d = h.chat->spec_drafter();
  std::printf("[multi_chat_host] the cache holds %.0f%% of the experts; "
              "speculating %d, drafter '%s', %lld rounds\n", share * 100,
              (int)h.chat->spec_allowed(), d.c_str(),
              (long long)int_(r, "spec_rounds"));
  EXPECT_TRUE(h.chat->spec_allowed() == (share >= 0.5));
  if (share < 0.5) {
    EXPECT_TRUE(d.empty() && int_(r, "spec_rounds") == 0);
  }
}
