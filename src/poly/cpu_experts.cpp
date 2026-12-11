// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <numeric>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifdef far
#    undef far
#  endif
#  ifdef near
#    undef near
#  endif
#  ifdef OUT
#    undef OUT
#  endif
#  ifdef IN
#    undef IN
#  endif
#endif

namespace strata::poly {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsPerDownTask = 16;
// About a millisecond of pause instructions before a worker sleeps; STRATA_WORKER_SPINS=N for another count (a
// laptop whose CPU is not the lane that matters cools down with a few hundred).
const int kSpinsBeforeSleep = [] {
    const char* v = std::getenv("STRATA_WORKER_SPINS");
    return v && std::atoi(v) >= 0 ? std::atoi(v) : 20000;
}();

// STRATA_CPU_CCD_LOCAL (default 0 = off; Windows only, and only on a CPU with at least two core complexes that share a
// last-level cache each, such as a Ryzen 9 9950X): the CPU-expert workers run on the second CCD through Windows CPU
// Sets, so the CPU's expert threads do not take cores or cache from the thread that drives the card.
//   1  the process and the calling thread stay on the first CCD; the workers (as many as the second CCD has threads,
//      at most `threads`) run on the second; the calling thread runs `meanwhile` (the card's part) while they work
//      and takes no task of its own.
//   2  the same placement, but the calling thread also takes tasks, and `threads - 1` workers are made.
//   3  every other worker is put on the first CCD, the rest on the second.
// Anything else (including no CCD pair found) leaves the threads where the system puts them.
// A speed toggle only: which thread computes a row does not change its value.
const int g_ccd_local = [] {
    const char* v = std::getenv("STRATA_CPU_CCD_LOCAL");
    return v && *v ? std::atoi(v) : 0;
}();

#ifdef _WIN32
struct WinCpuSetInfo {
    ULONG Size;
    ULONG Type;
    ULONG Id;
    WORD Group;
    BYTE LogicalProcessorIndex;
    BYTE CoreIndex;
    BYTE LastLevelCacheIndex;
    BYTE NumaNodeIndex;
    BYTE EfficiencyClass;
    BYTE AllFlags;
    BYTE Reserved[2];
    uint64_t AllocationTag;
};
static_assert(sizeof(WinCpuSetInfo) == 32, "SYSTEM_CPU_SET_INFORMATION size");

using FnGetSystemCpuSetInfo = BOOL(WINAPI*)(void*, ULONG, PULONG, HANDLE, ULONG);
using FnSetProcessDefaultCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);
using FnSetThreadSelectedCpuSets = BOOL(WINAPI*)(HANDLE, const ULONG*, ULONG);

struct WinCpuSetApi {
    FnGetSystemCpuSetInfo get_sys = nullptr;
    FnSetProcessDefaultCpuSets set_proc = nullptr;
    FnSetThreadSelectedCpuSets set_thread = nullptr;
    bool ok = false;
};

const WinCpuSetApi& win_cpu_set_api() {
    static const WinCpuSetApi api = [] {
        WinCpuSetApi a{};
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (k32) {
            a.get_sys = reinterpret_cast<FnGetSystemCpuSetInfo>(GetProcAddress(k32, "GetSystemCpuSetInformation"));
            a.set_proc =
                reinterpret_cast<FnSetProcessDefaultCpuSets>(GetProcAddress(k32, "SetProcessDefaultCpuSets"));
            a.set_thread =
                reinterpret_cast<FnSetThreadSelectedCpuSets>(GetProcAddress(k32, "SetThreadSelectedCpuSets"));
            a.ok = a.get_sys && a.set_proc && a.set_thread;
        }
        return a;
    }();
    return api;
}

struct CcdLayout {
    bool ok = false;
    std::vector<ULONG> main_ids;
    std::vector<ULONG> worker_ids;
};

CcdLayout discover_ccd_layout() {
    CcdLayout out{};
    const WinCpuSetApi& api = win_cpu_set_api();
    if (!api.ok) return out;
    ULONG needed = 0;
    std::vector<uint8_t> buf(8192);
    if (!api.get_sys(buf.data(), (ULONG) buf.size(), &needed, nullptr, 0)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || needed == 0) return out;
        buf.resize(needed);
        if (!api.get_sys(buf.data(), needed, &needed, nullptr, 0)) return out;
    }
    struct Group {
        WORD grp;
        BYTE llc;
        std::vector<ULONG> ids;
    };
    std::vector<Group> groups;
    for (ULONG off = 0; off + sizeof(WinCpuSetInfo) <= needed;) {
        WinCpuSetInfo info{};
        std::memcpy(&info, buf.data() + off, sizeof(info));
        if (info.Size < sizeof(WinCpuSetInfo) || off + info.Size > needed) break;
        if (info.Type == 0) {
            auto it = std::find_if(groups.begin(), groups.end(),
                                   [&](const Group& g) { return g.grp == info.Group && g.llc == info.LastLevelCacheIndex; });
            if (it == groups.end()) {
                groups.push_back(Group{info.Group, info.LastLevelCacheIndex, {info.Id}});
            } else {
                it->ids.push_back(info.Id);
            }
        }
        off += info.Size;
    }
    std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        return a.grp != b.grp ? a.grp < b.grp : a.llc < b.llc;
    });
    std::vector<Group> ccds;
    for (auto& g : groups) {
        if (g.ids.size() >= 4) ccds.push_back(std::move(g));
    }
    if (ccds.size() < 2) return out;
    out.main_ids = std::move(ccds[0].ids);
    out.worker_ids = std::move(ccds[1].ids);
    out.ok = true;
    return out;
}

const CcdLayout& ccd_layout() {
    static const CcdLayout layout = discover_ccd_layout();
    return layout;
}

std::atomic<int> g_ccd_active_pools{0};
#endif

// The card's part, which the calling thread runs while the workers compute (CCD_LOCAL 1), set by cpu_experts().
thread_local const std::function<void()>* tls_meanwhile = nullptr;

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

thread_local bool in_task = false;   // this thread is running a task of a batch

}  // namespace

Workers::Workers(int threads) {
    int spawn = std::max(0, threads - 1);
#ifdef _WIN32
    const bool use_ccd = g_ccd_local > 0 && threads > 1 && ccd_layout().ok;
    const CcdLayout& lay = ccd_layout();
    const WinCpuSetApi& api = win_cpu_set_api();
    if (use_ccd) {
        if (g_ccd_local == 1) {
            spawn = std::min(threads, (int) lay.worker_ids.size());
        } else {
            spawn = std::min(std::max(1, threads - 1), (int) lay.worker_ids.size());
        }
        if (g_ccd_local == 1 || g_ccd_local == 2) {
            api.set_proc(GetCurrentProcess(), lay.main_ids.data(), (ULONG) lay.main_ids.size());
            api.set_thread(GetCurrentThread(), lay.main_ids.data(), (ULONG) lay.main_ids.size());
            g_ccd_active_pools.fetch_add(1, std::memory_order_relaxed);
        }
    }
#endif
    try {
        for (int i = 0; i < spawn; ++i) {
            th_.emplace_back([this] { loop(); });
#ifdef _WIN32
            if (use_ccd) {
                const auto& wids = (g_ccd_local == 3 && (i & 1) == 0) ? lay.main_ids : lay.worker_ids;
                api.set_thread((HANDLE) th_.back().native_handle(), wids.data(), (ULONG) wids.size());
            }
#endif
        }
    } catch (...) {
        quit_.store(true);
        posted_.fetch_add(1);
        posted_.notify_all();
        for (auto& t : th_) {
            if (t.joinable()) t.join();
        }
#ifdef _WIN32
        if (use_ccd && (g_ccd_local == 1 || g_ccd_local == 2) &&
            g_ccd_active_pools.fetch_sub(1, std::memory_order_relaxed) == 1) {
            api.set_thread(GetCurrentThread(), nullptr, 0);
            api.set_proc(GetCurrentProcess(), nullptr, 0);
        }
#endif
        throw;
    }
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
#ifdef _WIN32
    // the last pool to go gives the process back its cores
    if ((g_ccd_local == 1 || g_ccd_local == 2) && !th_.empty() && ccd_layout().ok &&
        g_ccd_active_pools.fetch_sub(1, std::memory_order_relaxed) == 1) {
        const WinCpuSetApi& api = win_cpu_set_api();
        api.set_thread(GetCurrentThread(), nullptr, 0);
        api.set_proc(GetCurrentProcess(), nullptr, 0);
    }
#endif
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.
bool Workers::drain(Batch& b) {
    bool ran = false;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        b.left.fetch_sub(1, std::memory_order_release);
        ran = true;
    }
    return ran;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing users_ at zero for long.  When a batch has been posted since the worker last looked, it counts itself
// in users_ and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop() {
    int idle = 0;
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                users_.fetch_add(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                users_.fetch_sub(1);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (++idle < kSpinsBeforeSleep) {
            _mm_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) {
        if (tls_meanwhile) (*tls_meanwhile)();
        return;
    }
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task || th_.empty()) {
        if (tls_meanwhile) (*tls_meanwhile)();
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    // CCD_LOCAL 1: the calling thread stays off the workers' cores and runs the card's part instead of a task
    const bool skip_caller_drain =
#ifdef _WIN32
        (g_ccd_local == 1 && ccd_layout().ok);
#else
        false;
#endif
    auto wait_done = [&](bool clear_cur_first) {
        if (clear_cur_first) cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
        while (b.left.load(std::memory_order_acquire) != 0) _mm_pause();
        if (!clear_cur_first) cur_.store(nullptr);
        while (users_.load() != 0) _mm_pause();
    };
    if (skip_caller_drain) {
        if (tls_meanwhile) {
            try {
                (*tls_meanwhile)();
            } catch (...) {
                wait_done(false);
                throw;
            }
        }
        wait_done(false);
    } else {
        if (tls_meanwhile) (*tls_meanwhile)();
        drain(b);
        wait_done(true);
    }
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    init_once();
    for (const int type : {gu_type, d_type}) {
        const ggml_type_traits_cpu* t = traits(type);
        const ggml_type_traits_cpu* a = t && t->vec_dot ? traits(t->vec_dot_type) : nullptr;
        if (a == nullptr || a->from_float == nullptr) {
            err = "ggml-cpu has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % ggml_blck_size((ggml_type) type) || n % ggml_blck_size(t->vec_dot_type)) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int d_type, int n_embd,
                 int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile) {
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    // ggml's quantizers for the activations are scalar: microseconds a row, which on one thread kept the others
    // waiting, here and before the down products
    uint8_t* actp = act.data();
    const auto act_from = traits(tg->vec_dot_type)->from_float;
    workers.run(rows, [&](int t) { act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd); });

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int gu_tasks = (n_ff + kRowsPerTask - 1) / kRowsPerTask;
    // CCD_LOCAL 1: the calling thread runs `meanwhile` itself (Workers::run) instead of leaving it to task 0
    const bool caller_meanwhile =
#ifdef _WIN32
        (g_ccd_local == 1 && ccd_layout().ok && meanwhile != nullptr);
#else
        false;
#endif
    const int first = (meanwhile && !caller_meanwhile) ? 1 : 0;   // task 0, so it is taken at once
    struct MeanwhileGuard {
        explicit MeanwhileGuard(const std::function<void()>* m) { tls_meanwhile = m; }
        ~MeanwhileGuard() { tls_meanwhile = nullptr; }
    };
    {   // only this batch's run() may call it: the later batches have no card part to run
    const MeanwhileGuard mw_guard(caller_meanwhile ? meanwhile : nullptr);
    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int i0 = runp[t / gu_tasks], i1 = runp[t / gu_tasks + 1];
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * kRowsPerTask, r1 = std::min(n_ff, r0 + kRowsPerTask);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gate = e.gate + (size_t) r * gu_row;
            const uint8_t* up = e.up + (size_t) r * gu_row;
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                const uint8_t* a = actp + (size_t) experts[j].row * a_bytes;
                float g = 0.f, u = 0.f;
                tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                tg->vec_dot(n_embd, &u, 0, up, 0, a, 0, 1);
                if (gelu) {
                    hp[(size_t) j * n_ff + r] =
                        0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                    continue;
                }
                g = std::min(g, limit);
                u = std::clamp(u, -limit, limit);
                hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
            }
        }
    });
    }
    uint8_t* hqp = hq.data();
    const auto hq_from = traits(td->vec_dot_type)->from_float;
    workers.run(n, [&](int j) { hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff); });

    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> one;   // an output value of every use
        one.resize((size_t) n);
        float* s = one.data();
        const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
        for (int r = r0; r < r1; ++r) {
            for (int u = 0; u < n_run; ++u) {
                const uint8_t* down = experts[byp[runp[u]]].down + (size_t) r * d_row;
                for (int i = runp[u]; i < runp[u + 1]; ++i)
                    td->vec_dot(n_ff, s + byp[i], 0, down, 0, hqp + (size_t) byp[i] * h_bytes, 0, 1);
            }
            // a token's sum in the order its experts were given: the order it has in a call of its own
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r] = acc;
            }
        }
    });
}

}  // namespace strata::poly
