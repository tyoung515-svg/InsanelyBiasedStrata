// UnbiasedStrata: the engine as a child process.
//
// The engines (`strata`, `strata-poly`) speak lines over stdin/stdout: `GEN <max_new> key=value... <id,id,...>` in,
// `T <id>` per token, `PP`, `RESUME`, `DONE ...`, `ERR ...` out, `STOP` to cancel, `QUIT` to end (docs/BACKENDS.md,
// "How a backend works"). This class owns one such child. It never blocks longer than the caller allows: the server
// loop polls it between tasks so a cancel from a disconnected client is seen within the poll interval.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strata_frontend {

#ifdef _WIN32
using engine_pid_t = unsigned long;

inline std::string quote_win_arg(const std::string & arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) {
        return arg;
    }
    std::string out = "\"";
    size_t backslashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            if (backslashes) {
                out.append(backslashes, '\\');
                backslashes = 0;
            }
            out.push_back(c);
        }
    }
    if (backslashes) {
        out.append(backslashes * 2, '\\');
    }
    out.push_back('"');
    return out;
}

inline std::string win32_err(DWORD code) {
    char * msg = nullptr;
    const DWORD n = ::FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), reinterpret_cast<LPSTR>(&msg), 0, nullptr);
    std::string s = (n && msg) ? std::string(msg, n) : ("error " + std::to_string(code));
    if (msg) {
        ::LocalFree(msg);
    }
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    return s;
}
#else
using engine_pid_t = pid_t;

// Reap a dead child: kill(pid, 0) would report a zombie as alive. The pid slot is shared with quit() on another
// thread (the supervisor polls this while a SIGTERM handler shuts down), so it is read once and cleared by
// compare-exchange. Nothing here or in quit() may pass a pid that is not > 0 to kill(): kill(-1, SIGKILL) kills every
// process the user owns (it took out two whole login sessions on 2026-10-17).
inline bool child_running(std::atomic<pid_t> & pid_slot, std::string & why) {
    pid_t pid = pid_slot.load();
    if (pid <= 0) {
        return false;
    }
    int status = 0;
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == 0 || (result < 0 && errno == EINTR)) {
        return true;
    }
    if (result < 0) {
        why = std::string("waitpid: ") + std::strerror(errno);
    } else if (WIFSIGNALED(status)) {
        why = "engine killed by signal " + std::to_string(WTERMSIG(status));
    } else if (WIFEXITED(status)) {
        why = "engine exited with code " + std::to_string(WEXITSTATUS(status));
    } else {
        why = "engine exited unexpectedly";
    }
    pid_slot.compare_exchange_strong(pid, -1);
    return false;
}
#endif

// One line from the engine, already classified.
struct EngineLine {
    enum Kind { NONE, TOKEN, PP, RESUME, REUSED, DONE, ERR, INFO, OTHER, EOF_ } kind = NONE;
    std::string raw;
    int32_t token = -1;
    // PP <done> <total> [<ms> <tok/s>]
    long long pp_done = 0, pp_total = 0;
    // RESUME <n> / REUSED <n>
    long long n = 0;
    // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> [<drafts_accepted> <drafts_offered> <reused> ...]
    long long produced = 0, prompt_n = 0, draft_accepted = 0, draft_offered = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;   // stop | length | cancel | nonfinite
    std::string message;  // ERR text
};

class Engine {
public:
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;
    ~Engine() { quit(); }

    // Spawn `executable` with `args` (args[0] is argv[0]). On POSIX must be called before any thread exists.
    bool start(const std::string & executable, const std::vector<std::string> & args, std::string & err) {
#ifdef _WIN32
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE to_child_r = INVALID_HANDLE_VALUE, to_child_w = INVALID_HANDLE_VALUE;
        HANDLE from_child_r = INVALID_HANDLE_VALUE, from_child_w = INVALID_HANDLE_VALUE;
        if (!::CreatePipe(&to_child_r, &to_child_w, &sa, 0) ||
            !::CreatePipe(&from_child_r, &from_child_w, &sa, 0)) {
            err = "CreatePipe: " + win32_err(::GetLastError());
            if (to_child_r != INVALID_HANDLE_VALUE) ::CloseHandle(to_child_r);
            if (to_child_w != INVALID_HANDLE_VALUE) ::CloseHandle(to_child_w);
            if (from_child_r != INVALID_HANDLE_VALUE) ::CloseHandle(from_child_r);
            if (from_child_w != INVALID_HANDLE_VALUE) ::CloseHandle(from_child_w);
            return false;
        }
        ::SetHandleInformation(to_child_w, HANDLE_FLAG_INHERIT, 0);
        ::SetHandleInformation(from_child_r, HANDLE_FLAG_INHERIT, 0);

        std::string cmdline;
        const bool is_py = executable.size() >= 3 && executable.substr(executable.size() - 3) == ".py";
        if (is_py) {
            const char * py = std::getenv("PYTHON");
            cmdline = quote_win_arg((py && *py) ? py : "python") + " -u " + quote_win_arg(executable);
            for (size_t i = 1; i < args.size(); ++i) {
                cmdline += ' ';
                cmdline += quote_win_arg(args[i]);
            }
        } else if (args.empty()) {
            cmdline = quote_win_arg(executable);
        } else {
            for (size_t i = 0; i < args.size(); ++i) {
                if (i) cmdline += ' ';
                cmdline += quote_win_arg(i == 0 ? executable : args[i]);
            }
        }
        std::vector<char> cmdbuf(cmdline.begin(), cmdline.end());
        cmdbuf.push_back('\0');

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = to_child_r;
        si.hStdOutput = from_child_w;
        si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);

        PROCESS_INFORMATION pi{};
        const BOOL ok = ::CreateProcessA(
            nullptr, cmdbuf.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
        ::CloseHandle(to_child_r);
        ::CloseHandle(from_child_w);
        if (!ok) {
            err = "CreateProcess(" + executable + "): " + win32_err(::GetLastError());
            ::CloseHandle(to_child_w);
            ::CloseHandle(from_child_r);
            return false;
        }
        ::CloseHandle(pi.hThread);
        {
            std::lock_guard<std::mutex> lk(proc_mu_);
            proc_handle_ = pi.hProcess;
        }
        pid_ = pi.dwProcessId;
        in_handle_ = to_child_w;
        out_handle_ = from_child_r;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            buf_.clear();
            eof_ = false;
        }
        alive_ = true;
        reader_thread_ = std::thread([this, h = out_handle_]() {
            char chunk[65536];
            DWORD n = 0;
            while (::ReadFile(h, chunk, sizeof(chunk), &n, nullptr) && n > 0) {
                {
                    std::lock_guard<std::mutex> lk(io_mu_);
                    buf_.append(chunk, (size_t) n);
                }
                io_cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                eof_ = true;
            }
            io_cv_.notify_all();
        });
        return true;
#else
        int to_child[2], from_child[2];
        if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
            err = std::string("pipe: ") + std::strerror(errno);
            return false;
        }
        const pid_t pid = ::fork();
        if (pid < 0) {
            err = std::string("fork: ") + std::strerror(errno);
            return false;
        }
        if (pid == 0) {
            ::dup2(to_child[0], STDIN_FILENO);
            ::dup2(from_child[1], STDOUT_FILENO);
            ::close(to_child[0]); ::close(to_child[1]); ::close(from_child[0]); ::close(from_child[1]);
            std::vector<char *> argv;
            for (const std::string & a : args) {
                argv.push_back(const_cast<char *>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(executable.c_str(), argv.data());
            std::fprintf(stderr, "unbiased-strata: could not start the engine %s: %s\n", executable.c_str(), std::strerror(errno));
            ::_exit(127);
        }
        pid_ = pid;
        ::close(to_child[0]);
        ::close(from_child[1]);
        in_fd_  = to_child[1];
        out_fd_ = from_child[0];
        alive_  = true;
        return true;
#endif
    }

    // Reads start-up lines until READY. Loading a model takes minutes; `timeout_s` bounds the wait (<= 0: forever).
    // `READY <max_context> [stop]`: the context the engine actually allocated (its VRAM plan may lower the request);
    // `stop` means it honours STOP mid-request. INFO lines land in `info`.
    bool wait_ready(std::string & err, int timeout_s = 0) {
        const int64_t deadline = timeout_s > 0 ? now_ms() + (int64_t) timeout_s * 1000 : 0;
        std::string line;
        while (true) {
            int wait_ms = 1000;
            if (deadline) {
                const int64_t left = deadline - now_ms();
                if (left <= 0) {
                    err = "the engine did not become ready within " + std::to_string(timeout_s) + " s";
                    return false;
                }
                wait_ms = (int) std::min<int64_t>(left, 1000);
            }
            const int rc = read_line(line, wait_ms);
            if (rc < 0) {
                err = "the engine exited before it was ready (its messages are above)";
                return false;
            }
            if (rc == 0) {
                continue;
            }
            if (line.rfind("READY", 0) == 0) {
                char stop[16] = {0};
                long long ctx = 0;
                std::sscanf(line.c_str(), "READY %lld %15s", &ctx, stop);
                max_context_ = ctx;
                can_stop_    = std::strcmp(stop, "stop") == 0;
                ready_       = true;
                return true;
            }
            if (line.rfind("INFO ", 0) == 0) {
                parse_info(line.substr(5));
                continue;
            }
            if (line.rfind("ERR", 0) == 0) {
                err = line.size() > 4 ? line.substr(4) : "the engine reported an error";
                return false;
            }
            if (line.rfind("FATAL", 0) == 0) {
                err = line;
                return false;
            }
            // anything else before READY is chatter on stdout; the engine's log is on stderr
        }
    }

    // Writes one request line. `header` is `GEN <max_new> key=value...` or `GENI <max_new> key=value... <file>`.
    bool send_request(const std::string & header, const std::vector<int32_t> & ids) {
        std::string req = header;
        req.reserve(header.size() + ids.size() * 7 + 2);
        req += ' ';
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) {
                req += ',';
            }
            req += std::to_string(ids[i]);
        }
        req += '\n';
        busy_ = true;
        return send(req);
    }

    // Asks the engine to end the current request. Its output continues until a DONE with finish=cancel.
    bool stop() {
        return send("STOP\n");
    }

    // One classified line, waiting at most `timeout_ms` (0: only what is buffered). Returns false on timeout.
    // kind == EOF_ when the engine closed its stdout (it exited).
    bool next_line(EngineLine & out, int timeout_ms) {
        std::string line;
        const int rc = read_line(line, timeout_ms);
        if (rc == 0) {
            return false;
        }
        out = EngineLine{};
        out.raw = line;
        if (rc < 0) {
            out.kind = EngineLine::EOF_;
            return true;
        }
        classify(line, out);
        if (out.kind == EngineLine::DONE || out.kind == EngineLine::ERR) {
            busy_ = false;
        }
        return true;
    }

    // One command between requests with a one-line reply whose first word is `reply_prefix` (`STATS`, `VRAM`).
    bool command(const std::string & line, const char * reply_prefix, std::string & reply, std::string & err, int timeout_ms = 5000) {
        if (!alive_) { err = "the engine is not running"; return false; }
        if (!send(line + "\n")) { err = "the engine is not running"; return false; }
        std::string got;
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const int64_t left = deadline - now_ms();
            if (left <= 0) { err = "no reply from the engine"; return false; }
            const int rc = read_line(got, (int) left);
            if (rc < 0) { err = "the engine exited"; return false; }
            if (rc == 0) { continue; }
            if (got.rfind(reply_prefix, 0) == 0) { reply = got; return true; }
            if (got.rfind("ERR", 0) == 0) { err = got.size() > 4 ? got.substr(4) : "the engine reported an error"; return false; }
        }
    }

    // Stop the engine: QUIT, up to 10 s for it to leave, then force-kill. Safe against reap_exit() on another thread.
    void quit() {
#ifdef _WIN32
        HANDLE proc = INVALID_HANDLE_VALUE;
        {
            std::lock_guard<std::mutex> lk(proc_mu_);
            proc = proc_handle_;
            proc_handle_ = INVALID_HANDLE_VALUE;
        }
        pid_.store(0);
        if (proc != INVALID_HANDLE_VALUE) {
            send("QUIT\n");
            if (in_handle_ != INVALID_HANDLE_VALUE) {
                ::CloseHandle(in_handle_);
                in_handle_ = INVALID_HANDLE_VALUE;
            }
            if (::WaitForSingleObject(proc, 10000) != WAIT_OBJECT_0) {
                ::TerminateProcess(proc, 1);
                ::WaitForSingleObject(proc, 5000);
            }
            ::CloseHandle(proc);
        }
        if (in_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(in_handle_);
            in_handle_ = INVALID_HANDLE_VALUE;
        }
        if (reader_thread_.joinable()) {
            reader_thread_.join();
        }
        if (out_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(out_handle_);
            out_handle_ = INVALID_HANDLE_VALUE;
        }
        alive_ = false;
#else
        // Take the pid out of the shared slot first: from here only this call owns the child, and kill() below
        // targets this positive local copy, never the slot (which reads -1 once the supervisor has reaped it).
        const pid_t pid = pid_.exchange(-1);
        if (pid > 0) {
            send("QUIT\n");
            int status = 0;
            pid_t reaped = 0;
            for (int i = 0; i < 100 && (reaped = ::waitpid(pid, &status, WNOHANG)) == 0; ++i) {
                ::usleep(100 * 1000);
            }
            if (reaped == 0) {   // still running; -1 means another thread already reaped it
                ::kill(pid, SIGKILL);
                ::waitpid(pid, &status, 0);
            }
        }
        if (in_fd_  >= 0) { ::close(in_fd_);  in_fd_  = -1; }
        if (out_fd_ >= 0) { ::close(out_fd_); out_fd_ = -1; }
        alive_ = false;
#endif
    }

    // Non-blocking: has the child exited? `why` names the signal or code.
    bool reap_exit(std::string & why) {
#ifdef _WIN32
        std::lock_guard<std::mutex> lk(proc_mu_);
        if (proc_handle_ == INVALID_HANDLE_VALUE) {
            alive_ = false;
            return true;
        }
        const DWORD w = ::WaitForSingleObject(proc_handle_, 0);
        if (w == WAIT_TIMEOUT) {
            return false;
        }
        if (w == WAIT_OBJECT_0) {
            DWORD code = 0;
            if (::GetExitCodeProcess(proc_handle_, &code)) {
                why = "engine exited with code " + std::to_string(code);
            } else {
                why = "engine exited unexpectedly";
            }
        } else {
            why = "WaitForSingleObject: " + win32_err(::GetLastError());
        }
        ::CloseHandle(proc_handle_);
        proc_handle_ = INVALID_HANDLE_VALUE;
        pid_.store(0);
        alive_ = false;
        return true;
#else
        if (child_running(pid_, why)) {
            return false;
        }
        alive_ = false;
        return true;
#endif
    }

    bool alive() const { return alive_; }
    bool busy()  const { return busy_; }
    bool ready() const { return ready_; }
    bool can_stop() const { return can_stop_; }
    long long max_context() const { return max_context_; }
    const std::map<std::string, std::string> & info() const { return info_; }
    engine_pid_t pid() const { return pid_.load(); }

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

private:
    bool send(const std::string & s) {
#ifdef _WIN32
        if (in_handle_ == INVALID_HANDLE_VALUE) {
            return false;
        }
        size_t off = 0;
        while (off < s.size()) {
            const DWORD want = (DWORD) std::min<size_t>(s.size() - off, 1u << 20);
            DWORD wrote = 0;
            if (!::WriteFile(in_handle_, s.data() + off, want, &wrote, nullptr) || wrote == 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) wrote;
        }
        return true;
#else
        if (in_fd_ < 0) {
            return false;
        }
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::write(in_fd_, s.data() + off, s.size() - off);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) n;
        }
        return true;
#endif
    }

    // 1: a line; 0: timeout; -1: EOF/error
    int read_line(std::string & line, int timeout_ms) {
#ifdef _WIN32
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        std::unique_lock<std::mutex> lk(io_mu_);
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (eof_) {
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    while (!line.empty() && line.back() == '\r') {
                        line.pop_back();
                    }
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            if (timeout_ms <= 0) {
                return 0;
            }
            if (io_cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
                if (buf_.find('\n') == std::string::npos && !eof_) {
                    return 0;
                }
            }
        }
#else
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (out_fd_ < 0) {
                return -1;
            }
            int wait = timeout_ms <= 0 ? 0 : (int) std::max<int64_t>(0, deadline - now_ms());
            struct pollfd pfd = { out_fd_, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, wait);
            if (pr < 0) {
                if (errno == EINTR) {
                    continue;
                }
                alive_ = false;
                return -1;
            }
            if (pr == 0) {
                return 0;
            }
            char chunk[65536];
            const ssize_t n = ::read(out_fd_, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                // EOF: the engine closed stdout. Hand out what is buffered without a newline, then -1.
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            buf_.append(chunk, (size_t) n);
        }
#endif
    }

    void parse_info(const std::string & kv) {
        size_t i = 0;
        while (i < kv.size()) {
            while (i < kv.size() && kv[i] == ' ') ++i;
            const size_t j = kv.find(' ', i);
            const std::string tok = kv.substr(i, j == std::string::npos ? std::string::npos : j - i);
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                info_[tok.substr(0, eq)] = tok.substr(eq + 1);
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
    }

    static void classify(const std::string & line, EngineLine & out) {
        if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
            out.kind  = EngineLine::TOKEN;
            out.token = (int32_t) std::atoi(line.c_str() + 2);
        } else if (line.rfind("DONE ", 0) == 0) {
            char finish[32] = {0};
            // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused> ...
            const int got = std::sscanf(line.c_str(), "DONE %lld %lld %lf %lf %31s %lld %lld %lld", &out.produced, &out.prompt_n,
                                        &out.prompt_ms, &out.decode_ms, finish, &out.draft_accepted, &out.draft_offered, &out.reused);
            out.kind   = EngineLine::DONE;
            out.finish = got >= 5 ? finish : "stop";
        } else if (line.rfind("PP ", 0) == 0) {
            out.kind = EngineLine::PP;
            std::sscanf(line.c_str(), "PP %lld %lld", &out.pp_done, &out.pp_total);
        } else if (line.rfind("RESUME ", 0) == 0) {
            out.kind = EngineLine::RESUME;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("REUSED ", 0) == 0) {
            out.kind = EngineLine::REUSED;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("ERR", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line.size() > 4 ? line.substr(4) : "the engine reported an error";
        } else if (line.rfind("FATAL", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line;
        } else if (line.rfind("INFO ", 0) == 0 || line.rfind("WARN ", 0) == 0) {
            out.kind = EngineLine::INFO;
        } else {
            out.kind = EngineLine::OTHER;
        }
    }

#ifdef _WIN32
    std::atomic<engine_pid_t> pid_{0};
    std::mutex proc_mu_;
    HANDLE proc_handle_ = INVALID_HANDLE_VALUE;
    HANDLE in_handle_   = INVALID_HANDLE_VALUE;
    HANDLE out_handle_  = INVALID_HANDLE_VALUE;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    bool eof_ = false;
    std::thread reader_thread_;
#else
    std::atomic<pid_t> pid_{-1};
    int in_fd_   = -1;
    int out_fd_  = -1;
#endif
    std::string buf_;
    std::atomic<bool> alive_{false};
    bool busy_      = false;
    bool ready_     = false;
    bool can_stop_  = false;
    long long max_context_ = 0;
    std::map<std::string, std::string> info_;
};

} // namespace strata_frontend
