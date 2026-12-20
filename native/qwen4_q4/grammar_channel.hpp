#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace pcc::qwen4 {
// A local GEN caller may send one fresh allowed-token bitset per serial step.
// Socket names are opaque, per-request nonces. No paths or user grammar text
// are interpreted by the engine. A missing peer never enables free sampling.
class GrammarChannel {
    int fd_ = -1;
    std::vector<std::uint8_t> mask_;
    std::vector<float> bias_;

    bool receive(void* addr, size_t n) {
#ifdef __linux__
        return ::recv(fd_, addr, n, MSG_WAITALL) == static_cast<ssize_t>(n);
#else
        return false;
#endif
    }
    bool open_peer(const std::string& name) {
#ifdef __linux__
        if (name.size() != 32 || name.find_first_not_of("0123456789abcdef") != std::string::npos)
            return false;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        const std::string key = "pcc-mask-" + name;
        key.copy(addr.sun_path + 1, key.size());
        fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0) return false;
        timeval timeout{30, 0};
        if (setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            ::connect(fd_, reinterpret_cast<sockaddr*>(&addr),
                      offsetof(sockaddr_un, sun_path) + key.size() + 1))
            return false;
        ucred peer{};
        socklen_t size = sizeof(peer);
        return getsockopt(fd_, SOL_SOCKET, SO_PEERCRED, &peer, &size) == 0 && peer.uid == geteuid();
#else
        return false;
#endif
    }

public:
    GrammarChannel() = default;
    GrammarChannel(const GrammarChannel&) = delete;
    GrammarChannel& operator=(const GrammarChannel&) = delete;
    ~GrammarChannel() {
#ifdef __linux__
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    template<class Verifier>
    bool prepare(const std::string& name, size_t vocab, Verifier& ver, std::string& error) {
        if (name.empty()) return true;
        if (fd_ < 0 && !open_peer(name)) {
            error = "grammar peer unavailable";
            return false;
        }
        mask_.resize((vocab + 7) / 8);
        std::uint32_t bytes = 0;
        if (!receive(&bytes, sizeof(bytes)) || bytes != mask_.size() || !receive(mask_.data(), bytes)) {
            error = "invalid grammar mask";
            return false;
        }
        bias_.resize(vocab);
        bool any = false;
        for (size_t i = 0; i < vocab; ++i) {
            const bool allowed = mask_[i >> 3] & (1u << (i & 7));
            any |= allowed;
            bias_[i] = allowed ? 0.0f : -std::numeric_limits<float>::infinity();
        }
        if (!any) {
            error = "empty grammar mask";
            return false;
        }
        return ver.set_logit_bias(bias_, error);
    }

    bool accepted(std::int32_t id) {
        if (fd_ < 0) return true;
#ifdef __linux__
        char ack = 0;
        return id >= 0 && static_cast<size_t>(id) < bias_.size() && bias_[id] == 0.0f &&
               ::send(fd_, &id, sizeof(id), MSG_NOSIGNAL) == sizeof(id) &&
               receive(&ack, 1) && ack == 'Y';
#else
        return false;
#endif
    }
};
}
