// PCC serial Qwen4 decode. The verifier owns device state and the native Q6_K
// head. A committed input belongs to the session; its prediction is the next
// input and only enters the KV cache if another round consumes it.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace pcc::qwen4 {
enum class Round { ready, stopped, nonfinite, failed };

template<class Verifier, class Pool, class Prepare, class Check, class Publish, class HasRoom>
bool decode(Verifier& verifier, Pool pool, void* pool_user, std::int64_t& position,
            std::int32_t& input, std::vector<std::int32_t>& consumed, Prepare prepare,
            Check check, Publish publish, HasRoom has_room, std::string& error) {
    if (position < 0 || static_cast<std::size_t>(position) != consumed.size()) {
        error = "PCC decode position differs from committed token count";
        return false;
    }
    while (has_room()) {
        if (!prepare(input, position)) return false;
        std::int32_t prediction;
        if (!verifier.run(1, &input, position, pool, pool_user, &prediction, error)) return false;
        auto status = check(false);
        if (status == Round::failed) return false;
        if (status == Round::stopped) break;
        if (!verifier.commit(1, error)) return false;
        status = check(true);
        if (status == Round::nonfinite) break;
        consumed.push_back(input);
        ++position;
        input = prediction;
        if (!publish(prediction)) return false;
    }
    return true;
}
}
