#pragma once

namespace strata::core {

int qwen4_logits_probe(int argc, char** argv, bool mtp = false);
int qwen4_greedy_probe(int argc, char** argv);
int qwen4_branch(int argc, char** argv);

} // namespace strata::core
