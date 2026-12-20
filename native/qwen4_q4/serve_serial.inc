// Called after the prompt and the request's sampling and Loop state are ready.
// Preserve the shared GEN protocol so existing gateways can stream PCC tokens.
pcc::qwen4::GrammarChannel grammar_channel;
const bool pcc_serial = !pcc_grammar.empty() || (!draft_on && o.suffix_draft == 0 && o.lookup_chain == 0 &&
                        merge_T == 0 && !pl_ran && fol == nullptr);
if (pcc_serial && !cancelled) {
    using pcc::qwen4::Round;
    auto prepare = [&](int32_t input, int64_t position) {
        if (!grammar_channel.prepare(pcc_grammar, n_vocab, ver, err)) return false;
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        apply_pending(true);
        if (!adapt_tick(false)) { err = "adaptive expert refill failed"; return false; }
        if (hist_n > 0) {
            strata::kernels::penalty_rows(consumed.data() + pen_gen0, consumed.size() - pen_gen0,
                                         &input, 1, hist_n, hist_stage.data());
            const strata::core::OnDevice device(hist_dev);
            if (cudaMemcpy(d_hist, hist_stage.data(), hist_n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "penalty history upload failed";
                return false;
            }
        }
        if (kvg.on && position + 65 > kvg.cells && !kvg_ensure(position + 65, adapt_quiesce)) {
            err = "cannot grow the KV cache";
            return false;
        }
        return true;
    };
    auto check = [&](bool committed) {
        if (drive.d.failed) {
            err = drive.d.fail ? drive.d.fail : "expert pool failed";
            return Round::failed;
        }
        if (!committed && stop_skip && stop_req.load() &&
            strata::core::serve_skip_stopped_window(true, true, false, first_window, ver.commit_deferred())) {
            finish = "cancel";
            return Round::stopped;
        }
        if (committed && nonfinite_hit(ver, "PCC decode")) {
            finish = "nonfinite";
            return Round::nonfinite;
        }
        return Round::ready;
    };
    auto publish = [&](int32_t token) {
        if (!grammar_channel.accepted(token)) {
            err = "invalid constrained token or lost grammar peer";
            return false;
        }
        std::printf("T %d\n", (int)token);
        if (req_logprobs >= 0) emit_lp_line(ver, 0, token, req_logprobs, req_allowed);
        std::fflush(stdout);
        if (hold_on && token == req_hold_id) hold_on = false;
        if (dump_on) dump_ids.push_back(token);
        if (sfx_on) sfx.append(token);
        ++produced_n;
        ++rounds;
        first_window = false;
        strata::core::progress_beat();
        if (drive.d.fs) drive.d.fs->completed.fetch_add(1, std::memory_order_release);
        pcie_auto_step(req_pcie_frac);
        if (!drive.d.usage.empty() && !ajob && pending.empty() && rounds % o.adapt_iv(rounds - 1) == 0 &&
            !adapt(snapshot_usage())) { err = "adaptive expert refill failed"; return false; }
        if (std::find(o.eos_ids.begin(), o.eos_ids.end(), token) != o.eos_ids.end()) finish = "stop";
        else if (stop_req.load()) finish = "cancel";
        return true;
    };
    auto has_room = [&] { return produced_n < cap_now() && std::strcmp(finish, "length") == 0; };
    if (!pcc::qwen4::decode(ver, win_pool_fn, win_pool_user, p, x, consumed, prepare, check, publish, has_room, err)) {
        exit_if_gpu_fatal(err);
        std::printf("ERR %s\n", err.c_str());
        return 1;
    }
    if (!pcc_grammar.empty() && !ver.set_logit_bias(req_bias, err)) {
        std::printf("ERR could not clear grammar mask\n");
        return 1;
    }
    std::fprintf(stderr, "pcc qwen4: serial decode committed %lld tokens\n", (long long)produced_n);
}
