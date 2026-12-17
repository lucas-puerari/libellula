// Standalone CPU benchmark. Build against the header matching libllama.
// PROMPT is text, or exact token IDs written as ids:1|2|3. MODE "default"
// keeps llama.cpp's own execution defaults (weight repacking, automatic
// flash attention). Any other or no MODE disables both. Keys and values are
// F32 in both modes. The last column lists each generated ID's logit.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <type_traits>
#include <sys/resource.h>
#include <llama.h>

using Clock = std::chrono::steady_clock;
static double seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

template <typename T> static void ids(const std::vector<T>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << '|';
        std::cout << v[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: llama-cpu MODEL PROMPT THREADS LIMIT [default]\n";
        return 2;
    }
    const int threads = std::stoi(argv[3]), limit = std::stoi(argv[4]);
    const bool defaults = argc == 6 && std::strcmp(argv[5], "default") == 0;
    const int context = 4096;
    if (threads < 1 || threads > 64 || limit < 1 || limit > context) return 2;
    const auto start = Clock::now();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::remove_pointer_t<decltype(mp.devices)> devices[] = {nullptr};
    mp.devices = devices;
    if (!defaults) mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prompt(context);
    int n = 0;
    if (std::strncmp(argv[2], "ids:", 4) == 0) {
        for (const char *p = argv[2] + 4; *p; ) {
            char *end = nullptr;
            const long id = std::strtol(p, &end, 10);
            if (end == p || id < 0 || id >= llama_vocab_n_tokens(vocab) || n == context) return 4;
            prompt[n++] = static_cast<llama_token>(id);
            p = *end == '|' ? end + 1 : end;
            if (*end && *end != '|') return 4;
        }
    } else {
        n = llama_tokenize(vocab, argv[2], std::strlen(argv[2]), prompt.data(), prompt.size(), true, false);
    }
    if (n <= 0 || n + limit - 1 > context) return 4;
    prompt.resize(n);
    auto cp = llama_context_default_params();
    // Reserve KV for this request only, like the other engines.
    cp.n_ctx = cp.n_batch = cp.n_ubatch = (n + limit + 255) / 256 * 256;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    if (!defaults) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;
    std::vector<llama_token> generated;
    std::vector<float> logits;
    const auto prefill = Clock::now();
    auto first = prefill, end = prefill;
    for (int step = 0; step < limit; ++step) {
        auto batch = step ? llama_batch_get_one(&generated.back(), 1)
                          : llama_batch_get_one(prompt.data(), n);
        if (llama_decode(ctx, batch)) return 6;
        auto scores = llama_get_logits_ith(ctx, -1);
        if (!scores) return 7;
        auto best = std::max_element(scores, scores + llama_vocab_n_tokens(vocab)) - scores;
        generated.push_back(best);
        logits.push_back(scores[best]);
        end = Clock::now();
        if (!step) first = end;
        if (llama_vocab_is_eog(vocab, best)) break;
    }
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    long long rss = usage.ru_maxrss;
#ifdef __linux__
    rss *= 1024;
#endif
    std::cout << "threads,prompt_ids,ids,ttft_s,prefill_tokens_s,decode_tokens_s,through_last_id_s,peak_rss_bytes,logits\n"
              << threads << ',';
    ids(prompt);
    std::cout << ',';
    ids(generated);
    std::cout << ',' << seconds(start, first) << ',' << n / seconds(prefill, first)
              << ',' << (generated.size() > 1 ? (generated.size()-1)/seconds(first,end) : 0.)
              << ',' << seconds(start, end) << ',' << rss << ',';
    std::cout.precision(9);
    ids(logits);
    std::cout << '\n';
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
