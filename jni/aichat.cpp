#include <jni.h>
#include <string>
#include <vector>
#include "llama.h"

static llama_model *model = nullptr;

extern "C" JNIEXPORT jboolean JNICALL
Java_com_ai_chat_LlamaBridge_load(JNIEnv *env, jclass, jstring jpath) {
    if (model) return JNI_TRUE;
    llama_backend_init();
    const char *path = env->GetStringUTFChars(jpath, nullptr);
    model = llama_model_load_from_file(path, llama_model_default_params());
    env->ReleaseStringUTFChars(jpath, path);
    return model ? JNI_TRUE : JNI_FALSE;
}

static jbyteArray bytes(JNIEnv *env, const std::string &s) {
    jbyteArray a = env->NewByteArray(s.size());
    env->SetByteArrayRegion(a, 0, s.size(), (const jbyte *) s.data());
    return a;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_ai_chat_LlamaBridge_generate(JNIEnv *env, jclass, jbyteArray in, jint maxTokens) {
    if (!model) return bytes(env, "Model not loaded");
    std::string prompt(env->GetArrayLength(in), '\0');
    env->GetByteArrayRegion(in, 0, prompt.size(), (jbyte *) &prompt[0]);

    const llama_vocab *vocab = llama_model_get_vocab(model);
    int n = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
    const int n_ctx = 2048;
    if (n <= 0 || n + maxTokens >= n_ctx) return bytes(env, "Message too long");
    std::vector<llama_token> tokens(n);
    llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), n, true, true);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return bytes(env, "Context error (low RAM?)");

    llama_sampler *smp = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smp, llama_sampler_init_penalties(64, 1.15f, 0.0f, 0.0f));
    llama_sampler_chain_add(smp, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smp, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smp, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string out;
    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    llama_token tok;
    for (int i = 0; i < maxTokens; i++) {
        if (llama_decode(ctx, batch) != 0) break;
        tok = llama_sampler_sample(smp, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char buf[256];
        int len = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (len > 0) out.append(buf, len);
        batch = llama_batch_get_one(&tok, 1);
    }
    llama_sampler_free(smp);
    llama_free(ctx);
    return bytes(env, out);
}
