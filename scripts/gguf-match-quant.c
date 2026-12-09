// Quantize a BF16 GGUF so every tensor takes the type the same-named tensor has
// in a reference GGUF (for Handy++ Speech: the stock Qwen3-ASR-1.7B-Q8_0.gguf,
// which keeps norms, biases and the encoder convs in F32 and the rest in Q8_0).
// llama-quantize refuses the qwen3_asr architecture; this needs only Homebrew's
// ggml. Every metadata key of the input is kept; general.file_type is taken
// from the reference. An input whose alignment differs from the reference's
// is refused. The output is written to OUT.gguf.partial and renamed only once
// fully written and closed; on any error the partial is deleted and the exit
// status is non-zero.
//
//   cc -O2 -o /tmp/gguf-match-quant scripts/gguf-match-quant.c \
//     -I/opt/homebrew/opt/ggml/include -L/opt/homebrew/opt/ggml/lib \
//     -lggml-base -lggml -Wl,-rpath,/opt/homebrew/opt/ggml/lib
//   /tmp/gguf-match-quant dump FILE.gguf
//   /tmp/gguf-match-quant quant IN-BF16.gguf REFERENCE.gguf OUT.gguf
#include <ggml.h>
#include <gguf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct gguf_context *open_meta(const char *path, struct ggml_context **ctx) {
    struct gguf_init_params p = {.no_alloc = true, .ctx = ctx};
    struct gguf_context *g = gguf_init_from_file(path, p);
    if (!g) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    return g;
}

// The output being written, and its .partial path: deleted on any failure.
static FILE *out_file = NULL;
static char *partial_path = NULL;

static void fail(const char *what) {
    fprintf(stderr, "error: %s\n", what);
    if (out_file) fclose(out_file);
    if (partial_path) remove(partial_path);
    exit(1);
}

static void write_all(const void *buf, size_t n) {
    if (n && fwrite(buf, 1, n, out_file) != n) fail("write failed");
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "dump") == 0) {
        struct ggml_context *ctx = NULL;
        struct gguf_context *g = open_meta(argv[2], &ctx);
        int64_t n = gguf_get_n_kv(g);
        for (int64_t i = 0; i < n; i++) {
            const char *k = gguf_get_key(g, i);
            enum gguf_type t = gguf_get_kv_type(g, i);
            if (t == GGUF_TYPE_UINT32) printf("kv %s = %u\n", k, gguf_get_val_u32(g, i));
            else if (t == GGUF_TYPE_STRING) printf("kv %s = %.60s\n", k, gguf_get_val_str(g, i));
            else printf("kv %s (type %d)\n", k, t);
        }
        int64_t nt = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; i++) {
            const char *name = gguf_get_tensor_name(g, i);
            struct ggml_tensor *t = ggml_get_tensor(ctx, name);
            printf("t %s %s %lld %lld %lld %lld\n", name, ggml_type_name(t->type),
                   (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
        }
        return 0;
    }
    if (argc < 5 || strcmp(argv[1], "quant") != 0) {
        fprintf(stderr, "usage: q8 dump f | q8 quant in ref out\n");
        return 2;
    }
    struct ggml_context *ictx = NULL, *rctx = NULL;
    struct gguf_context *in = open_meta(argv[2], &ictx);
    struct gguf_context *ref = open_meta(argv[3], &rctx);

    // Tensor data offsets depend on the alignment: don't guess between two.
    if (gguf_get_alignment(in) != gguf_get_alignment(ref)) {
        fprintf(stderr, "alignment differs: input %zu, reference %zu\n",
                gguf_get_alignment(in), gguf_get_alignment(ref));
        return 1;
    }

    struct gguf_context *out = gguf_init_empty();
    gguf_set_kv(out, in);
    // match the reference's file type (Q8_0 = 7)
    int64_t ft = gguf_find_key(ref, "general.file_type");
    if (ft >= 0) gguf_set_val_u32(out, "general.file_type", gguf_get_val_u32(ref, ft));
    if (gguf_get_alignment(out) != gguf_get_alignment(in)) {
        fprintf(stderr, "output alignment %zu differs from input %zu\n",
                gguf_get_alignment(out), gguf_get_alignment(in));
        return 1;
    }

    int64_t nt = gguf_get_n_tensors(in);
    if (gguf_get_n_tensors(ref) != nt) { fprintf(stderr, "tensor count differs\n"); return 1; }
    // pass 1: build output tensors (metadata only) in a no-alloc context
    struct ggml_init_params cp = {.mem_size = ggml_tensor_overhead() * (nt + 8), .mem_buffer = NULL, .no_alloc = true};
    struct ggml_context *octx = ggml_init(cp);
    enum ggml_type *types = calloc(nt, sizeof(*types));
    if (!octx || !types) { fprintf(stderr, "out of memory\n"); return 1; }
    for (int64_t i = 0; i < nt; i++) {
        const char *name = gguf_get_tensor_name(in, i);
        struct ggml_tensor *it = ggml_get_tensor(ictx, name);
        struct ggml_tensor *rt = ggml_get_tensor(rctx, name);
        if (!rt) { fprintf(stderr, "tensor %s missing in reference\n", name); return 1; }
        for (int d = 0; d < 4; d++)
            if (it->ne[d] != rt->ne[d]) { fprintf(stderr, "shape mismatch %s\n", name); return 1; }
        enum ggml_type tt = rt->type;
        if (!(tt == it->type || tt == GGML_TYPE_Q8_0 || tt == GGML_TYPE_F16 || tt == GGML_TYPE_F32)) {
            fprintf(stderr, "unsupported target %s for %s\n", ggml_type_name(tt), name); return 1;
        }
        types[i] = tt;
        struct ggml_tensor *ot = ggml_new_tensor(octx, tt, 4, it->ne);
        ggml_set_name(ot, name);
        gguf_add_tensor(out, ot);
    }

    // Written to <out>.partial and renamed only once complete and closed.
    size_t plen = strlen(argv[4]) + sizeof(".partial");
    partial_path = malloc(plen);
    if (!partial_path) { fprintf(stderr, "out of memory\n"); return 1; }
    snprintf(partial_path, plen, "%s.partial", argv[4]);
    out_file = fopen(partial_path, "wb");
    if (!out_file) { perror(partial_path); free(partial_path); partial_path = NULL; return 1; }

    // header + metadata, then data
    size_t meta = gguf_get_meta_size(out);
    void *mbuf = malloc(meta);
    if (!mbuf) fail("out of memory");
    gguf_get_meta_data(out, mbuf);
    write_all(mbuf, meta);
    free(mbuf);

    FILE *fi = fopen(argv[2], "rb");
    if (!fi) fail("cannot reopen input");
    size_t in_data = gguf_get_data_offset(in);
    size_t align = gguf_get_alignment(out);
    size_t written = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char *name = gguf_get_tensor_name(in, i);
        struct ggml_tensor *it = ggml_get_tensor(ictx, name);
        size_t isz = ggml_nbytes(it);
        void *src = malloc(isz);
        if (!src) fail("out of memory");
        if (fseeko(fi, (off_t)(in_data + gguf_get_tensor_offset(in, i)), SEEK_SET) != 0 ||
            fread(src, 1, isz, fi) != isz)
            fail("short read of the input");
        int64_t ne = ggml_nelements(it);
        enum ggml_type tt = types[i];
        void *dst; size_t osz;
        if (tt == it->type) { dst = src; osz = isz; src = NULL; }
        else {
            float *f = malloc(ne * sizeof(float));
            if (!f) fail("out of memory");
            if (it->type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(src, f, ne);
            else if (it->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(src, f, ne);
            else if (it->type == GGML_TYPE_F32) memcpy(f, src, ne * sizeof(float));
            else fail("unsupported source tensor type");
            if (tt == GGML_TYPE_F32) { dst = f; osz = ne * sizeof(float); f = NULL; }
            else if (tt == GGML_TYPE_F16) {
                osz = ne * 2; dst = malloc(osz);
                if (!dst) fail("out of memory");
                ggml_fp32_to_fp16_row(f, dst, ne);
            } else {
                int64_t ncols = it->ne[0], nrows = ne / ncols;
                osz = ggml_row_size(tt, ncols) * nrows; dst = malloc(osz);
                if (!dst) fail("out of memory");
                size_t got = ggml_quantize_chunk(tt, f, dst, 0, nrows, ncols, NULL);
                if (got != osz) fail("quantized size mismatch");
            }
            free(f);
        }
        free(src);
        // offset check against the output context
        size_t want = gguf_get_tensor_offset(out, i);
        if (want != written) fail("tensor offset mismatch");
        write_all(dst, osz);
        written += osz;
        static const char zeros[64] = {0};
        for (size_t pad = GGML_PAD(written, align) - written; pad > 0;) {
            size_t n = pad < sizeof(zeros) ? pad : sizeof(zeros);
            write_all(zeros, n);
            written += n;
            pad -= n;
        }
        free(dst);
        if (i % 100 == 0) fprintf(stderr, "%lld/%lld\n", (long long)i, (long long)nt);
    }
    fclose(fi);
    if (fflush(out_file) != 0) fail("flush failed");
    FILE *closing = out_file;
    out_file = NULL;
    if (fclose(closing) != 0) fail("close failed");
    if (rename(partial_path, argv[4]) != 0) fail("rename failed");
    free(partial_path);
    partial_path = NULL;
    fprintf(stderr, "done: %zu data bytes\n", written);
    return 0;
}
