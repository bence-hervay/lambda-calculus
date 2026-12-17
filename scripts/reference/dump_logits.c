// Runs llama2.c's own forward pass greedily, as `run -t 0.0` does, and writes
// every position's logits to a file, so that another implementation can be
// compared with it. It includes the reference's run.c unchanged:
//
//   cc -O3 -I LLAMA2C -o dump_logits dump_logits.c -lm
//
// where LLAMA2C is a checkout of https://github.com/karpathy/llama2.c.
//
//   dump_logits CHECKPOINT TOKENIZER STEPS PROMPT OUT
//
// OUT: the bytes "LGTS", uint32 vocab_size, uint32 count, then `count`
// records of int32 token, int32 position, float32 logits[vocab_size],
// little endian. The tokens are those fed at each position (BOS first).
//
// The loop follows run.c's generate (llama2.c, MIT, © Andrej Karpathy), so
// the positions it feeds are the reference's own.
#define TESTING
#include "run.c"

int main(int argc, char** argv) {
    if (argc != 6) { fprintf(stderr, "usage: dump_logits CHECKPOINT TOKENIZER STEPS PROMPT OUT\n"); return 2; }
    Transformer transformer;
    build_transformer(&transformer, argv[1]);
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, argv[2], transformer.config.vocab_size);
    int steps = atoi(argv[3]);
    if (steps <= 0 || steps > transformer.config.seq_len) steps = transformer.config.seq_len;
    char* prompt = argv[4];
    int* prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));
    int count_prompt = 0;
    encode(&tokenizer, prompt, 1, 0, prompt_tokens, &count_prompt);
    FILE* out = fopen(argv[5], "wb");
    if (!out) { fprintf(stderr, "cannot write %s\n", argv[5]); return 1; }
    int vocab = transformer.config.vocab_size;
    unsigned int header[2] = { (unsigned int)vocab, 0 };
    fwrite("LGTS", 1, 4, out);
    fwrite(header, sizeof(unsigned int), 2, out);
    unsigned int count = 0;
    int token = prompt_tokens[0];
    int pos = 0;
    while (pos < steps) {
        float* logits = forward(&transformer, token, pos);
        fwrite(&token, sizeof(int), 1, out);
        fwrite(&pos, sizeof(int), 1, out);
        fwrite(logits, sizeof(float), vocab, out);
        count++;
        int next = pos < count_prompt - 1 ? prompt_tokens[pos + 1] : sample_argmax(logits, vocab);
        pos++;
        if (next == 1) break;
        token = next;
    }
    fseek(out, 8, SEEK_SET);
    fwrite(&count, sizeof(unsigned int), 1, out);
    fclose(out);
    fprintf(stderr, "%u positions written\n", count);
    return 0;
}
