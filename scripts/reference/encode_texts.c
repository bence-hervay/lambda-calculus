// Encodes every line of a file with llama2.c's own tokenizer (run.c's
// encode, with the beginning token and the dummy space), and prints the
// ids of each line on a line of its own. It includes the reference's
// run.c unchanged:
//
//   cc -O3 -I LLAMA2C -o encode_texts encode_texts.c -lm
//
// where LLAMA2C is a checkout of https://github.com/karpathy/llama2.c.
//
//   encode_texts TOKENIZER VOCABULARY_SIZE LINES_FILE
#define TESTING
#include "run.c"

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: encode_texts TOKENIZER VOCABULARY_SIZE LINES\n"); return 2; }
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, argv[1], atoi(argv[2]));
    FILE* lines = fopen(argv[3], "rb");
    if (!lines) { fprintf(stderr, "cannot read %s\n", argv[3]); return 1; }
    static char line[1 << 16];
    static int tokens[(1 << 16) + 3];
    while (fgets(line, sizeof line, lines)) {
        size_t length = strlen(line);
        if (length > 0 && line[length - 1] == '\n') line[length - 1] = '\0';
        int count = 0;
        encode(&tokenizer, line, 1, 0, tokens, &count);
        for (int i = 0; i < count; i++) printf(i ? " %d" : "%d", tokens[i]);
        printf("\n");
    }
    fclose(lines);
    return 0;
}
