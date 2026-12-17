# lambda-cli

The `lambda` command: the whole toolkit from the shell. It reads terms,
converts them, reduces them on any engine, draws them, and runs the
component library, its programs and its tokenizers. It sits on top of every
other crate, and everything it does goes through their public interfaces.

```sh
cargo build --release -p lambda-cli        # the program is target/release/lambda
```

![The seven frames of Church addition 2 + 1, from the term to its normal form 3](../../docs/images/frames-church-add.png)
<sub>`lambda frames --library --same-size --frame 240x160 'church_add (λf x. f (f x)) (λf x. f x)'`: the term, then the picture after each of its six beta-steps, at one scale, down to the numeral 3.</sub>

## One example a command

Every command's `--help` ends with an example, and a test runs each one and
checks that it prints what the help says. The examples below are run the
same way, from the root of the repository.

```console
$ lambda convert --to blc 'λf x. f (f x)'
0000011100111010

$ lambda reduce --library 'church_add (λf x. f (f x)) (λf x. f x)'
λa b. a (a (a b))

$ lambda reduce --engine stepper --trace '(λx. x x) ((λy. y) (λy. y))'
0: (λa. a a) ((λa. a) (λa. a))
   redex (λa. a a) ((λa. a) (λa. a))
1: (λa. a) (λa. a) ((λa. a) (λa. a))
   redex (λa. a) (λa. a)
2: (λa. a) ((λa. a) (λa. a))
   redex (λa. a) ((λa. a) (λa. a))
3: (λa. a) (λa. a)
   redex (λa. a) (λa. a)
4: λa. a

$ lambda diagram 'λf x. f (f x)'
▀█▀▀▀█▀▀▀▀▀
▀█▀▀▀█▀▀▀█▀
 █   █▀▀▀▀
 █▀▀▀▀
 ▀

$ lambda measure 'λf x. f (f x)'
tree nodes         7
graph nodes        6
variables          3
height             4
free depth         0
normal form        yes
named bytes        14
de bruijn 0 bytes  13
de bruijn 1 bytes  13
blc bits           16
blc bytes          2
diagram width      11
diagram height     9
diagram segments   9

$ lambda library show church_add
λa b c d. a c (b c d)

$ lambda library draw pair
▀▀▀▀▀█▀▀▀▀▀
▀▀▀▀▀█▀▀▀█▀
▀█▀▀▀█▀▀▀█▀
 █▀▀▀▀   █
 █▀▀▀▀▀▀▀▀
 ▀

$ lambda corpus run combinators booleans
suite        cases  passed  failed  unfinished
combinators     36      36       0           0
booleans        31      31       0           0
total           67      67       0           0

$ lambda program print crates/library/src/components/control/imperative/programs/greatest_common_divisor.imp
variables a, b, t

while b != 0 {
    t := a % b
    a := b
    b := t
}

$ lambda program run crates/library/src/components/control/imperative/programs/factorial.imp n=20 | head -2
n  0
r  2432902008176640000

$ lambda tokens encode crates/library/src/components/text/token/samples/hello.vocabulary crates/library/src/components/text/token/samples/hello.text
258 111

$ lambda tokens decode crates/library/src/components/text/token/samples/hello.vocabulary crates/library/src/components/text/token/samples/hello.tokens
hello

$ lambda run --from named 'λinput. input' --input crates/library/src/components/text/token/samples/hello.text
hello
```

`lambda frames` writes a picture a step into a directory, as above; `lambda
library list`, `costs` and `laws` list the components, their measured costs
and their cost laws, as aligned text or, with `--json`, as JSON.

## From Rust

The crate is a library with a thin `main`: every command runs in-process,
on streams the caller hands over, and returns its exit status.

```rust
let mut output = Vec::new();
let mut error = Vec::new();
let status = lambda_cli::run(
    ["lambda", "reduce", "--library", "church_multiply (λf x. f (f x)) (λf x. f (f (f x)))"],
    &mut std::io::empty(),
    &mut output,
    &mut error,
);
assert_eq!(status, lambda_cli::ExitStatus::Success);
assert_eq!(String::from_utf8(output).unwrap(), "λa b. a (a (a (a (a (a b)))))\n");
assert!(error.is_empty());
```

## Conventions

* A term comes from an argument, from `--file`, or from standard input, in
  the format `--from` names (`named`, `de-bruijn-0`, `de-bruijn-1`, `blc` or
  `blc-bytes`).
* Results go to standard output, or to `--output`; problems and notes go to
  standard error and never mix with results.
* Whatever a script might read comes as aligned text and, with `--json`, as
  one JSON document with the same facts under the same names.
* Every limit has a finite default and accepts `unlimited`.

| exit status | meaning |
|---:|---|
| 0 | done |
| 1 | the input was refused: a malformed term, an unknown name, a result past a limit |
| 2 | the command line was wrong |
| 3 | a reduction stopped before it finished: out of fuel, or too large for the specification |
| 4 | a file could not be read or written |
| 5 | a self-test found a case that does not hold |

## What is inside

| path | holds |
|---|---|
| [`src/command_line.rs`](src/command_line.rs) | the command line: the subcommands and their help |
| [`src/command`](src/command) | one directory a subcommand: `convert`, `reduce`, `diagram`, `frames`, `measure`, `library`, `corpus`, `program`, `tokens`, `run` |
| [`src/term`](src/term) | reading and writing terms: every call into `lambda-syntax` |
| [`src/engine`](src/engine) | choosing and running an engine: every call into `lambda-reduce` |
| [`src/picture`](src/picture) | drawing terms: every call into `lambda-diagram` |
| [`src/report`](src/report) | aligned text and JSON for what a command has found out |
| [`src/error.rs`](src/error.rs) · [`src/status.rs`](src/status.rs) | the one error of the crate, and the exit statuses |
| [`src/stream.rs`](src/stream.rs) | the streams of a run, and files that stand in for standard output |
| [`src/limit.rs`](src/limit.rs) · [`src/choice.rs`](src/choice.rs) | limits as they are typed, and named options as values |
| [`src/help.rs`](src/help.rs) | help texts wrapped to fit a terminal |
| [`tests/commands`](tests/commands) | every command run in-process: its output, its errors, its help and its examples |
| [`tests/binary.rs`](tests/binary.rs) | the built program, run as a process |
| [`tests/hostile_input.rs`](tests/hostile_input.rs) | malformed and adversarial input to every command |

## See also

* `lambda --help` and `lambda <command> --help`: every option, with an example.
* `cargo doc -p lambda-cli --open`: the reference.
* The [top-level README](../../README.md).
