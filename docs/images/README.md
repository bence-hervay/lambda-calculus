# Pictures

Every picture here was drawn by the project itself, from a real term or a
real reduction. This page says how each was made, so it can be made again
when the drawing changes. Commands run from the root of the repository,
with `lambda` built by `cargo build --release -p lambda-cli`.

## Drawn by the `lambda` command

| picture | made by |
|---|---|
| `binary-add.png` | `lambda diagram --library binary_add --frame 1280x400 --bands --output docs/images/binary-add.png` |
| `float-to-bits.png` | `lambda diagram --library float_to_bits --frame 578x900 --bands --output docs/images/float-to-bits.png` |
| `reversal-model.png` | `cargo run -q -p lambda-library --example model_term -- reversal > reversal.blc`, then `lambda diagram --from blc --file reversal.blc --frame 1280x400 --bands --output docs/images/reversal-model.png` |
| `display-lambda.png` | `cargo run -q -p lambda-library --example display -- --picture lambda --size 4 > lambda.blc`, `lambda reduce --from blc --file lambda.blc --to blc --output lambda-normal.blc`, then `lambda diagram --from blc --file lambda-normal.blc --frame 578x900 --bands=12 --band-gap 4 --output docs/images/display-lambda.png` |
| `frames-church-add.png` | `lambda frames --library --same-size --frame 240x160 --directory frames 'church_add (λf x. f (f x)) (λf x. f x)'`, then the seven frames set side by side with grey gaps: `ffmpeg $(for i in 0 1 2 3 4 5 6; do printf -- '-i frames/frame-00000%d.png ' $i; done) -filter_complex "$(for i in 0 1 2 3 4 5 6; do printf '[%d]pad=256:176:8:8:0x404040[p%d];' $i $i; done)[p0][p1][p2][p3][p4][p5][p6]hstack=inputs=7,pad=iw+8:ih:0:0:0x404040" -frames:v 1 docs/images/frames-church-add.png` |
| `life-run.gif` | the commands under the picture in the top README, which write 72 frames, joined into a GIF with ffmpeg's palette filters as `church-add.gif` below is |

## Cut from the film

The film is `crates/film/storyboards/stories.film`, rendered at 1920 × 1080
and 30 frames a second, with stories260K's files under `MODELS` as
[docs/models.md](../models.md) lays them out:

```sh
cargo run --release -p lambda-film -- render crates/film/storyboards/stories.film film.mp4 --rate 30 --models MODELS
```

| picture | cut by |
|---|---|
| `film-components.png` | `ffmpeg -ss 208 -i film.mp4 -frames:v 1 -vf scale=960:540:flags=area docs/images/film-components.png` |
| `softmax-card.png` | the same at 201.5 seconds |
| `stories-run.png` | the same at 251 seconds |
| `display-once.png` | the frames at 237 and 244 seconds, each scaled to 480 × 270, set side by side with a gap of 4 pixels (`[0]pad=484:270[l];[l][1]hstack=inputs=2`) |
| `church-add.gif` | `ffmpeg -ss 22 -t 12 -i film.mp4 -vf "crop=1880:540:20:0,fps=15,scale=752:-1:flags=area,tpad=stop_mode=clone:stop_duration=2,split[a][b];[a]palettegen=max_colors=32:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" docs/images/church-add.gif` |

## From a run of a released model

| picture | made by |
|---|---|
| `whole-token.gif` | `cargo run --release -p lambda-emulate -- llama2c staged models/stories260K/stories260K.bin models/stories260K/tok512.bin --prompt '' --tokens 1 --write-chain token.blc`, the run's first token as one term; then `lambda frames --from blc-bytes --file token.blc --engine machine --shared-form --frame 640x360 --stretch --frames 240 --fuel unlimited --directory frames` (about 6 minutes and 1.3 GB), and every third frame joined: `ffmpeg -framerate 10 -i frames/frame-%06d.png -vf "select=not(mod(n\,3)),setpts=N/10/TB,scale=400:225:flags=area,split[a][b];[a]palettegen=max_colors=4:reserve_transparent=0[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 docs/images/whole-token.gif` |
| `bitnet-lambda-display.gif` | `cargo run --release -p lambda-emulate -- bitnet window models/bitnet-b1.58-2B-4T --prompt 'Lambda calculus is one of the most' --generate 33 --window 64,8 --format binary64 --ledger LEDGER --show 32x8 --show-frames frames`, where `LEDGER` is the evidence of earlier runs that lets components run natively; the 34 pages it draws, joined into a GIF at 4 frames a second with ffmpeg's palette filters. [docs/models.md](../models.md) says where the model comes from. |
