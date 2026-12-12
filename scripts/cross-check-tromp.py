#!/usr/bin/env python3
"""Checks the `lambda` command against John Tromp's own tool, on every
component of the library: the binary encoding, and the diagram in both
styles, pixel for pixel.

Tromp's tool is not part of this repository. Build it from his sources
(https://github.com/tromp/AIT; it needs GHC and the dlist package):

    ghc -O2 Main.lhs -o blc

and run, from the root of this repository:

    cargo build -p lambda-cli
    scripts/cross-check-tromp.py target/debug/lambda /path/to/blc

His reader simplifies a term before it does anything else (eta-reduction
among other things), so the two tools are compared on the term his encoder
writes: this command must decode those bits, encode them again unchanged,
and draw the same picture as his tool does. The number of components whose
encoding is the same without that detour is reported as well.

The exit status is 0 if everything agreed and 1 otherwise.
"""

import json
import os
import re
import subprocess
import sys
import tempfile


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    command, reference = sys.argv[1], sys.argv[2]

    def ours(*arguments):
        return subprocess.run([command, *arguments], capture_output=True, text=True, timeout=300)

    def his(action, path):
        return subprocess.run(
            [reference, action, path],
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )

    names = [row["name"] for row in json.loads(ours("library", "list", "--json").stdout)]
    agreed = {"encoding of his term": 0, "standard diagram": 0, "alternative diagram": 0}
    same_without_detour = 0
    problems = []

    with tempfile.TemporaryDirectory() as work:
        for name in names:
            text = ours("library", "show", name, "--lambda", "backslash").stdout.strip()
            path = os.path.join(work, name + ".lam")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(one_binder_each(text) + "\n")

            encoded = his("blc", path)
            if encoded.returncode != 0:
                problems.append(f"{name}: his tool refused the term: {encoded.stderr.strip()[:100]}")
                continue
            his_bits = encoded.stdout.strip()
            if his_bits == ours("library", "show", name, "--to", "blc").stdout.strip():
                same_without_detour += 1

            again = ours("convert", "--from", "blc", "--to", "blc", his_bits)
            if again.stdout.strip() == his_bits:
                agreed["encoding of his term"] += 1
            else:
                problems.append(f"{name}: his encoding does not survive a round trip here")

            for kind, action, style in (
                ("standard diagram", "pbm", "standard"),
                ("alternative diagram", "Pbm", "alternative"),
            ):
                theirs = his(action, path)
                mine = ours(
                    "diagram", "--from", "blc", "--format", "plain-pbm",
                    "--polarity", "dark-on-light", "--style", style, his_bits,
                )  # fmt: skip
                if theirs.returncode != 0 or mine.returncode != 0:
                    problems.append(f"{name}: {kind}: a tool failed")
                elif picture(theirs.stdout) == picture(mine.stdout):
                    agreed[kind] += 1
                else:
                    problems.append(
                        f"{name}: {kind} differs: his is {size(theirs.stdout)}, ours {size(mine.stdout)}"
                    )

    print(f"components              {len(names)}")
    print(f"same encoding directly  {same_without_detour}")
    for kind, count in agreed.items():
        print(f"{kind:22}  {count}")
    for problem in problems:
        print("differs:", problem)
    sys.exit(1 if problems else 0)


def one_binder_each(text):
    r"""`\a b c. body` here is `\a.\b.\c. body` in his notation."""
    return re.sub(
        r"\\([a-z0-9 ]+)\.",
        lambda binders: "".join("\\" + name + "." for name in binders.group(1).split()),
        text,
    )


def picture(plain_pbm):
    """The dimensions and the pixels of a plain PBM, whatever its spacing."""
    lines = plain_pbm.splitlines()
    return lines[1].split(), "".join("".join(line.split()) for line in lines[2:])


def size(plain_pbm):
    return "x".join(picture(plain_pbm)[0])


if __name__ == "__main__":
    main()
