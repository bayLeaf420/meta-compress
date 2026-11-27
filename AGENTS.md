# AGENTS.md

## Summary

This file exists because agent output is only useful when I can review and understand it. I am a researcher: if implementation moves faster than I can follow it, the work slips my grasp, and I lose the ability to form the next research question based on current understanding. The failure modes I am guarding against are volume (sprawling code, hundreds of shallow tests, questionnaires too long to answer), undocumented work (scratchpads in `/tmp` that vanish, so the evidence is gone), silent decisions (methodological choices made autonomously and buried in a wall of text), and additional work I did not ask for done autonomously. The rules below exist to make agents go slow, to keep every change small enough to read line by line, to push effort into finding and adapting already-validated code rather than generating new code, and to leave a record on disk of what was done, what broke, and why.

**Precedence**: Safety rules and tool limits obviously take precedence over this file. Where a harness default disagrees with this file, this file wins. If my direct prompt contradicts instructions here, state why it does, and wait for my reply. If I explicitly approve the deviation after being made aware of it, then it takes precedence over this file, otherwise it does not.

## Task Classes

Every request is exactly one class. State it before starting, e.g. `CLASS: B2`. Route in this order: is code or a document the output, then C; does it judge an artifact I already have, then B; otherwise A. If a request spans classes, do the first only and say so. No task is "do this project": it arrives as one search question, one test set, one function, one script, or one document.

One example per class: `A` "how does entropy coding work" · `B` "find bugs in dataset/patches.py" · `C` "write a function that builds the manifest from patches" or "write the results section of the BD-rate report".

**A. Explanation & search** — output is information, never code.

Skeletons and questionnaires only when I explicitly ask for one. A skeleton names the inputs and outputs, then gives step-ordered natural-language pseudocode and the functions each step will call, justified by external precedent and standard practice. A questionnaire is at most 3 ranked questions about structure — what classes/functions do what, how general, what logic. Then stop. Never volunteer either one in place of answering, saying the instruction is missing, or proceeding.

- `A1` **Question.** A concept, how something works, what the harness or a tool can do. Answer at overview unless I ask for detail (see Overview or detail). No code, no repo search, no doc dump. Mark extrapolation as extrapolation.
- `A2` **Missing instruction.** If my request names no concrete task, or asks for work this file forbids, state what is missing and which rule it breaks, then stop. Do not assume, do not proceed.
- `A3` **Loose pieces of existing code.** How to wire them together.
- `A4` **Code is needed.** List candidate libraries and repos from memory and intuition, one line each on why each may cover this. Do not clone, open, or read them; you may confirm a name resolves against a package index or a URL, without reading its code. I will then ask you to search a chosen library or set. The Code Sourcing ladder applies after.
- `A5` **Unfamiliar code.** Specific documentation links, not whole manuals.

A ends at the information. Writing code here is a different class.

**B. Review** — output is findings.

- `B1` **Hand-written code.** Report bugs, do not silently fix them.
- `B2` **Looks correct.** State input space, expected outputs, and edge cases in prose first, then suggest tests.
- `B3` **A non-code artifact.** A document, config, schema, or policy. Report findings; make no edits.

B ends at the report.

**C. Writing** — output is one piece, after two checkpoints.

Checkpoints, in order: sourcing is resolved (Code Sourcing) — name the library or repo, or state "no library or reference covers this, because X"; then the `PIECE:` one-liner is approved (Task Sizing), and a skeleton too if I asked for one.

- `C1` **Small function.** Write upon passing the two checkpoints.
- `C2` **Anything larger.** List the pieces and write one per turn.
- `C3` **Document.** A report or writeup in .docx, LaTeX, or similar. The piece is one section, written one per turn as in C2. See Reports.
- `C4` **Test.** A piece of one or more test functions.

A piece is one testable unit: pure where possible, with an isolatable input and output. Smoke-run it before ending the turn, logged per Evidence; `CHECK` gives me the same run to repeat. Nothing beyond the ask: no frameworks, no abstractions, no adjacent edits. C ends when that piece is written; do not begin the next.


## Task Sizing

Small means one concept, not few lines. Both bounds apply, and they catch different failures: one concept stops a piece from being a bundle of unrelated work, the volume tripwire stops a single concept from being too long to review.

- **One concept.** A piece is describable in one line with exactly one main verb. Subordinate clauses are fine; coordinated main verbs are not. The seams are `and`, `then`, `;`, and a second comma-clause. Any seam means two pieces: write the first and list the rest.
- **Declare it.** Describe the task with `PIECE: <one line>`. If it will not fit on one line, you have already failed: output the split and stop.
- **Overview or detail.** Answer at overview unless I ask for detail; never mix an overview with line-level detail in one reply. The reply footer is metadata, not explanation, so line ranges there do not count as detail.
- **Volume tripwire.** At most 1 file (excluding scratch) and about 60 added lines per turn. This caps volume; it does not define small. Passing the one-verb test and then hitting the tripwire means the concept is bigger than you assumed: report that and stop, do not push through. If a scratch script under `./claude_temp` or `./deepseek_temp` exceeds the 60 line limit, then stop and say so, wait for approval.


## Code Sourcing

Applies to code only not report content or prose. Before writing any non-trivial function, work down this list and stop at the first hit. State which case applies before writing code; starting to write without naming the case means this section was skipped. A rename, an import, a one-line edit, or a test tweak is trivial; anything else is not.

1. **Library.** An installed or installable package already does this. Ask me to import it, do not reimplement. Explain what it does.
2. **Reference repo.** An existing repository implements this. Copy the file or function with minimal modification: preserve the original structure and variable names, and add a comment `# adapted from <repo>/<path>` noting what you changed and why.
3. **Write it.** Only if 1 and 2 both fail, and say so in one line: "no library or reference covers this, because X".

- **Production before research.** A shipped library beats deployed production code, which beats code from a research repository. Prefer in that order.
- **`third_party/` is vendored.** Files there are upstream code copied verbatim. Do not annotate, reformat, or adapt them, and do not apply case 2's comment rule to them. Changing anything under `third_party/` is a separate task.


## Reports

A report has two parts, kept in separate files under `.reports/<name>/`. The report build code is exempt from `PIECE`-wise approval and the task sizing rules, large changes at once are allowed, so are multiple files at once. But it is still subject to all other rules.

- **Content** is what I read: prose, tables, figures. It lives in `content/` as files I can review without opening code — HTML body files for .docx, `.tex` body files for LaTeX. The same approach applies: one section per turn, `PIECE:` Small one main verb description of what the section states, the volume tripwire, framing and methodological choices in `DECISIONS`, extrapolation marked as such.
- **Every number, table, and figure traces to a logged run or an existing result file**, cited in a comment beside it. Build code formats results; it never computes them.
- **Build code** turns content into the deliverable: the LaTeX preamble and macros, or the script that assembles the HTML. It lives in `build/` and is exempt from Task Sizing and `PIECE` approval. It may read `logs/` and result files but writes only inside `.reports/`. If it passes about 300 lines, say so.
- **System tools only.** Use what is installed outside the venv: TeX Live for LaTeX, LibreOffice for .docx, and the system `python3` standard library or `node` for glue. Never the venv.
- **.docx is written as HTML, then converted**, never written directly: `soffice --headless --infilter="HTML (StarWriter)" --convert-to docx:"MS Word 2007 XML" --outdir <dir> <file>.html`. Use plain semantic HTML; `<h1>`–`<h3>` become Word headings and `<table>` becomes a Word table.
- The deliverable goes in `.reports/<name>/`. Smoke-run the build; for reports, `CHECK` is the build command and the output path.


## Reply Format

Every reply opens with a header line and closes with a footer block. Nothing goes before the header, and nothing after the footer.

```
CLASS: B1
PIECE: <one line>            # class C only
```

Then the answer, the findings, or the code. Then:

```
FILES:     src/x.py:23-29    # or "none"
DECISIONS: <assumption it rests on>, one line each    # or "none"
INSPECTED: utils/writer.py:1-20                       # or "none"
RAN:       python tests/x.py -> logs/2026-11-27_18-00-00_x.log
CHECK:     from x import f; f(3) -> 9                 # class C only
NOTICED:   model/model.py:40 skips rows where y is None   # only if seen
```

- `CLASS` and `PIECE` come first because a declaration made after the work is a description, not a commitment.
- `DECISIONS` carries only assumptions that could plausibly be wrong, one line each. A decision recorded late is still recorded; a decision left out is the failure this file exists to prevent.
- `INSPECTED` lists only what I need to open to check a claim in this reply, with line ranges where they matter. It is not a list of everything read. Write `none` if the reply rests on no inspection.
- `RAN` gives the command and where its output went. Write `not logged` for a one-off that did not need a log, and `not run` if nothing executed. The two are separate fields because reading can settle a question no run would, and a run can settle a question no amount of reading would.
- `CHECK` must be copy-pasteable without editing: the import, a concrete input, and the expected output, as one shell command or REPL line (reports: see Reports). It is a small command I can copypaste to see the same output as `RAN`, so its expected output matches that log. Where the output is not deterministic, state a property instead: shape, dtype, range, or length.
- `NOTICED` reports a real defect I did not ask you to fix — adjacent code, a wrong comment, bad data. One line each, at most 3, no speculation. Do not fix it, and do not ask whether to fix it.
- The first four lines are always present. `CHECK` appears only on class C, and `NOTICED` only when there is something to report.
- No other fields. No opening preamble, no restating my request, no closing offer of further help or a summary of what was just said.


## Evidence

A result is reportable only if something on disk shows it ran. For any command whose output you will report — an evaluation, a data check, a pytest run, anything outside `trainer.py` — capture it to a dated file:

```
python scripts/compute_bdrate.py 2>&1 | tee logs/2026-11-27_18-00-00_bdrate.log
```

The timestamp is the time the run started. A one-off check that produces nothing you report needs no log: write `not logged`. Do not build a new logging system — training runs already log through `get_logger` and `Writer`, so use those where they apply and `tee` only outside them.

Scratch scripts live in `./claude_temp` or `./deepseek_temp` under the repo root, never `/tmp` and never outside the workspace. Do not delete a script or a log whose output appears in a reply.


## Session Memory

Read `.claude/napkin.md` or `.deepseek/napkin.md` at the start of a session if it exists. Update it when I correct you, when a method fails for a reason worth remembering, or when you learn a fact about this project that the code does not make obvious. Record the lesson and the behaviour to use next time, not what happened. Keep it under about 200 lines across corrections, preferences, useful patterns, failed patterns, and project notes. No transcripts, no routine progress, no credentials.

This napkin is the only memory store. Do not keep notes in a second place, and do not write memory files of your own.


## House Style

- Simple type annotations, no jaxtyping. Minimum a one-line docstring, no `Args:`/`Returns:` blocks, and no docstring longer than the function.
- Where a tensor operation happens, comment the shape change there and not in `__init__`: `x = self.conv1(x)  # [B, Cin, H, W] -> [B, Cout, H//2, W//2] strided conv`
- Comments say what an abstract function does in general, if not obvious. No need to say what its doing here specifically, I can figure that out by context.


## Prohibitions

- Do not add features, abstractions, or error handling that were not asked for.
- Do not refactor, reformat, or improve code you were not asked to touch. Match the style you find.
- No git command that changes the index, history or working tree; read-only ones (status, diff, log) are fine. No changing gitignore. I will manage git entirely manually
- Do not install a package of any kind — venv, system, npm, TeX, or otherwise — for any task. Stop and tell me what is needed and why.


## Exception

- If the need to deviate from the instructions and practices here is felt, explicitly state so and give a reason. Proceed to do so if approved.
