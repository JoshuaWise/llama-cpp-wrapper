# CLAUDE.md

This file guides Claude Code when working with the "llama-cpp-wrapper" repository.

## Project Overview

This project's plan is in `plans/llama-cpp-wrapper-plan.md`.

## Dev Commands

- **Compile TS to JS:** `npm run prepare`
- **Test:** `npm run test`
- **Prettier:** `npm run prettier`

> Coding agents like Claude Code should always use `--runInBand` when running tests, because Claude Code is often run in a memory-constrained sandbox. Using `--runInBand` avoids crashing due to memory exhaustion.

## Coding Rules

- Avoid the `any` type, and usage of the `as` operator. The one exception is duck-typing the caught value in a `catch` block — e.g. `(err as any)?.code === 'ENOENT'` or `(err as any)?.message`. Reach for this only when all you need from the error is a quick property peek; if the catch logic does anything more involved than checking a code/message, narrow with `instanceof` (or another proper type guard) instead.
- In `catch` blocks, always check the specific error type/code that is relevant. For example, for filesystem operations, prefer to explicitly check error codes like `if (err?.code === 'ENOENT')`, instead of writing catch-all blocks.
- Never use `AbortSignal.any()`. The composite it returns stays registered on every source signal, so combining a per-call signal with a long-lived one accumulates registrations for the lifetime of that source. Instead, build the composite by hand: a local `AbortController`, an `addEventListener('abort', ...)` per source, and a matching `removeEventListener` for each in a `finally`.
- **MANDATORY:** Never use `__dirname` or `__filename`
- **MANDATORY:** Never use `require.resolve()` or `require.cache`
- **MANDATORY:** Never use dynamic `require` calls
- **MANDATORY:** Run relevant tests after every implementation.
- **MANDATORY:** Run prettier and ALL tests before finishing your work.

### Comments

- No file-level block comments. Imports are the top of the file. Comments belong on each exported type/function/const; the file's purpose should be obvious from the aggregate of those per-export comments.
- Reserve block comments (`/* ... */`) for very large functions or classes. For smaller utility-style functions, use one or several consecutive single-line comments (`// ...`) instead.
- Keep comments tight. Don't restate what well-named code already says, and don't write defensive "future-proofing" notes (e.g., "belt-and-braces guard for a future API change") — trust the type system and library contracts.
- Comments should be self-contained and make sense to new readers in the future, who were not part of the decisions made during development; comments should never rely on or refer to context from a conversation.
- Never reference sections of the plan in code comments, except "TODO: " comments that mention future/deferred work. Explanations of how or why something works should be self-contained in the code.
- Any comment that references an old design (which was replaced) should be extremely terse and get straight to the point. Comments should never bother to explain obsoleted designs in detail.

### API surface

- Don't expose, export, or return data that has no current consumer. Speculative API surface gets edited away or shapes the eventual design incorrectly — wait until real usage drives the shape, even when a written plan lists the field.
- Don't `export` a symbol that isn't used outside its own file. Exception: type definitions referenced by an exported function's signature (directly or transitively) should be exported, so callers can name them when declaring variables or helpers.
- Collapse discriminated failure reasons (`{ ok: false, reason }`) until a concrete caller branches on the distinction. Two reasons that produce the same caller response should be one reason.
- For inputs where "absent" carries real meaning, prefer required-nullable (`T | null`) over optional (`T?`/`T | undefined`). It forces callers to make a deliberate decision instead of silently skipping the parameter. Optional parameters are okay when the "absent" case is truly more canonical than the "present" case.

### Naming

- Name files, types, and functions by the concept they represent, not by the implementation format or data structure they use. The data the API manipulates can still be an implementation detail of the higher-level concept.
- Keep sibling names symmetric. When introducing a function next to an existing one, mirror the existing name's structure (`doThing` / `doThingFromConfig`).

### Style

- Be terse. Prefer inlining a simple helper at the call site over extracting it to a neighboring file unless the extraction carries its weight.
- Delete dead code on the same turn as the refactor that orphans it — don't leave it for a follow-up.

### Working rhythm

- After implementing each phase, spawn a sub-agent to review the implementation, and ask it to pay special attention to race conditions, bad states, bugs, cache/performance pitfalls, and crashes. Fix any issues found by the reviewer, and then spawn a new sub-agent for the same purpose (with a fresh context). Continue this until all issues have been addressed and no more are found. Only then should you move on to the next phase of the plan.
- For every issue found, make sure to write at least one regression test for it before counting it as fixed.
- Always fix every major and medium-severity finding that the reviewer surfaces. Minor findings are left to your judgement, and whether or not they fit within the project's larger architectural goals. You MAY defer fixes for major and medium-severity issues ONLY if they will be fixed by a planned (and documented) future chunk of work, with a "TODO: " comment marking the affected code.
- Make a commit for each logical chunk of work, and for each fix. Never make broken commits. Include changes to tests and documentation in the same commit as the related work.
