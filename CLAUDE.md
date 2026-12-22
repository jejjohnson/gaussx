# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Subagents** (`.claude/agents/`), both read-only, both used by
  `gaussx-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/capabilities.md` (gaussx, lineax, matfree, optimistix)?
  - `numerics-reviewer`: traced control flow, dtype promotion, densified
    fast paths, PRNG misuse, broken gradients, silent non-convergence.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
