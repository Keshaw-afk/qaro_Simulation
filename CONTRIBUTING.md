# Contributing

Humans and AI agents follow the same workflow. `AGENTS.md` has the repository-wide rules; each project's `AGENTS.md` has its
commands and definition of done. This file is the short procedure.

1. **Set up** the project you work in, as its docs describe (`swarm_navigation`: `swarm_navigation/docs/SETUP.md`, then
   `make check-env` inside `swarm_navigation/`).
2. **Branch** off an up-to-date `main` (`git switch main && git pull && git switch -c <topic>`), make a focused change in one
   project. Keep the style of the surrounding code: module docstring (purpose + usage), named and commented constants, small
   functions with one-line docstrings. Work on a new topic, rather than on an existing project's system, goes in a new project
   folder agreed with the owner first (`AGENTS.md` rule 8).
3. **Test**: the project's fast tests (`make test` inside the project folder). Add a test next to the existing ones for new logic.
4. **Check behaviour** as the project's `AGENTS.md` "Definition of done" says. Quote counts (e.g. "73/80 robots"), not only
   percentages, and say what you did not check.
5. **Docs**: update the project's documentation and `CHANGELOG.md`; update the root `README.md` / `AGENTS.md` when something
   repository-wide changes. If you add an environment variable or a command-line option, document it in the docstring of the
   script that reads it.
6. **Commit**: imperative subject line, body explains why. No generated files (runs, videos; see the `.gitignore` files).
7. **Pull request**: push the branch and open a pull request into `main`, title prefixed with the project (e.g.
   `[swarm_navigation] ...`). Nobody else pushes to `main` directly. The owner may push small changes to the repository-wide
   files (`README.md`, `AGENTS.md`, `CONTRIBUTING.md`) directly; everything else, the owner's work included, goes through a
   pull request.
   - Say what changed, why, and how it was checked (test output, evaluation counts, what was not checked).
   - Merge only when the `tests` CI check passes. `main` requires 1 approval (GitHub ruleset); only the owner can bypass it, and
     does so only for their own pull requests.
   - Merge, then delete the branch (on GitHub and locally). Milestones get an annotated tag on `main` after the merge, with the
     project's prefix (`AGENTS.md` rule 5).
