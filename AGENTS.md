# AGENTS.md: repository-wide instructions for AI coding agents (and humans)

This repository holds independent projects, one per folder (list in `README.md`). Each project has its own `AGENTS.md` with
its commands, rules and definition of done: read the one of the project you work in after this file.

## Rules for every project
1. **Work inside one project folder.** Run its commands from that folder; scripts and `make` targets assume it.
2. **Projects stay independent.** Never import code from another project's folder. To reuse something, copy it into your
   project and say where it came from (commit message and the project's docs).
3. **Every change reaches `main` through a pull request** from its own branch (`CONTRIBUTING.md`); never push to `main`
   directly (only the owner may, for small changes to the repository-wide files), never force-push or rewrite history unless
   the owner asks. Push branches only when the owner asks for the change.
4. **Small commits, imperative message**, body explains why. Prefix pull request titles with the project, e.g. `[swarm_navigation] ...`.
5. **Release tags start with the project's prefix**: `swarm-` for `swarm_navigation`, the folder name for new projects
   (e.g. `arena_mapping-v0.1`). Tags made before the split (`v0.1-one-robot` ... `v1.1-goal-navigation-mk1`, `benchmark-v1`)
   belong to `swarm_navigation` and keep their names.
6. **Report results honestly**: quote counts, say what was not checked, do not round up.
7. **Keep documentation current** with every change: the project's README/docs/changelog, and this file or `README.md` when
   something repository-wide changes (a new project, a new rule).
8. **A new topic gets its own project.** Work that builds on a project's existing system (tuning it, testing it, new results
   for its question) goes in that project. A new question or topic goes in a new project folder at the repository root, agreed
   with the owner before the work starts; it copies what it borrows (rule 2).

## Projects
- `swarm_navigation/`: read `swarm_navigation/AGENTS.md`.
- `arena_mapping/`: read `arena_mapping/AGENTS.md`.
