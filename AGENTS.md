# Looped-convNet

## Agent skills

### Issue tracker

GitHub Issues in `Rayan76q/Looped-convNet`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at repo root). See `docs/agents/domain.md`.

## Coding standards

1. Use `GLOSSARY.md` vocabulary strictly in code, tests, docs, and issues, and respect `docs/adr/`.
2. Never train real experiments on the local laptop GPU. Automated tests must run fast on CPU using synthetic in-memory data and temporary directories.
3. Test only at the three pre-agreed seams (`Experiment Runner`, `Probe and Analysis`, `Colab Job Launcher`) through real adapter interfaces, with no internal collaborator mocks and independent expected literals (no tautological assertions).
4. Keep modules deep: small public interfaces, injected adapters (dataset, artifact store, command executor), and explicit return values instead of hidden global state.
5. Keep Python compatible with `>=3.11` for Colab compatibility, strictly typed under `mypy` for `src/`, and clean under `ruff`.
6. Keep prose plain and `unslop`-clean: no em dashes, no en dashes, no curly quotes, and sentence-case headings.
