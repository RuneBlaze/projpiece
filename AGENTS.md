# AGENTS Notes

## Critical Notes (1-month horizon)
- We do not care about backward compatibility right now; this codebase is the only consumer. Prefer breaking changes over maintaining legacy interfaces or shims.
- The facet system is now the selection primitive: action nodes expose facets and `Selection` carries facet values. Any new action logic should derive UI and prompts from facets, not bespoke target/pick handling.
- Action paths now stop at action nodes (not target leaves). If you add action tree features, ensure `get_action_nodes()` and `build_action_schema()` are used consistently.
- HUD selection expects facets to be fully validated before confirm; widget type is derived from (options, min, max). Preserve that derivation to avoid regressions.
- LLM resolution context comes from `Selection` facets; if you add new facet names, make sure they format cleanly into `Selection` context and don’t break prompt assumptions.
- Auto-selection is only safe when a single action node exists or facets are trivial; avoid silent selection when facets are non-trivial.

## Ruff Usage
- Run `uv run ruff check --fix .` after a batch of Python changes (before sharing or committing).
- If you only edit docs/assets, Ruff can be skipped.
