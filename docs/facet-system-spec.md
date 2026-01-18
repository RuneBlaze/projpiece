# Facet System Specification

*A unified algebra for action selection in projpiece.*

---

## Overview

The facet system replaces ad-hoc handling of targets, multiselect, boost, element choices, etc. with a single primitive: **selecting a subset from a finite set, subject to cardinality constraints**.

```
Facet := Pick(S, min, max)

where:
  S       = finite set of options
  min     = minimum selections required (integer ≥ 0)
  max     = maximum selections allowed (integer ≥ min, or None for unbounded)
  result  = { X ⊆ S : min ≤ |X| ≤ max }
```

All selection types reduce to this:

| Pattern | Encoding |
|---------|----------|
| Single target | `Pick(enemies, 1, 1)` |
| Multi-target (exactly 2) | `Pick(enemies, 2, 2)` |
| Multi-target (1-3) | `Pick(enemies, 1, 3)` |
| Any non-empty subset | `Pick(S, 1, None)` |
| Boost level 0-3 | `Pick({0,1,2,3}, 1, 1)` |
| Element choice | `Pick({fire,ice,lightning}, 1, 1)` |
| Optional toggle | `Pick({concentrate}, 0, 1)` |
| Required toggle | `Pick({charge}, 1, 1)` |
| Select all (implicit) | `Pick(S, |S|, |S|)` |

---

## Data Model

### Facet

```python
@dataclass(frozen=True)
class Facet:
    """The universal selection primitive: Pick(options, min, max)."""
    name: str
    options: tuple[str, ...]  # the option set S
    min: int = 1
    max: int | None = None    # None means len(options)

    @property
    def max_effective(self) -> int:
        """Resolved max, substituting len(options) for None."""
        return self.max if self.max is not None else len(self.options)

    def validate(self, selection: set[str]) -> bool:
        """Check if a selection is valid for this facet."""
        return (
            selection <= set(self.options) and
            self.min <= len(selection) <= self.max_effective
        )

    def is_trivial(self) -> bool:
        """Returns True if no user choice is needed."""
        n = len(self.options)
        if n == 0:
            return True
        if n == 1 and self.min >= 1:
            return True  # forced single choice
        if self.min == self.max_effective == n:
            return True  # must select all
        return False

    def cardinality(self) -> int:
        """Number of valid selections (size of result set)."""
        from math import comb
        return sum(
            comb(len(self.options), k)
            for k in range(self.min, self.max_effective + 1)
        )
```

### ActionSchema

An action schema is a **labeled product of facets** — multiple independent choices that together define a complete action.

```python
@dataclass
class ActionSchema:
    """Product of facets defining an action's full selection space."""
    path: list[str]                    # skill path in action tree
    facets: dict[str, Facet]           # name -> facet
    description: str | None = None

    def validate(self, selection: dict[str, set[str]]) -> bool:
        """Check if a complete selection is valid."""
        return all(
            f.validate(selection.get(name, set()))
            for name, f in self.facets.items()
        )

    def total_cardinality(self) -> int:
        """Total number of valid complete selections."""
        result = 1
        for f in self.facets.values():
            result *= f.cardinality()
        return result

    def trivial_facets(self) -> dict[str, set[str]]:
        """Return auto-resolved values for trivial facets."""
        result = {}
        for name, f in self.facets.items():
            if f.is_trivial():
                if len(f.options) == 0:
                    result[name] = set()
                elif len(f.options) == 1:
                    result[name] = {f.options[0]}
                else:
                    result[name] = set(f.options)  # select all
        return result
```

### Selection

The output of the selection process.

```python
@dataclass
class Selection:
    """A complete, validated action selection."""
    path: list[str]
    facets: dict[str, set[str]]  # facet_name -> selected values

    def format_for_llm(self) -> str:
        """Format for inclusion in LLM prompt."""
        parts = [" > ".join(self.path)]
        for name, values in self.facets.items():
            if name == "target":
                # Special case: target is shown inline
                parts.append(f"[{', '.join(sorted(values))}]")
            else:
                parts.append(f"{name}={','.join(str(v) for v in sorted(values))}")
        return " ".join(parts)
```

---

## DSL Syntax

### Grammar

```ebnf
action-tree    ::= (ref-def | subtree-def | node)*

ref-def        ::= '$' IDENT '=' value (',' value)*
subtree-def    ::= '@' IDENT ':' NEWLINE INDENT node+ DEDENT

node           ::= IDENT facet-spec* ':' NEWLINE INDENT node-body DEDENT
                 | IDENT facet-spec*                    (* leaf *)

facet-spec     ::= '[' annotation ']'                   (* display annotation *)
                 | '{' constraint '}'                   (* implicit target facet *)
                 | '{' IDENT ':' facet-def '}'          (* named facet *)

constraint     ::= INT                                  (* exactly n *)
                 | INT '..' INT                         (* range n to m *)
                 | INT '..'                             (* at least n *)
                 | '+'                                  (* shorthand for 1.. *)
                 | '?'                                  (* shorthand for 0..1 *)
                 | '*'                                  (* shorthand for 0.. *)

facet-def      ::= constraint ':' options               (* with explicit constraint *)
                 | options                              (* default constraint: 1 *)

options        ::= INT '..' INT                         (* numeric range *)
                 | value (',' value)*                   (* enumeration *)
                 | '$' IDENT                            (* reference *)

node-body      ::= ('?' description NEWLINE)?
                   (node | '$' IDENT | '@' IDENT)*

annotation     ::= [^[\]]+                              (* free text like "8 MP" *)
value          ::= IDENT | INT
```

### Constraint Shorthands

| Syntax | Meaning | Equivalent |
|--------|---------|------------|
| `{2}` | exactly 2 | `{2..2}` |
| `{1..3}` | between 1 and 3 | — |
| `{2..}` | at least 2 | `{2..∞}` |
| `{+}` | at least 1 | `{1..}` |
| `{?}` | optional (0 or 1) | `{0..1}` |
| `{*}` | any subset | `{0..}` |
| (omitted) | single select | `{1}` |

### Examples

```yaml
# Basic single-target attack (implicit {1} on children)
attack:
  ? Strike with your blade
  $enemies

# Explicit multi-target
multi-strike [12 MP] {2}:
  ? Hit exactly two targets
  $enemies

# Range-based multi-target
scatter-shot [8 MP] {1..3}:
  ? Hit 1 to 3 enemies
  $enemies

# Boost as named facet (numeric range, single select)
power-attack [10 MP] {boost: 0..3}:
  ? Boost increases damage by 50% per level. Costs 1 BP per boost level.
  $enemies

# Element choice as named facet (enum, single select)
elemental-strike [6 MP] {element: fire, ice, lightning}:
  ? Imbue your blade with the chosen element
  $enemies

# Optional toggle
focused-slash [8 MP] {concentrate: ?: focus}:
  ? If focused, ignores defense but costs double MP
  $enemies

# Multiple facets combined
chaos-barrage [20 MP] {boost: 0..2} {element: fire, ice, lit, dark} {2..4}:
  ? Unleash elemental chaos on multiple targets
  $enemies
  $allies

# Mix/Concoct (select 2 items)
concoct [4 MP] {2}:
  ? Combine two items for a special effect
  $mixables

# Throw any number of items
throw {+}:
  ? Hurl items at the enemy. More items = more damage.
  $throwables
```

### Facet Naming Convention

- Unnamed `{constraint}` applies to children as the **target** facet
- Named `{name: ...}` creates an explicit facet
- Reserved facet names:
  - `target` — the selection from children (implicit or explicit)
  - `boost` — conventional name for enhancement levels
  - `element` — conventional name for elemental choice

---

## UI Derivation

The UI widget type is **derived mechanically** from the facet parameters. No special-casing per "facet type."

### Widget Selection Algorithm

```python
def derive_widget(facet: Facet) -> WidgetType:
    """Derive the appropriate widget from facet parameters."""
    n = len(facet.options)
    min_sel = facet.min
    max_sel = facet.max_effective

    # Trivial: no UI needed
    if n == 0:
        return WidgetType.EMPTY
    if n == 1 and min_sel >= 1:
        return WidgetType.IMPLICIT  # auto-select the only option
    if min_sel == max_sel == n:
        return WidgetType.IMPLICIT  # auto-select all

    # Single-select (min = max = 1)
    if min_sel == 1 and max_sel == 1:
        if is_numeric_range(facet.options):
            return WidgetType.SLIDER
        elif n <= 4:
            return WidgetType.RADIO_INLINE  # horizontal radio buttons
        else:
            return WidgetType.RADIO_LIST    # vertical scrollable list

    # Multi-select
    if n <= 8:
        return WidgetType.CHECKBOX_INLINE
    else:
        return WidgetType.CHECKBOX_LIST     # scrollable with checkboxes


def is_numeric_range(options: tuple) -> bool:
    """Check if options form a contiguous integer range."""
    if not all(isinstance(o, int) for o in options):
        return False
    sorted_opts = sorted(options)
    return sorted_opts == list(range(sorted_opts[0], sorted_opts[-1] + 1))
```

### Widget Types

| Type | Appearance | Interaction |
|------|------------|-------------|
| `EMPTY` | (nothing) | Auto-resolve to empty set |
| `IMPLICIT` | (nothing) | Auto-resolve to forced value(s) |
| `SLIDER` | `[0]──●──[2]──[3]` | ←→ or +/- to adjust |
| `RADIO_INLINE` | `(•) fire  ( ) ice  ( ) lit` | ←→ to select |
| `RADIO_LIST` | Vertical list with cursor | ↑↓ to navigate, z to select |
| `CHECKBOX_INLINE` | `[×] opt1  [ ] opt2  [×] opt3` | z to toggle, c to confirm |
| `CHECKBOX_LIST` | Scrollable checkbox list | ↑↓ navigate, z toggle, c confirm |

### Composition

Multiple non-trivial facets are composed by **vertical stacking**:

```
┌─ skill-name [annotation] ────────────────┐
│                                          │
│ Boost:   [0]──[1]──●──[3]               │  ← SLIDER
│                                          │
│ Element: (•) fire  ( ) ice  ( ) lit     │  ← RADIO_INLINE
│                                          │
│ Targets: (pick 2-4)                     │
│   [×] goblin1     HP: 35/35             │  ← CHECKBOX_LIST
│   [ ] goblin2     HP: 28/35             │
│ › [×] slime1      HP: 50/50             │
│                                          │
│            [c] confirm   [x] back        │
└──────────────────────────────────────────┘
```

### Validation Display

Show selection count and validity inline:

```
Targets: (pick 2-4: 2 selected ✓)
  [×] goblin1
  [×] slime1
  [ ] goblin2
```

When invalid:
```
Targets: (pick 2-4: 1 selected, need 1 more)
  [×] goblin1
  [ ] slime1
  [ ] goblin2
```

---

## Keyboard Controls

### Universal Controls

| Key | Action |
|-----|--------|
| `↑` / `↓` | Navigate within current facet |
| `←` / `→` | Navigate between facets (when multiple) |
| `x` / `Esc` | Go back / cancel |
| `d` | Debug view |
| `q` / `Ctrl+C` | Quit |

### Widget-Specific Controls

| Widget | Keys |
|--------|------|
| SLIDER | `←`/`→` or `+`/`-` to adjust value |
| RADIO_* | `z`/`Enter` to select (confirms immediately if single facet) |
| CHECKBOX_* | `z`/`Space` to toggle, `c` to confirm selection |

### Confirmation

- **Single facet, single-select**: Selecting an option confirms immediately
- **Single facet, multi-select**: Must press `c` to confirm after selecting
- **Multiple facets**: Must press `c` to confirm after all facets are valid

---

## Parser Implementation

### Facet Extraction

```python
# Regex for facet specs in node line
FACET_UNNAMED = re.compile(r'\{(\d+\.\.?\d*|\+|\?|\*)\}')
FACET_NAMED = re.compile(r'\{(\w+):\s*(?:(\d+\.\.?\d*|\+|\?|\*):\s*)?([^}]+)\}')

def parse_constraint(s: str) -> tuple[int, int | None]:
    """Parse constraint string to (min, max)."""
    s = s.strip()
    if s == '+':
        return (1, None)
    if s == '?':
        return (0, 1)
    if s == '*':
        return (0, None)
    if '..' in s:
        parts = s.split('..')
        lo = int(parts[0])
        hi = int(parts[1]) if parts[1] else None
        return (lo, hi)
    n = int(s)
    return (n, n)

def parse_options(s: str, refs: dict[str, list[str]]) -> list[str]:
    """Parse options string to list of option values."""
    s = s.strip()

    # Numeric range: "0..3"
    if re.match(r'^\d+\.\.\d+$', s):
        lo, hi = map(int, s.split('..'))
        return [str(i) for i in range(lo, hi + 1)]

    # Reference: "$enemies"
    if s.startswith('$'):
        ref_name = s[1:]
        return refs.get(ref_name, [])

    # Enumeration: "fire, ice, lightning"
    return [v.strip() for v in s.split(',')]
```

### Node Parsing

```python
def parse_node_facets(line: str, children: list[str], refs: dict) -> dict[str, Facet]:
    """Extract facets from a node line."""
    facets = {}

    # Look for unnamed constraint {N} or {N..M} — applies to children
    for match in FACET_UNNAMED.finditer(line):
        constraint = match.group(1)
        min_sel, max_sel = parse_constraint(constraint)
        facets['target'] = Facet(
            name='target',
            options=tuple(children),
            min=min_sel,
            max=max_sel
        )

    # Look for named facets {name: options} or {name: constraint: options}
    for match in FACET_NAMED.finditer(line):
        name = match.group(1)
        constraint = match.group(2)
        options_str = match.group(3)

        if constraint:
            min_sel, max_sel = parse_constraint(constraint)
        else:
            min_sel, max_sel = 1, 1  # default: single select

        options = parse_options(options_str, refs)
        facets[name] = Facet(
            name=name,
            options=tuple(options),
            min=min_sel,
            max=max_sel
        )

    # Default: if no target facet and has children, single-select from children
    if 'target' not in facets and children:
        facets['target'] = Facet(
            name='target',
            options=tuple(children),
            min=1,
            max=1
        )

    return facets
```

---

## Resolution Integration

### Selection Format for LLM

When passing the selection to the LLM for resolution:

```python
def format_selection_for_llm(selection: Selection, state: str) -> str:
    """Build context string for LLM resolution prompt."""
    lines = [f"Action: {' > '.join(selection.path)}"]

    for name, values in selection.facets.items():
        if not values:
            continue

        if name == 'target':
            # Look up target details from state
            details = get_entity_details(values, state)
            lines.append(f"Targets ({len(values)}):")
            for v, detail in zip(sorted(values), details):
                lines.append(f"  - {detail}")

        elif name == 'boost':
            level = next(iter(values))  # single value
            lines.append(f"Boost Level: {level}")

        elif is_numeric_facet(name, values):
            lines.append(f"{name.title()}: {next(iter(values))}")

        else:
            lines.append(f"{name.title()}: {', '.join(sorted(values))}")

    return '\n'.join(lines)
```

### Example LLM Context

For selection:
```python
Selection(
    path=['skills', 'chaos-barrage'],
    facets={
        'boost': {'2'},
        'element': {'fire'},
        'target': {'goblin1', 'slime1'}
    }
)
```

Generated context:
```
Action: skills > chaos-barrage
Boost Level: 2
Element: fire
Targets (2):
  - Goblin Scout (HP: 35/35)
  - Blue Slime (HP: 50/50)
```

---

## Migration from Current System

### ActionSelection Migration

```python
# Old
@dataclass
class ActionSelection:
    path: list[str]
    picked: list[str] | None = None

# New
@dataclass
class Selection:
    path: list[str]
    facets: dict[str, set[str]]

# Migration helper
def migrate_selection(old: ActionSelection) -> Selection:
    facets = {}
    if old.picked:
        facets['target'] = set(old.picked)
    return Selection(path=old.path, facets=facets)
```

---

## Future Extensions

### Ordered Selection

For skills where selection order matters (e.g., combo chains):

```yaml
chain-lightning {3, ordered}:
  ? Lightning jumps between targets in selected order
  $all-entities
```

The `ordered` flag changes `facets['target']` from `set[str]` to `list[str]`.

### Conditional Facets

Facets that only appear based on other selections:

```yaml
elemental-strike {element: fire, ice}:
  @intensity {if element=fire: 1..3}:  # only for fire
    ? Fire intensity level
  $enemies
```

### Resource Costs in Facets

Declaring costs inline:

```yaml
power-attack {boost: 0..3, cost: "1 BP per level"}:
  $enemies
```

The UI could display cost preview as boost level changes.

### Facet Dependencies

Facets that constrain each other:

```yaml
# Can't select more targets than boost level + 1
multi-shot {boost: 0..3} {1..boost+1}:
  $enemies
```

---

## Summary

The facet system provides:

1. **One primitive**: `Pick(S, min, max)` — all selection types unified
2. **Algebraic composition**: Multiple facets = product space
3. **Derived UI**: Widget type emerges from (|S|, min, max)
4. **Uniform syntax**: Same `{constraint}` grammar everywhere
5. **Extensible**: New facet "types" are just different (S, min, max) shapes

The implementation requires:
1. Extend `action_tree.py` parser for new syntax
2. Generalize `hud.py` widgets from `MultiSelectState` to `FacetState`
3. Update `game.py` selection handling for multi-facet actions
4. Update LLM prompts to include facet values
