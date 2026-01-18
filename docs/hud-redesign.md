# HUD Redesign: Stream-Based Development Interface

## Philosophy

The HUD serves two masters: experiencing the game and understanding the system. Rather than hiding LLM operations behind game chrome, we expose them as first-class content while preserving game flavor through narration and icons.

**Core principles:**
- State bar is glanceable, always current
- Everything else is a stream (selections, resolutions, sigils)
- No boxes or panels - horizontal rules and indentation only
- Technical details (patches, evals) are visible but visually subordinate
- Game narration (★ lines) provides flavor without obscuring mechanics

---

## Components

### 1. State Bar (top, re-rendered each round)

Vertical layout. Enemies above divider, party below. Stats use icons.

```
─── Round 2 ─────────────────────────────────────────────────

  Goblin Scout    ♥ 4/35   [poison×1]
  Blue Slime      ♥ 19/50
                  ─ ─ ─
  Aether          ♥ 120/150  ◆ 37/60
  Mira            ♥ 69/80    ◆ 100/100

  potion ×3   ether ×2   phoenix down ×1

─────────────────────────────────────────────────────────────
```

**Design notes:**
- `─ ─ ─` is the "front line" divider (enemies/party)
- Status effects in brackets after HP: `[poison×2]`, `[protect:3]`
- Party shows MP with ◆, enemies don't (they have no MP)
- Inventory is a compact single line
- Round header includes round number

### 2. Action Selector (inline in stream)

Not a modal. Breadcrumb shows path, options listed with cursor.

```
▶ Aether › skills

    crescent-arc    [8 MP]   Sweeping slash, all enemies
  › blade-storm     [20 MP]  Devastating flurry, single target
    shadow-step     [12 MP]  Evasion buff, 2 turns

  ↑↓ move   z select   x back
```

**Drilling into target selection:**
```
▶ Aether › skills › blade-storm

  › slime1      ♥ 19/50
    goblin1     ♥ 4/35

  ↑↓ move   z select   x back
```

**After confirmation, collapses to single line:**
```
▶ Aether › skills › blade-storm › slime1  ✓
```

**All selections complete:**
```
▶ Aether › blade-storm › slime1  ✓
▶ Mira › cure › Aether  ✓

  z begin round   x reselect
```

**Design notes:**
- `›` is cursor on current option
- `✓` marks confirmed selections
- Descriptions shown inline (not in separate help area)
- Target selection shows relevant stats (HP for enemies, HP/MP for allies)
- Breadcrumb abbreviates after confirmation (drops intermediate nodes)

### 3. Resolution Stream

Actions resolve in turn order. Each action is a block with nested details.

```
▶ hero: blade-storm > slime1
  │ Aether unleashes a flurry of strikes...
  │ → dice(3,6) + 28 - 3 = 38
  ├─ slime1.hp: 19 → 0
  └─ ★ The slime bursts apart!

▶ mira: cure > hero
  │ → dice(2,6) + 6 = 14
  ├─ hero.hp: 120 → 134
  └─ ★ Healing light washes over Aether.

◎ round-end
  ├─ poison: goblin1 -10 (stacks 2→1)
  └─ goblin1.hp: 4 → 0 → REMOVED
```

**Design notes:**
- `▶` marks actor actions
- `◎` marks phase events (sigils, cleanup)
- `│` for thinking/evaluation lines
- `├─` / `└─` for state changes (patches)
- `★` for narration (the "game flavor" line)
- `→` prefix for formula evaluations
- Patch format: `entity.attr: old → new`

---

## Visual Language

### Markers
| Marker | Meaning |
|--------|---------|
| `▶` | Actor action / selection prompt |
| `◎` | System phase (sigils, cleanup) |
| `★` | Narration (game flavor) |
| `✓` | Confirmed selection |
| `✗` | Death / removal |
| `›` | Cursor (in selector) |
| `→` | Evaluation result |

### Indentation
- State bar: 2-space indent for entity rows
- Stream blocks: no indent for header, 2-space for children
- Tree lines: `│`, `├─`, `└─` for hierarchy

### Stats
- HP: `♥ current/max`
- MP: `◆ current/max`
- Status: `[name×stacks]` or `[name:turns]`

---

## Full Example: One Round

```
─── Round 2 ─────────────────────────────────────────────────

  Goblin Scout    ♥ 35/35  [poison×2]
  Blue Slime      ♥ 50/50
                  ─ ─ ─
  Aether          ♥ 120/150  ◆ 45/60
  Mira            ♥ 80/80    ◆ 100/100

  potion ×3   ether ×2   phoenix down ×1

─────────────────────────────────────────────────────────────

▶ Aether › skills

    crescent-arc    [8 MP]   Sweeping slash, all enemies
  › blade-storm     [20 MP]  Devastating flurry, single target
    shadow-step     [12 MP]  Evasion buff

  ↑↓ move   z select   x back
```

*(user selects blade-storm, then slime1)*

```
▶ Aether › blade-storm › slime1  ✓

▶ Mira › _

  › cure          [12 MP]   Heal one ally
    protect       [10 MP]   Defense buff
    attack
    defend

  ↑↓ move   z select   x back
```

*(user selects cure > Aether)*

```
▶ Aether › blade-storm › slime1  ✓
▶ Mira › cure › Aether  ✓

  z begin round   x reselect
```

*(user presses z, resolution begins)*

```
▶ Aether › blade-storm › slime1  ✓
▶ Mira › cure › Aether  ✓

─────────────────────────────────────────────────────────────

▶ hero: blade-storm > slime1
  │ → dice(3,6) + 28 - 3 = 38
  ├─ slime1.hp: 50 → 12
  └─ ★ Aether's blade dances in a deadly storm!

▶ goblin1: throw-rock > mira
  │ → dice(1,4) + 14 - 7 = 10
  ├─ mira.hp: 80 → 70
  └─ ★ A rock catches Mira off-guard.

▶ mira: cure > hero
  │ → dice(2,6) + 6 = 15
  ├─ hero.hp: 120 → 135
  └─ ★ Warm light knits Aether's wounds.

▶ slime1: tackle > hero
  │ → dice(1,6) + 10 - 9 = 5
  ├─ hero.hp: 135 → 130
  └─ ★ The slime bounces off Aether's guard.

◎ round-end
  ├─ poison: goblin1 -10 (stacks 2→1)
  ├─ goblin1.hp: 35 → 25
  └─ ★ Poison courses through the goblin's veins.
```

*(round 3 begins, state bar re-renders with current values)*

```
─── Round 3 ─────────────────────────────────────────────────

  Goblin Scout    ♥ 25/35  [poison×1]
  Blue Slime      ♥ 12/50
                  ─ ─ ─
  Aether          ♥ 130/150  ◆ 25/60
  Mira            ♥ 70/80    ◆ 88/100

  potion ×3   ether ×2   phoenix down ×1

─────────────────────────────────────────────────────────────

▶ Aether › _
```

---

## Implementation Notes

1. **State bar** re-renders at round start and clears screen above it. Stream accumulates below.

2. **Action selector** reuses existing `ActionTree` navigation logic but renders inline instead of as a panel.

3. **Resolution stream** already has most data in `BattleLog` - restructure markers and add patch/eval formatting.

4. **No scrollback needed** - each round starts fresh. Debug log file captures full history.

5. **Terminal width** - design assumes ~70 chars. State bar entity names may need truncation on narrow terminals.
