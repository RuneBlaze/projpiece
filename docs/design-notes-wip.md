# projpiece: Design Notes (Work in Progress)

*Interview-style design exploration. Living document.*

---

## Lineage

**PenApple** (predecessor, Gemini API Competition 2024):
- Roguelike deckbuilder where cards have no hard-coded logic
- "Text IS the program" — LLM interprets card descriptions in real-time
- Emergent mechanics via wordplay (Letter Remover: Slash → Lash)
- Proved: LLM as rules arbiter enables impossible design spaces

**projpiece** is a spiritual successor. Same thesis, new format.

---

## Core Thesis

> The LLM is a supercharged procedural generation engine.

Traditional roguelikes generate *arrangements* — room layouts, stat blocks, loot tables. Combinatorics.

LLM-powered roguelikes generate *meaning* — enemies that thematically fit, status effects that make narrative sense, items with natural-language effects that *work*.

This is still a JRPG roguelike. The core loop is roguelike. But the degrees of freedom are vastly expanded.

---

## The "Holy Shit" Moments

Where players should feel the LLM difference:

1. **Intelligent enemies** — They communicate, coordinate, can be deceived. Not script-following, but *thinking*.

2. **Alive world** — Encounters that respond to context, NPCs that remember, arcs that feel authored.

3. **Weird items that work** — Natural language effects that the LLM interprets sensibly. No hard-coding needed.

4. **Compound effects** — Second-order, third-order interactions. Combos the designer didn't anticipate but the LLM-as-judge validates.

---

## Run Structure

**The "Arc" model:**
- Runs are structured like light novel / manga arcs (distilled)
- Story with twists, villains, minibosses, final boss
- Self-contained narrative with beginning/middle/end
- Player snowballs in power across the arc

**What persists:**
- Party composition (if player likes the characters)
- Nothing else — relics, temp modifiers, arc progress all reset

**What resets:**
- Relative progress within arc
- Equipment, relics, temporary buffs
- Story state

---

## Building Blocks (The "Build")

Very JRPG-flavored:
- **Party composition** — Who you bring
- **Learned skills** — Skill trees / unlocks within a run
- **Equipment** — Gear with effects
- **Relics** — Passive modifiers (run-specific)

**Maximalist flavor:**
- Skills can be wildly varied
- Characters have gimmicks that actually work (LLM validates)
- Less constrained than traditional JRPG because no hard-coding required

---

## Difficulty & Stakes

- Harder than average JRPG normal mode
- Slay the Spire level — always one bad encounter away from death
- Death = arc reset (roguelike stakes)

---

## Open Questions

### The Problem (Koster's Lens)

What is the player learning to predict?
- The LLM's interpretation tendencies?
- Enemy AI behavior patterns?
- Skill/item interaction spaces?
- All of the above?

What keeps it unsolved? (Prevents "I have the answer")
- LLM unpredictability?
- Procedural enemy generation?
- Arc-specific rule variations?

### The Operational Loop

hypothesis → action → feedback → refine

What's the poke-and-see cycle?
- Turn-by-turn tactical decisions?
- Build decisions (party/skills/items)?
- Narrative decisions (how to approach an arc)?

### Escalation

How do encounters force players to abandon comfortable strategies?
- New enemy types with novel mechanics?
- Arc-specific rules/constraints?
- Enemies that adapt to player patterns?

### Mastery

What does a skilled player know?
- Skill synergies?
- LLM tendencies?
- Party composition theory?
- How to "read" enemy AI intentions?

---

## To Explore Next

- Arc generation: How does an arc get created? Fully LLM? Templated with LLM filling gaps?
- Enemy AI: How much do they "think"? Can they bluff? Coordinate?
- Deception mechanics: Player deceiving enemies — how does this work?
- The "gimmick" space: What kinds of character gimmicks are we imagining?
- Failure states: What happens on death? Any meta-progression?

---

*Last updated: design interview session 1*
