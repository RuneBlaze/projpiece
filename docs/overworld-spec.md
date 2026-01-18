# Overworld System Specification

*Design document for the grid-based overworld map system.*

---

## Overview

The overworld is a small 2D grid map connecting encounters. It uses ASCII roguelike rendering with complete separation between data and presentation, enabling headless play (LLM/MCP playtesting) alongside terminal UI.

Key properties:
- Map is a literal ASCII grid (easy to author, WYSIWYG)
- POIs are LLM-resolved via description + sigil (no hardcoded menus)
- Two input modalities: movement and selection
- Stateless rendering: `state → view` is a pure function

---

## XML Structure

```xml
<overworld id="crossbell-outskirts">

  <!-- Terrain legend: glyph → properties -->
  <legend>
    <t g="." pass="1"/>
    <t g="#" pass="0"/>
    <t g="T" pass="1" color="green" danger="0.05"/>  <!-- forest: 5% encounter/step -->
    <t g="~" pass="0" color="blue"/>
    <t g="=" pass="1"/>
    <t g="%" pass="1" danger="0.15"/>  <!-- swamp/rubble: 15% encounter/step -->
  </legend>

  <!-- The map: ASCII grid, CDATA to preserve whitespace -->
  <grid><![CDATA[
########################################
#......................................#
#..TTT............######..~~~~~.......#
#..TTT............#....#..~~~~~.......#
#...T.............#....#..==~==.......#
#.................#....#....~.........#
#.................######....~.........#
#.....................................#
########################################
]]></grid>

  <!-- Player position (mutable) -->
  <player x="3" y="6"/>

  <!-- Points of interest: LLM-resolved via sigils -->
  <pois>
    <poi id="spring" x="12" y="2" glyph="!">
      <name>Healing Spring</name>
      <desc>A crystal-clear spring bubbles up from ancient stone.</desc>
      <sigil phase="interact" type="task">
        Resolve the player's interaction with the healing spring.
        They may drink to restore HP, fill containers, or leave.
      </sigil>
    </poi>

    <poi id="merchant" x="20" y="4" glyph="M">
      <name>Traveling Merchant</name>
      <desc>A weathered merchant with a heavy pack.</desc>
      <sigil phase="interact" type="task">
        Run a shop interaction. The merchant sells basic supplies.
      </sigil>
    </poi>

    <poi id="camp" x="30" y="7" glyph="!" trigger="enter">
      <name>Abandoned Camp</name>
      <desc>Cold ashes and torn canvas. Something happened here.</desc>
      <sigil phase="enter" type="task">
        Describe the scene. 50% chance of ambush encounter.
      </sigil>
    </poi>

    <poi id="exit-east" x="38" y="2" glyph=">">
      <name>Eastern Road</name>
      <desc>The path continues toward Crossbell.</desc>
      <sigil phase="interact" type="auto">
        <transition to="crossbell-city" spawn="west-gate"/>
      </sigil>
    </poi>
  </pois>

  <!-- Visibility state -->
  <fog radius="5" mode="explored"/>

  <!-- Optional: pre-revealed areas or fog mask -->
  <revealed><![CDATA[
0000000000000000000000000000000000000000
0000000000000000000000000000000000000000
0001111111111000000000000000000000000000
0001111111111000000000000000000000000000
0001111111111000000000000000000000000000
0001111111111000000000000000000000000000
0001111111111000000000000000000000000000
0000000000000000000000000000000000000000
0000000000000000000000000000000000000000
]]></revealed>

  <!-- Flags for one-time events -->
  <flags>
    <flag id="spring.visited" value="false"/>
    <flag id="camp.ambush-triggered" value="false"/>
  </flags>

  <!-- Rendering hints (optional, for terminal UI) -->
  <ui-hints>
    <viewport width="21" height="11"/>
    <colors>
      <color g="@" fg="white" bold="1"/>
      <color g="!" fg="yellow" bold="1"/>
      <color g="M" fg="cyan"/>
      <color g=">" fg="magenta"/>
    </colors>
  </ui-hints>

</overworld>
```

---

## State Architecture

The game state follows a **lens/optics** pattern where `PartyState` is the persistent thread running through both overworld and battle contexts.

```
┌─────────────────────────────────────────────────────────┐
│ GameState                                               │
├─────────────────────────────────────────────────────────┤
│ ┌─────────────────────────────────────────────────────┐ │
│ │ OverworldState                                      │ │
│ │   map, fog, flags, player_pos, current_map_id       │ │
│ └─────────────────────────────────────────────────────┘ │
│ ┌─────────────────────────────────────────────────────┐ │
│ │ PartyState  ← persistent across all contexts        │ │
│ │   characters, inventory, money, quest_flags         │ │
│ └─────────────────────────────────────────────────────┘ │
│ ┌─────────────────────────────────────────────────────┐ │
│ │ mode: "overworld" | "battle" | "dialogue" | ...     │ │
│ └─────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### Battle as "Zoomed In" Party + Ephemeral State

When entering battle, we focus on `PartyState` and augment with ephemeral data:

```
GameState.party ──┐
                  │   zoom in + augment
                  ▼
┌─────────────────────────────────────────────────────────┐
│ BattleState = PartyState × EphemeralState               │
├─────────────────────────────────────────────────────────┤
│ PartyState (lens from GameState)                        │
│   - characters: hp, sp, skills, equipment               │
│   - inventory: usable items                             │
│                                                         │
│ EphemeralState (created for battle, discarded after)    │
│   - enemies: hp, sp, skills, ai                         │
│   - battlefield: turn_order, terrain, hazards           │
│   - round, phase, active_actor                          │
│   - battle-only sigils                                  │
└─────────────────────────────────────────────────────────┘
```

### State Transitions

```
enter_battle(game: GameState, board: BattleBoard) -> BattleState:
    return BattleState(
        party = game.party,           # same reference (lens)
        enemies = board.enemies,      # ephemeral
        battlefield = board.field,    # ephemeral
    )

exit_battle(game: GameState, battle: BattleState) -> GameState:
    # party changes (HP loss, item use) already reflected via lens
    # enemies/battlefield discarded
    return game.with_mode("overworld")
```

### XML Representation

**Game State (full save)**
```xml
<game-state>
  <mode>overworld</mode>

  <!-- Persistent party - same structure used in battle -->
  <party>
    <character id="lloyd" hp="120" max-hp="150" sp="45" max-sp="60">
      <skills>
        <skill id="burning-heart"/>
        <skill id="arc-slash"/>
      </skills>
      <equipment weapon="tonfas" armor="leather"/>
    </character>
    <character id="elie" hp="80" max-hp="80" sp="30" max-sp="100">
      <!-- ... -->
    </character>
    <inventory>
      <item id="healing-balm" qty="3"/>
      <item id="ep-charge" qty="1"/>
    </inventory>
    <money>5000</money>
  </party>

  <!-- Overworld state for current map -->
  <overworld id="crossbell-outskirts">
    <player x="12" y="5"/>
    <revealed><!-- bitmask or coords --></revealed>
    <flags>
      <flag id="spring.visited" value="true"/>
    </flags>
  </overworld>

  <!-- Optional: other visited maps' persistent state -->
  <visited-maps>
    <map id="crossbell-city">
      <flags><!-- city-specific flags --></flags>
    </map>
  </visited-maps>
</game-state>
```

**Battle State (runtime only, not saved)**
```xml
<battle-state board="goblin_ambush">
  <!-- Party: same structure, focused -->
  <party>
    <!-- exact same as game-state party -->
  </party>

  <!-- Ephemeral: enemies -->
  <enemies>
    <enemy id="goblin1" hp="30" max-hp="30" sp="10">
      <skills><skill id="slash"/></skills>
    </enemy>
    <enemy id="goblin2" hp="30" max-hp="30" sp="10">
      <skills><skill id="slash"/></skills>
    </enemy>
  </enemies>

  <!-- Ephemeral: battlefield -->
  <battlefield>
    <turn-order>lloyd, goblin1, elie, goblin2</turn-order>
    <round>1</round>
    <phase>planning</phase>
  </battlefield>
</battle-state>
```

---

## Data Model

> **Note:** The XML is the data model. There are no concrete Python dataclasses mirroring the XML structure. The dataclasses below are **schema documentation** only—they describe the shape of the XML for human readers. Actual code uses `lxml.etree` with XPath queries for reads and `xml_patch.py` for mutations. This keeps a single source of truth and allows the LLM to read/write state directly.

```python
# === Schema Documentation (not concrete code) ===

# === Persistent State ===

@dataclass
class Character:
    id: str
    hp: int
    max_hp: int
    sp: int
    max_sp: int
    skills: list[str]
    equipment: dict[str, str]

@dataclass
class PartyState:
    """Persistent across overworld and battle."""
    characters: list[Character]
    inventory: dict[str, int]  # item_id -> quantity
    money: int

@dataclass
class OverworldState:
    """Current map state."""
    id: str
    width: int
    height: int
    terrain: list[list[str]]
    legend: dict[str, Tile]
    player_pos: tuple[int, int]
    pois: dict[str, POI]
    revealed: set[tuple[int, int]]
    fog_radius: int
    flags: dict[str, bool]

@dataclass
class GameState:
    """Root state object."""
    mode: str  # "overworld", "battle", "dialogue"
    party: PartyState
    overworld: OverworldState
    visited_maps: dict[str, MapFlags]  # persistent flags per map

# === Ephemeral State (battle only) ===

@dataclass
class Enemy:
    id: str
    hp: int
    max_hp: int
    sp: int
    max_sp: int
    skills: list[str]

@dataclass
class BattleState:
    """Runtime battle state. Party is a lens into GameState."""
    party: PartyState  # same reference as GameState.party
    enemies: list[Enemy]
    turn_order: list[str]
    round: int
    phase: str

# === Supporting Types ===

@dataclass
class Tile:
    glyph: str
    passable: bool
    color: str | None = None
    danger: float = 0.0  # encounter chance per step

@dataclass
class POI:
    id: str
    x: int
    y: int
    glyph: str
    name: str
    desc: str
    trigger: str  # "interact" or "enter"
    sigils: list[Sigil]
```

---

## View Model (Output)

> **Note:** Like the data model, these are schema documentation. The actual `describe()` function returns a dict or structured output derived from the XML state.

```python
# === Schema Documentation ===

@dataclass
class OverworldView:
    """Returned by describe(). Complete info for rendering or LLM."""

    # The rendered map (ASCII, fog applied, entities overlaid)
    map: str

    # Modal state (None = movement mode)
    modal: Modal | None

    # Valid inputs for current state
    valid_input: ValidInput

@dataclass
class Modal:
    """Active when POI interaction requires input."""
    source: str           # POI id
    prompt: str           # Description/question
    options: list[Option] # Available choices with PKs

@dataclass
class Option:
    pk: str    # Primary key for selection
    label: str # Display text

@dataclass
class ValidInput:
    mode: str  # "move" or "select"
    valid: list[str]  # directions or PKs
```

---

## Input Interface

MUD-style command strings. Single `command()` entry point.

```python
def command(state: OverworldState, cmd: str) -> OverworldState:
    """
    Parse and execute a command string.
    Returns new state (or same state if invalid).
    """
```

### Command Grammar

```
command     := move | interact | select | wait
move        := "move" <path>
interact    := "interact"
select      := "select" <pk>
wait        := "wait"

path        := [direction]+          # sequence of directions
direction   := "n"|"s"|"e"|"w"|"ne"|"nw"|"se"|"sw"
            |  "1"|"2"|"3"|"4"|"5"|"6"|"7"|"8"|"9"  # numpad
            |  "h"|"j"|"k"|"l"|"y"|"u"|"b"|"n"      # vim

pk          := <string>              # primary key from modal options
```

### Examples

```
move nnne          # north, north, north, east
move 88846         # same using numpad
move kkkl          # same using vim keys
move 444466        # west west west west east east
interact           # trigger POI at current position
select drink       # choose option with pk="drink"
wait               # pass time, stay in place
```

### Direction Reference

```
       vim    numpad
       y k u   7 8 9
       h . l   4 5 6
       b j n   1 2 3

cardinal:  n/k/8=north  s/j/2=south  e/l/6=east  w/h/4=west
diagonal:  ne/u/9  nw/y/7  se/n/3  sw/b/1
wait:      ./5
```

### Execution Semantics

- `move <path>`: Execute steps sequentially. Stop early if:
  - Hit impassable terrain
  - Trigger an `enter` POI (modal opens)
  - Path exhausted
- `interact`: Only valid at POI with `trigger="interact"`. Opens modal.
- `select <pk>`: Only valid when modal is active. Resolves choice.
- `look`: No state change, just return current view.
- `wait`: Advance time/triggers without moving.

### Future Commands (extensible)

```
use <item>         # use inventory item
talk <npc>         # initiate dialogue (if adjacent)
examine <target>   # get detailed description
inventory          # list carried items
```

---

## Core Functions

```python
def load_overworld(xml: str) -> OverworldState:
    """Parse XML into state."""

def describe(state: OverworldState) -> OverworldView:
    """Pure function: state → view for rendering/LLM."""

def move(state: OverworldState, direction: str) -> OverworldState:
    """Apply movement, trigger enter-POIs, update fog."""

def interact(state: OverworldState) -> OverworldState:
    """Trigger interact-POI at player position, may create modal."""

def select(state: OverworldState, pk: str) -> OverworldState:
    """Resolve modal selection, execute sigil."""

def get_valid_moves(state: OverworldState) -> list[str]:
    """Return passable directions from player position."""

def render_map(state: OverworldState) -> str:
    """Render ASCII map with fog and entities overlaid."""
```

---

## LLM Integration

POIs use sigils (same system as battle). When a POI is triggered:

1. Build context from `<desc>` and surrounding state
2. Execute sigil (auto/hint/task)
3. If sigil needs player choice → generate modal with PKs
4. Player selects → continue sigil resolution

Example flow for healing spring:

```
Player presses interact at (12, 2)
  → POI "spring" has trigger="interact"
  → Execute sigil phase="interact"
  → LLM generates options:
      {
        "prompt": "The spring's water glows faintly. What do you do?",
        "options": [
          {"pk": "drink", "label": "Drink deeply"},
          {"pk": "fill", "label": "Fill your canteen"},
          {"pk": "examine", "label": "Examine the runes"},
          {"pk": "leave", "label": "Leave"}
        ]
      }
  → Modal created, view updated
  → Player selects "drink"
  → LLM resolves: heal party, narrate effect
  → Modal cleared, back to movement mode
```

---

## MCP Server Interface

Two tools total:

```python
@server.tool("describe")
def describe_tool() -> dict:
    """Return current OverworldView. No state change."""
    view = describe(game_state)
    return {
        "map": view.map,
        "modal": view.modal,
        "valid_commands": view.valid_commands
    }

@server.tool("command")
def cmd(command: str) -> dict:
    """
    Execute a command string. Returns new view.

    Examples:
      command("move nnne")
      command("move 444466")
      command("interact")
      command("select drink")
      command("wait")
    """
    global game_state
    game_state = execute_command(game_state, command)
    return describe()
```

That's 2 tools. An LLM plays by calling `describe()` then `command()`.

---

## Example Session (Headless)

```
> describe()
{
  "map": "########\n#..@...#\n#......#\n########",
  "modal": null,
  "valid_commands": ["move <path>", "wait"]
}

> command("move ee")
{
  "map": "########\n#....@!#\n#......#\n########",
  "modal": {
    "source": "ambush",
    "prompt": "Goblins leap from the shadows!",
    "options": [
      {"pk": "fight", "label": "Draw weapons"},
      {"pk": "flee", "label": "Run!"}
    ]
  },
  "valid_commands": ["select fight", "select flee"]
}

> command("select fight")
{
  "transition": "battle",
  "board": "boards/goblin_ambush.xml"
}
```

Note: `move ee` stopped after second step because it triggered an `enter` POI.

---

## Terminal Rendering

The terminal UI renders `OverworldView`:

```
┌─ Crossbell Outskirts ─────────────────┐
│ ################                      │
│ #..TTT....!....?????????????????????? │
│ #..TTT.........?????????????????????? │
│ #...T....@.....?????????????????????? │
│ #..............?????????????????????? │
│ #..............?????????????????????? │
│ ################?????????????????????? │
├───────────────────────────────────────┤
│ HP: 45/50  SP: 12/20                  │
│ [hjkl] move  [space] interact         │
└───────────────────────────────────────┘
```

When modal is active:

```
┌─ Healing Spring ──────────────────────┐
│                                       │
│ A crystal-clear spring bubbles up     │
│ from ancient stone. The water glows   │
│ with a faint azure light.             │
│                                       │
│ ┌─────────────────────────────────┐   │
│ │ 1. Drink deeply                 │   │
│ │ 2. Fill your canteen            │   │
│ │ 3. Examine the runes            │   │
│ │ 4. Leave                        │   │
│ └─────────────────────────────────┘   │
│                                       │
│ [1-4] select                          │
└───────────────────────────────────────┘
```

---

## File Structure

```
src/projpiece/
├── overworld.py        # State, load, move, interact, select
├── overworld_render.py # render_map(), terminal UI (optional)
└── mcp_overworld.py    # MCP server wrapper (4 tools)

boards/
├── demo.xml            # Battle board (existing)
└── overworld/
    ├── crossbell_outskirts.xml
    └── crossbell_city.xml
```

---

## Design Decisions

1. **Fog: Hybrid mode**
   - Explored tiles permanently reveal terrain
   - Entities (NPCs, moving things) only visible within active radius
   - Gives sense of progress while maintaining tactical uncertainty

2. **Party display: Single `@`**
   - Party moves as one unit
   - Simpler movement logic, cleaner map

3. **Random encounters: Zone-based danger**
   - Certain terrain types have encounter chance (forest, swamp, etc.)
   - Defined in legend: `<t g="T" pass="0" danger="0.1"/>` (10% per step)
   - POIs still exist for scripted encounters
   - Middle ground between predictable and classic JRPG

4. **Map transitions: Instant**
   - Immediate state swap to new overworld
   - No loading screens or transition narration

---

## Open Questions (Remaining)

1. **Save triggers**: When does auto-save occur? (POIs, map transitions, manual only?)
2. **Save deletion**: Roguelike-style delete-on-load, or traditional keeps?
3. **Multiple slots**: Single save file or multiple slots?

---

*Last updated: overworld design session*
