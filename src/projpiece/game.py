"""JRPG Game Loop with LLM-driven combat via Google GenAI function calling."""

import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich import print as rprint
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.tree import Tree

from . import debug_log as dlog
from .action_tree import (
    ActionNode,
    ActionTree,
    Selection,
    build_action_schema,
    encode_auto_facet,
    get_action_nodes,
    get_paths,
    parse_auto_value,
    parse_multi_action_trees,
)
from .formula import build_context_from_xml, eval_formula
from .hud import (
    BattleLog,
    console,
    get_path_description,
    render_battle_hud,
    select_action_keyboard,
)
from .sigil import gather_hints, process_sigils
from .xml_patch import PatchChange, PatchResult, apply_patch

load_dotenv()


# === LLM Status Indicator ===


@contextmanager
def llm_status(message: str = "Thinking..."):
    """Show a spinner while waiting for LLM response."""
    with console.status(f"[yellow]{message}[/yellow]", spinner="dots"):
        yield


# === Data Classes ===


@dataclass
class PlannedAction:
    actor_id: str
    action_path: list[str] | None = None  # For party members (chosen by human)
    action_tree: ActionTree | None = None  # For party members
    enemy_action: str | None = None  # For enemies (pre-generated description)




# === Tool Declarations ===

generate_actions_declaration = {
    "name": "generate_actions",
    "description": "Generate action trees for all party members in a single DSL block.",
    "parameters": {
        "type": "object",
        "properties": {
            "action_trees_dsl": {
                "type": "string",
                "description": """All action trees in DSL format. Shared $refs and @subtrees are defined once at the top.
Use --- to separate each character's tree.

Syntax:
- $ref = val1, val2           # leaf reference (expands to leaves)
- @subtree:                   # subtree definition (reusable branch)
    node:
      children...
- @subtree                    # use subtree (expands as branch)

Example:

$enemies = goblin1, slime1
$allies = hero, mira

@items:
  ? Use an item from inventory
  potion [3 left]:
    ? Restore 50 HP
    $allies
  ether [2 left]:
    ? Restore 30 MP
    $allies

---
hero:
  ? Aether, the Blade Dancer
  attack:
    ? Strike with your blade
    $enemies
  skills:
    crescent-arc [8 MP]:
      ? Sweeping slash
      all-enemies
  @items
  defend

---
mira:
  ? Mira, the White Mage
  attack:
    $enemies
  skills:
    cure [12 MP]:
      $allies
  @items
  defend
""",
            },
        },
        "required": ["action_trees_dsl"],
    },
}

generate_enemy_actions_declaration = {
    "name": "generate_enemy_actions",
    "description": "Pre-determine what actions each enemy will take this round.",
    "parameters": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "description": "Array of enemy actions",
                "items": {
                    "type": "object",
                    "properties": {
                        "enemy_id": {
                            "type": "string",
                            "description": "The enemy's id",
                        },
                        "action": {
                            "type": "string",
                            "description": "The action path (e.g., 'slash > hero')",
                        },
                    },
                    "required": ["enemy_id", "action"],
                },
            },
        },
        "required": ["actions"],
    },
}

apply_patch_declaration = {
    "name": "apply_patch",
    "description": "Apply XML patch operations to modify the game state.",
    "parameters": {
        "type": "object",
        "properties": {
            "narration": {
                "type": "string",
                "description": "Flavor text describing what happens (be creative!)",
            },
            "ops": {
                "type": "array",
                "description": "List of patch operations",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": ["set_attr", "set_text", "insert", "remove", "move"],
                            "description": "Operation type",
                        },
                        "path": {
                            "type": "string",
                            "description": "XPath to target element (required for all ops)",
                        },
                        "attr": {
                            "type": "string",
                            "description": "Attribute name (required for set_attr)",
                        },
                        "value": {
                            "type": "string",
                            "description": "New value with {{ @attr }} expressions (required for set_attr, set_text)",
                        },
                        "xml": {
                            "type": "string",
                            "description": "XML string to insert (required for insert)",
                        },
                        "position": {
                            "type": "string",
                            "enum": ["append", "prepend", "before", "after"],
                            "description": "Insert position (optional for insert/move, default: append)",
                        },
                        "to": {
                            "type": "string",
                            "description": "XPath to destination (required for move)",
                        },
                    },
                    "required": ["op", "path"],
                },
            },
            "done": {
                "type": "boolean",
                "description": "Set true to signal completion (for cleanup/boundary phases only, use qed for resolution).",
            },
        },
        "required": ["narration", "ops"],
    },
}

qed_declaration = {
    "name": "qed",
    "description": "Signal that the current action is fully resolved. Call this when done.",
    "parameters": {
        "type": "object",
        "properties": {},
    },
}

eval_formula_declaration = {
    "name": "eval_formula",
    "description": "Evaluate a Lua snippet with dice/chance helpers and return result/stdout. Globals: self, target, state; ids like hero/mira are globals. Non-identifier ids get an alias by replacing non-alnum with '_' and prefixing '_' if needed (goblin1 -> goblin_1). Use direct fields like self.atk/target.def (not self.stats.atk).",
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "self_id": {"type": "string"},
            "target_id": {"type": "string"},
            "seed": {"type": "integer"},
        },
        "required": ["code"],
    },
}

# === Prompts ===

PLANNING_PROMPT = """You are a JRPG battle system. Generate action trees for all party members for this round.

You have access to:
- eval_formula: Evaluate Lua expressions (dice(), chance(), entity stats like hero.hp, mira.mp)
- generate_actions: Output the action trees DSL

NOTE: Cleanup (removing dead entities, expired effects) is handled automatically. Focus on generating action trees.

Action tree DSL format:
- $ref = val1, val2     # define reusable leaf references
- @subtree:             # define reusable subtree (shared across characters)
    node:
      children...
- @subtree              # use subtree (expands inline)
- node:                 # branch with children
  ? description         # help text
  $ref                  # expands to leaves
  leaf [annotation]     # terminal with cost info

Rules:
- Include ALL valid actions from each character's skills
- Only include skills they can afford (check MP)
- Define @items: subtree once with all usable items (qty > 0)
- Use @items in each character's tree to share inventory
- Add descriptions (?) from the skill's <description>
- Use $enemies and $allies refs

Call generate_actions with the action_trees_dsl."""

ENEMY_PLANNING_PROMPT = """You are a JRPG battle AI. Decide what action each enemy will take this round.

You have access to:
- eval_formula: Evaluate Lua expressions (dice(), chance(), entity stats)
- generate_enemy_actions: Output the enemy action plans

NOTE: Cleanup (removing dead entities, expired effects) is handled automatically. Focus on generating enemy actions.

Consider:
- Enemy skills and their effects
- Current HP of enemies and party members
- Tactical decisions (focus fire, use special abilities when appropriate)
- Planning hints in the game state
- Be challenging but fair

Call generate_enemy_actions with enemy actions."""

RESOLVE_ACTION_PROMPT = """You are a JRPG battle engine. Execute this action by calling apply_patch.

You may call eval_formula to compute dice/chance results. It runs Lua 5.4 and returns:
{{"result": any, "stdout": "...", "error": "..."}}. Available in Lua: dice(), chance(), clamp(),
self, target, state, and entity id globals (hero, mira, goblin1, slime1, etc).
Use direct fields like hero.atk, mira.def, slime1.hp.

Actor: {actor}
Action: {action_path}
Description: {action_description}
Actor type: {actor_type}
{multiselect_context}

Follow the action's description when resolving effects (damage formula, healing amount, status effects, etc.).

CRITICAL - Expression syntax uses DOUBLE BRACES:
- "{{{{ @hp - 25 | min: 0 }}}}" - subtract 25 from hp, floor at 0
- "{{{{ @mp - 8 }}}}" - subtract 8 from mp
- "{{{{ @hp + 50 | max: @max-hp }}}}" - add 50, cap at max-hp
- "{{{{ @qty - 1 }}}}" - decrement quantity

You MUST use {{{{ }}}} (double braces), not single braces!

Rules:
- Calculate damage: attacker's atk - defender's def (minimum 1)
- Deduct MP/item qty as needed
- Apply status effects
- DON'T modify turn order (handled separately)
- Remove enemies at 0 HP
- Log action in <action-log>
- Call qed when the action is FULLY resolved (including all second-order effects)
- If all targets are invalid/missing, do not apply ops; just narrate failure
- NEVER duplicate ops - each target should only be affected once per action

SECOND ORDER EFFECTS:
Some elements have [SECOND ORDER EFFECT: ...] markers. When you affect such an element,
you MUST preserve this marker in your event log, e.g.:
  <event>Fireball hits oil-barrel-1! [SECOND ORDER EFFECT: 25 fire damage to all units in area]</event>
Then handle the second-order effect in a follow-up apply_patch call before calling qed.
{active_effects}
Example ops for "hero attacks goblin1 for 20 damage":
[
  {{"op": "set_attr", "path": "//enemy[@id='goblin1']", "attr": "hp", "value": "{{{{ @hp - 20 | min: 0 }}}}"}},
  {{"op": "insert", "path": "//action-log", "position": "append", "xml": "<event>Aether strikes Goblin Scout for 20 damage!</event>"}}
]

Current game state:
{state}"""

ROUND_BOUNDARY_PROMPT = """You are a JRPG battle engine. Process round boundary effects by calling apply_patch.

You may call eval_formula to compute dice/chance results. It runs Lua 5.4 and returns:
{{"result": any, "stdout": "...", "error": "..."}}. Available in Lua: dice(), chance(), clamp(),
self, target, state, and entity id globals (hero, mira, goblin1, slime1, etc).
Use direct fields like hero.atk, mira.def, slime1.hp.

Round {round_num} is {phase}.

Tasks to process:
{tasks}

CRITICAL - Expression syntax uses DOUBLE BRACES:
- "{{{{ @hp - 25 | min: 0 }}}}" - subtract 25 from hp, floor at 0

Rules:
- Process each task with appropriate narration
- Log events in <action-log>
- Remove dead enemies (HP <= 0)
- Set done=true in apply_patch when all tasks are handled
- If all targets are invalid/missing, do not apply ops; just narrate failure

Current game state:
{state}"""

CLEANUP_PROMPT = """Perform end-of-round cleanup. Only remove:
- Dead entities (HP <= 0)
- Expired status effects (turns/stacks/countdown <= 0)

If nothing to clean up, just say "Nothing to clean up".
Otherwise call apply_patch with the remove ops and done=true.

Current game state:
{state}"""

RESOLVE_CONTINUATION_PROMPT = """Next action to resolve:

Actor: {actor}
Action: {action_path}
Description: {action_description}
Actor type: {actor_type}
{multiselect_context}{active_effects}
Current game state:
{state}"""

RESOLVE_ROUND_END_PROMPT = """Round end phase. Process these effects:
{effects_section}
These effects happen at the end of every round. Apply any damage, healing, status changes,
countdowns, and triggered abilities described above. Narrate what happens.

CRITICAL - Expression syntax uses DOUBLE BRACES:
- "{{{{ @hp - 10 | min: 0 }}}}" - subtract 10 from hp, floor at 0

Call apply_patch to apply effects, then call qed when done.

Current game state:
{state}"""

RESOLVE_CLEANUP_PROMPT = """Final cleanup. Verify and fix any issues:

1. **Verify narrated effects**: Check that all narrated effects from this round are reflected in the state. Fix any discrepancies.

2. **Remove dead entities**: Any character/enemy/summon with HP <= 0 should be removed.

3. **Clean expired effects**: Remove status effects where turns/stacks/countdown <= 0.

Call apply_patch if fixes needed, then call qed. If everything looks correct, just call qed.

Current game state:
{state}"""

INITIAL_STATE = """<game-state turn="1">
  <ui-hints>
    <row id="enemies" xpath="//enemy" label="front"/>
    <row id="party" xpath="//character" label="back"/>
    <stat id="hp" attr="hp" max="max-hp" symbol="♥" color="red"/>
    <stat id="mp" attr="mp" max="max-mp" symbol="◆" color="blue" for="party"/>
  </ui-hints>
  <party>
    <character id="hero" name="Aether" class="Blade Dancer" hp="120" max-hp="150" mp="45" max-mp="60" atk="28" def="18" spd="24">
      <skills>
        <skill id="attack" name="Attack" mp="0">
          <description>A swift strike with your blade. Damage: 1d8 + atk - def/2</description>
        </skill>
        <skill id="crescent-arc" name="Crescent Arc" mp="8" target="all-enemies">
          <description>A sweeping slash that cuts through all foes in a wide arc. Damage: 2d6 + atk - def/2</description>
        </skill>
        <skill id="blade-storm" name="Blade Storm" mp="20" target="single">
          <description>Unleash a devastating flurry of strikes on one enemy. Damage: 3d6 + atk - def/2</description>
        </skill>
        <skill id="shadow-step" name="Shadow Step" mp="12" target="self">
          <description>Vanish into shadow, greatly increasing evasion for 2 turns.</description>
        </skill>
        <skill id="defend" name="Defend" mp="0" target="self">
          <description>Brace for impact, halving incoming damage until next turn.</description>
        </skill>
      </skills>
      <status />
    </character>
    <character id="mira" name="Mira" class="White Mage" hp="80" max-hp="80" mp="100" max-mp="100" atk="12" def="14" spd="18">
      <skills>
        <skill id="attack" name="Attack" mp="0">
          <description>A reluctant swing of your staff. Damage: 1d6 + atk - def/2</description>
        </skill>
        <skill id="cure" name="Cure" mp="12" target="single-ally">
          <description>Restore moderate HP to one ally with healing light. Heal: 2d6 + 6</description>
        </skill>
        <skill id="cura" name="Cura" mp="28" target="all-allies">
          <description>Bathe the entire party in restorative radiance. Heal: 2d6 + 4</description>
        </skill>
        <skill id="protect" name="Protect" mp="10" target="single-ally">
          <description>Raise an ally's defense for 3 turns.</description>
        </skill>
        <skill id="holy" name="Holy" mp="35" target="single">
          <description>Call down sacred light to smite a foe. Damage: 3d8 + mag - res/2</description>
        </skill>
        <skill id="defend" name="Defend" mp="0" target="self">
          <description>Brace for impact, halving incoming damage until next turn.</description>
        </skill>
      </skills>
      <status />
    </character>
    <inventory>
      <item id="potion" name="Potion" qty="3">
        <description>Restores 50 HP to one ally.</description>
      </item>
      <item id="ether" name="Ether" qty="2">
        <description>Restores 30 MP to one ally.</description>
      </item>
      <item id="phoenixdown" name="Phoenix Down" qty="1">
        <description>Revives a fallen ally with minimal HP.</description>
      </item>
      <item id="antidote" name="Antidote" qty="2">
        <description>Cures poison.</description>
      </item>
    </inventory>
  </party>
  <battlefield>
    <enemies>
      <enemy id="goblin1" name="Goblin Scout" hp="35" max-hp="35" atk="14" def="8" spd="20">
        <skills>
          <skill id="slash" name="Slash">
            <description>A crude but effective knife attack. Damage: 1d6 + atk - def/2</description>
          </skill>
          <skill id="throw-rock" name="Throw Rock">
            <description>Hurl a rock from a distance. Damage: 1d4 + atk - def/2</description>
          </skill>
        </skills>
        <status>
          <status id="poison" stacks="2" on="goblin1">
            <sigil when="round-start" auto="damage:goblin1:{{ @stacks * 5 }}"/>
            <sigil when="round-start" task="Narrate: goblin1 takes {{ @stacks * 5 }} poison damage"/>
            <sigil when="round-end" auto="@stacks -= 1; remove-self if @stacks = 0"/>
          </status>
        </status>
        <sigil when="planning" hint="Goblin Scout is cunning - prefers to throw rocks at mages"/>
      </enemy>
      <enemy id="slime1" name="Blue Slime" hp="50" max-hp="50" atk="10" def="6" spd="12">
        <skills>
          <skill id="tackle" name="Tackle">
            <description>Throw its gelatinous body at a target. Damage: 1d6 + atk - def/2</description>
          </skill>
          <skill id="dissolve" name="Dissolve" target="single">
            <description>Secrete acid that damages. Damage (100%): 2d4 + atk - def/2</description>
          </skill>
          <skill id="split" name="Split" condition="hp-below-50">
            <description>Divide into two smaller slimes when wounded.</description>
          </skill>
        </skills>
        <status />
        <sigil when="resolution" hint="slime1: weak to fire (2x damage), resistant to physical (half damage)"/>
        <sigil when="round-start" if="@hp &lt; 25" task="Blue Slime attempts to Split! Spawn slime-2 with half HP."/>
      </enemy>
    </enemies>
    <turn-order>
      <next actor="hero" />
      <queued actor="goblin1" />
      <queued actor="mira" />
      <queued actor="slime1" />
    </turn-order>
  </battlefield>
  <action-log />
</game-state>"""


# === Helper Functions ===


def get_turn_order(state: str) -> list[str]:
    """Extract the full turn order from state."""
    actors = []
    # Get next
    next_match = re.search(r'<next actor="([^"]+)"', state)
    if next_match:
        actors.append(next_match.group(1))
    # Get queued
    for match in re.finditer(r'<queued actor="([^"]+)"', state):
        actors.append(match.group(1))
    return actors


def get_party_ids(state: str) -> list[str]:
    """Get all party member IDs."""
    return re.findall(r'<character id="([^"]+)"', state)


def get_enemy_ids(state: str) -> list[str]:
    """Get all enemy IDs."""
    return re.findall(r'<enemy id="([^"]+)"', state)


def is_enemy(actor_id: str, state: str) -> bool:
    """Check if an actor is an enemy."""
    return f'enemy id="{actor_id}"' in state


def get_autonomous_hint(state: str, actor_id: str) -> str | None:
    """Check if actor has <autonomous> element, return hint text if so."""
    from lxml import etree
    root = etree.fromstring(state.encode())

    # Find the actor element
    actor = root.xpath(f"//*[@id='{actor_id}']")
    if not actor:
        return None
    actor = actor[0]

    # Check for direct <autonomous> child
    autonomous = actor.find("autonomous")
    if autonomous is not None:
        return autonomous.text or ""

    # Check for <autonomous> inside <status>
    autonomous = actor.find(".//status/autonomous")
    if autonomous is not None:
        return autonomous.text or ""

    return None


def display_tree_rich(tree: ActionTree, title: str) -> None:
    """Display the action tree using rich Tree widget."""

    def add_nodes(rich_node, action_node: ActionNode):
        label = action_node.name
        if action_node.annotation:
            label += f" [dim]\\[{action_node.annotation}][/dim]"
        if action_node.description:
            label += f" [italic dim]- {action_node.description}[/italic dim]"
        child_rich = rich_node.add(label)
        for child in action_node.children:
            add_nodes(child_rich, child)

    rich_tree = Tree(f"[bold]{title}[/bold]")
    for root in tree.roots:
        root_label = root.name
        if root.annotation:
            root_label += f" [dim]\\[{root.annotation}][/dim]"
        if root.description:
            root_label += f" [italic dim]- {root.description}[/italic dim]"
        root_node = rich_tree.add(root_label)
        for child in root.children:
            add_nodes(root_node, child)
    rprint(rich_tree)


def _build_selection_context(selection: Selection, state: str) -> str:
    """Build context string for action facets."""
    if not selection.facets:
        return ""

    from lxml import etree

    root = etree.fromstring(state.encode())
    lines = []

    def _detail_for_value(value: str) -> str:
        item_elem = root.xpath(f"//item[@id='{value}' or @name='{value}']")
        if item_elem:
            desc = item_elem[0].find("description")
            desc_text = desc.text.strip() if desc is not None and desc.text else ""
            qty = item_elem[0].get("qty", "?")
            return f"{value} (qty: {qty}): {desc_text}".rstrip()

        target = root.xpath(f"//*[@id='{value}']")
        if target:
            name = target[0].get("name", value)
            hp = target[0].get("hp", "?")
            max_hp = target[0].get("max-hp", "?")
            return f"{name} (HP: {hp}/{max_hp})"

        return value

    for name, values in selection.facets.items():
        if not values:
            continue
        auto_info = parse_auto_value(next(iter(values))) if len(values) == 1 else None
        if auto_info:
            min_sel, max_sel, options = auto_info
            max_label = max_sel if max_sel is not None else "?"
            if name == "target":
                lines.append(f"Targets: AUTO ({min_sel}..{max_label})")
                if options:
                    for value in options:
                        lines.append(f"  - {_detail_for_value(value)}")
            else:
                options_label = ", ".join(options) if options else "?"
                lines.append(
                    f"{name.title()}: AUTO ({min_sel}..{max_label} from {options_label})"
                )
        elif name == "target":
            lines.append(f"Targets ({len(values)}):")
            for value in sorted(values):
                lines.append(f"  - {_detail_for_value(value)}")
        elif len(values) == 1 and next(iter(values)).isdigit():
            lines.append(f"{name.title()}: {next(iter(values))}")
        elif name == "boost" and len(values) == 1:
            lines.append(f"Boost Level: {next(iter(values))}")
        else:
            lines.append(f"{name.title()}: {', '.join(sorted(values))}")

    if not lines:
        return ""

    return "Selection:\n" + "\n".join(lines) + "\n"


def _format_eval_log(code: str, result: object, stdout: str, error: str | None) -> str:
    snippet = " ".join(code.strip().split())
    if len(snippet) > 64:
        snippet = f"{snippet[:61]}..."
    parts = [f"lua: {snippet}"]
    if error:
        parts.append(f"error: {error}")
    else:
        if stdout.strip():
            out = " ".join(stdout.strip().split())
            if len(out) > 48:
                out = f"{out[:45]}..."
            parts.append(f"out: {out}")
        if result is not None:
            res = repr(result)
            if len(res) > 48:
                res = f"{res[:45]}..."
            parts.append(f"= {res}")
    return " | ".join(parts)


def _format_model_summary(text: str, *, is_thought: bool = False) -> str:
    label = "thought" if is_thought else "answer"
    stripped = text.strip()
    if stripped:
        return f"model {label}:\n{stripped}"
    return f"model {label}:"


def _format_patch_change(change: PatchChange) -> str:
    """Format a PatchChange for logging (verbose, no truncation)."""
    if change.op == "set_attr":
        return f"{change.path}.{change.attr}: {change.old_value} → {change.new_value}"
    elif change.op == "insert":
        return f"+{change.path}: {change.xml_snippet}"
    elif change.op == "remove":
        return f"-{change.path}"
    elif change.op == "move":
        return f"move: {change.path}"
    else:
        return f"{change.op}: {change.path}"


def _refresh(refresh: Callable | None, state: str):
    if refresh is None:
        return
    try:
        refresh(state)
    except TypeError:
        refresh()


def choose_action_for_character(char_id: str, tree: ActionTree) -> list[str]:
    """Let player choose an action for a specific character."""
    paths = get_paths(tree)

    rprint(f"\n[bold cyan]{char_id}[/bold cyan] - Choose action:")
    for i, path in enumerate(paths, 1):
        rprint(f"  [cyan]{i:2}[/cyan]. {' > '.join(path)}")

    choice = Prompt.ask("Choice", default="1")

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(paths):
            return paths[idx]
    except ValueError:
        pass

    return paths[0] if paths else ["defend"]


# === LLM Functions ===


def run_cleanup_phase(
    client: genai.Client,
    state: str,
    model: str,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
) -> str:
    """Run automated cleanup phase to remove dead entities and expired effects.

    This runs at round-end, separate from planning, to keep the game state clean.
    """
    dlog.log_section("Cleanup Phase")

    tools = types.Tool(
        function_declarations=[apply_patch_declaration, eval_formula_declaration]
    )
    config = types.GenerateContentConfig(
        tools=[tools],
        system_instruction=CLEANUP_PROMPT.format(state=state),
        temperature=0.3,  # Low temperature for deterministic cleanup
        thinking_config=types.ThinkingConfig(thinking_level="minimal", include_thoughts=True),
        # No mode='ANY' - let model respond with text when nothing to clean up
    )

    contents = [types.Content(
        role="user",
        parts=[types.Part.from_text(text="Perform cleanup now.")]
    )]

    for _ in range(4):
        with llm_status("Cleaning up..."):
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        dlog.log_llm_response("cleanup", response.candidates[0].content.parts)

        # Log any text/thinking to battle log
        if log is not None:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    continue
                text = getattr(part, "text", None)
                if text and text.strip():
                    log.add(text.strip(), marker="│")
                    _refresh(refresh, state)

        # Check if model made any function calls
        has_function_call = any(
            part.function_call for part in response.candidates[0].content.parts
        )
        if not has_function_call:
            # Model responded with text only - nothing to clean up
            break

        # Append model's response to conversation history
        contents.append(response.candidates[0].content)

        # Process function calls and collect responses
        function_response_parts = []
        done = False

        for part in response.candidates[0].content.parts:
            if not part.function_call:
                continue

            if part.function_call.name == "eval_formula":
                args = part.function_call.args
                code = args.get("code", "")
                self_id = args.get("self_id")
                target_id = args.get("target_id")
                seed = args.get("seed")
                try:
                    context = build_context_from_xml(state, self_id=self_id, target_id=target_id, seed=seed)
                    eval_result = eval_formula(code, context=context)
                    response_payload = {"result": eval_result.result, "stdout": eval_result.stdout, "error": eval_result.error}
                except Exception as exc:
                    response_payload = {"result": None, "stdout": "", "error": str(exc)}
                function_response_parts.append(
                    types.Part.from_function_response(name="eval_formula", response=response_payload)
                )

            elif part.function_call.name == "apply_patch":
                ops = part.function_call.args.get("ops", [])
                done_flag = bool(part.function_call.args.get("done", False))

                if ops:
                    dlog.log_patch_ops(ops)
                    result = apply_patch(state, ops)
                    dlog.log_patch_result(result.success, result.changes, result.error, result.warnings)
                    if result.success and result.xml:
                        state = result.xml
                    # Log changes to battle log
                    if log is not None and result.changes:
                        log.add_patch_changes([_format_patch_change(change) for change in result.changes])
                        _refresh(refresh, state)
                    if log is not None and result.warnings:
                        for warning in result.warnings:
                            log.add(warning, marker="⚠")
                        _refresh(refresh, state)
                    response_payload = {"success": result.success, "error": result.error}
                else:
                    response_payload = {"success": True, "error": None}

                function_response_parts.append(
                    types.Part.from_function_response(name="apply_patch", response=response_payload)
                )

                if done_flag:
                    done = True

        # Append all function responses as user message
        if function_response_parts:
            contents.append(types.Content(role="user", parts=function_response_parts))

        if done:
            break

    dlog.log_state("After cleanup", state)
    return state


def plan_round(
    client: genai.Client, state: str, model: str
) -> tuple[dict[str, ActionTree], dict[str, str], str]:
    """Generate action trees for party and planned actions for enemies.

    Returns (party_trees, enemy_actions, updated_state) - state may be modified by cleanup."""

    party_ids = get_party_ids(state)
    enemy_ids = get_enemy_ids(state)

    party_trees: dict[str, ActionTree] = {}
    enemy_actions: dict[str, str] = {}

    # Gather planning hints (status effects, tactical hints, etc.)
    planning_hints, planning_warnings = gather_hints(state, "planning")

    # Check for autonomous party members
    autonomous_hints = []
    for char_id in party_ids:
        auto_hint = get_autonomous_hint(state, char_id)
        if auto_hint is not None:
            autonomous_hints.append(f"{char_id} is AUTONOMOUS - generate single action only: {auto_hint}")

    all_hints = planning_hints + autonomous_hints
    if planning_warnings:
        all_hints += [f"SIGIL WARNING: {w}" for w in planning_warnings]
    hints_section = ""
    if all_hints:
        hints_list = "\n".join(f"- {h}" for h in all_hints)
        hints_section = f"\n\nPlanning hints:\n{hints_list}\n"

    # Generate party action trees (no cleanup - that's handled separately)
    if party_ids:
        tools = types.Tool(function_declarations=[
            generate_actions_declaration,
            eval_formula_declaration,
        ])
        config = types.GenerateContentConfig(
            tools=[tools],
            system_instruction=PLANNING_PROMPT,
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        contents = [types.Content(
            role="user",
            parts=[types.Part.from_text(
                text=f"Generate action trees for party members: {party_ids}{hints_section}\nGame state:\n{state}"
            )]
        )]

        # Loop until generate_actions is called (mode=ANY forces function calls)
        for _ in range(6):
            with llm_status("Planning party actions..."):
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            dlog.log_llm_response("planning-party", response.candidates[0].content.parts)

            # Append model's response to conversation history
            contents.append(response.candidates[0].content)

            function_response_parts = []
            done = False

            for part in response.candidates[0].content.parts:
                if not part.function_call:
                    continue

                if part.function_call.name == "generate_actions":
                    dsl = part.function_call.args.get("action_trees_dsl", "")
                    if dsl:
                        rprint("\n[dim]Action trees DSL:[/dim]")
                        rprint(Syntax(dsl, "yaml", theme="monokai", line_numbers=False))
                        dlog.log_action_tree(dsl)
                        party_trees = parse_multi_action_trees(dsl)
                    done = True
                    break

                elif part.function_call.name == "eval_formula":
                    args = part.function_call.args
                    code = args.get("code", "")
                    self_id = args.get("self_id")
                    target_id = args.get("target_id")
                    seed = args.get("seed")
                    try:
                        context = build_context_from_xml(state, self_id=self_id, target_id=target_id, seed=seed)
                        eval_result = eval_formula(code, context=context)
                        response_payload = {"result": eval_result.result, "stdout": eval_result.stdout, "error": eval_result.error}
                    except Exception as exc:
                        response_payload = {"result": None, "stdout": "", "error": str(exc)}
                    function_response_parts.append(
                        types.Part.from_function_response(name="eval_formula", response=response_payload)
                    )

            # Append function responses as user message
            if function_response_parts:
                contents.append(types.Content(role="user", parts=function_response_parts))

            if done:
                break

    # Generate enemy actions (no cleanup - that's handled separately)
    if enemy_ids:
        tools = types.Tool(function_declarations=[
            generate_enemy_actions_declaration,
            eval_formula_declaration,
        ])
        config = types.GenerateContentConfig(
            tools=[tools],
            system_instruction=ENEMY_PLANNING_PROMPT,
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        contents = [types.Content(
            role="user",
            parts=[types.Part.from_text(
                text=f"Plan actions for enemies: {enemy_ids}{hints_section}\nGame state:\n{state}"
            )]
        )]

        # Loop until generate_enemy_actions is called (mode=ANY forces function calls)
        for _ in range(6):
            with llm_status("Planning enemy actions..."):
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            dlog.log_llm_response("planning-enemy", response.candidates[0].content.parts)

            # Append model's response to conversation history
            contents.append(response.candidates[0].content)

            function_response_parts = []
            done = False

            for part in response.candidates[0].content.parts:
                if not part.function_call:
                    continue

                if part.function_call.name == "generate_enemy_actions":
                    actions_list = part.function_call.args.get("actions", [])
                    rprint("\n[dim]Enemy planned actions:[/dim]")
                    for item in actions_list:
                        eid = item.get("enemy_id", "")
                        action = item.get("action", "")
                        if eid and action:
                            enemy_actions[eid] = action
                            rprint(f"  [red]{eid}[/red]: {action}")
                    done = True
                    break

                elif part.function_call.name == "eval_formula":
                    args = part.function_call.args
                    code = args.get("code", "")
                    self_id = args.get("self_id")
                    target_id = args.get("target_id")
                    seed = args.get("seed")
                    try:
                        context = build_context_from_xml(state, self_id=self_id, target_id=target_id, seed=seed)
                        eval_result = eval_formula(code, context=context)
                        response_payload = {"result": eval_result.result, "stdout": eval_result.stdout, "error": eval_result.error}
                    except Exception as exc:
                        response_payload = {"result": None, "stdout": "", "error": str(exc)}
                    function_response_parts.append(
                        types.Part.from_function_response(name="eval_formula", response=response_payload)
                    )

            # Append function responses as user message
            if function_response_parts:
                contents.append(types.Content(role="user", parts=function_response_parts))

            if done:
                break

    return party_trees, enemy_actions, state


def resolve_action(
    client: genai.Client,
    state: str,
    actor: str,
    selection: Selection,
    actor_type: str,
    model: str,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
    action_description: str = "",
    contents: list | None = None,
) -> tuple[str, str, PatchResult | None, list]:
    """Resolve a single action.

    If contents is provided, continues the existing conversation.
    Returns (state, narration, result, contents) - contents can be passed to next resolve.
    """

    # Format action path for display
    action_path = " > ".join(selection.path)

    # Build selection context if applicable
    selection_context = _build_selection_context(selection, state)

    # Gather resolution hints (damage modifiers, reactions, etc.)
    resolution_hints, resolution_warnings = gather_hints(state, "resolution")
    active_effects = ""
    if resolution_hints or resolution_warnings:
        if resolution_warnings:
            resolution_hints = resolution_hints + [
                f"SIGIL WARNING: {w}" for w in resolution_warnings
            ]
        effects_list = "\n".join(f"- {h}" for h in resolution_hints)
        active_effects = f"\nActive effects to consider:\n{effects_list}\n\n"

    tools = types.Tool(
        function_declarations=[apply_patch_declaration, eval_formula_declaration, qed_declaration]
    )
    config = types.GenerateContentConfig(
        tools=[tools],
        temperature=0.7,
        thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )

    # Regex to detect second-order effect markers
    second_order_pattern = re.compile(r"\[SECOND ORDER EFFECT:\s*([^\]]+)\]", re.IGNORECASE)

    if contents is None:
        # First action - use full prompt
        prompt = RESOLVE_ACTION_PROMPT.format(
            actor=actor,
            action_path=action_path,
            action_description=action_description or "(no description)",
            actor_type=actor_type,
            multiselect_context=selection_context,
            active_effects=active_effects,
            state=state,
        )
        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
    else:
        # Continuation - use shorter prompt
        prompt = RESOLVE_CONTINUATION_PROMPT.format(
            actor=actor,
            action_path=action_path,
            action_description=action_description or "(no description)",
            actor_type=actor_type,
            multiselect_context=selection_context,
            active_effects=active_effects,
            state=state,
        )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

    last_narration = ""
    last_result: PatchResult | None = None

    for _ in range(6):
        with llm_status("Resolving action..."):
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        dlog.log_llm_response("resolve", response.candidates[0].content.parts)

        if log is not None:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    continue
                text = getattr(part, "text", None)
                if text and text.strip():
                    is_thought = bool(getattr(part, "thought", False))
                    log.add(
                        _format_model_summary(text, is_thought=is_thought),
                        marker="│",
                        is_markdown=True,
                    )
                    _refresh(refresh, state)

        # Check for qed first (immediate return)
        for part in response.candidates[0].content.parts:
            if part.function_call and part.function_call.name == "qed":
                return state, last_narration, last_result, contents

        # Append model's response to conversation history
        contents.append(response.candidates[0].content)

        # Process function calls and collect responses
        function_response_parts = []
        handled_call = False

        for part in response.candidates[0].content.parts:
            if not part.function_call:
                continue

            if part.function_call.name == "eval_formula":
                args = part.function_call.args
                code = args.get("code", "")
                self_id = args.get("self_id") or actor
                target_id = args.get("target_id")
                seed = args.get("seed")
                try:
                    context = build_context_from_xml(
                        state, self_id=self_id, target_id=target_id, seed=seed
                    )
                    eval_result = eval_formula(code, context=context)
                    dlog.log_eval_formula(code, eval_result.result, eval_result.error)
                    response_payload = {
                        "result": eval_result.result,
                        "stdout": eval_result.stdout,
                        "error": eval_result.error,
                    }
                    if log is not None:
                        log.add(
                            f"→ {_format_eval_log(code, eval_result.result, eval_result.stdout, eval_result.error)}",
                            marker="│",
                        )
                        _refresh(refresh, state)
                except Exception as exc:
                    dlog.log_eval_formula(code, None, str(exc))
                    response_payload = {
                        "result": None,
                        "stdout": "",
                        "error": str(exc),
                    }
                    if log is not None:
                        log.add(f"→ {_format_eval_log(code, None, "", str(exc))}", marker="│")
                        _refresh(refresh, state)

                function_response_parts.append(
                    types.Part.from_function_response(name="eval_formula", response=response_payload)
                )
                handled_call = True

            elif part.function_call.name == "apply_patch":
                narration = part.function_call.args.get("narration", "")
                ops = part.function_call.args.get("ops", [])

                dlog.log_patch_ops(ops)

                if not ops:
                    return state, f"{narration} (no ops)", None, contents

                result = apply_patch(state, ops)
                dlog.log_patch_result(result.success, result.changes, result.error, result.warnings)
                last_narration = narration
                last_result = result
                if result.success and result.xml:
                    state = result.xml

                # Log warnings (e.g., duplicate ops)
                if log is not None and result.warnings:
                    for warning in result.warnings:
                        log.add(warning, marker="⚠")
                    _refresh(refresh, state)

                # Log the actual changes made
                if log is not None and result.changes:
                    log.add_patch_changes([_format_patch_change(change) for change in result.changes])
                    _refresh(refresh, state)

                # Check for second-order effects in narration or inserted XML
                second_order_hints = []
                # Check narration
                for match in second_order_pattern.finditer(narration):
                    second_order_hints.append(match.group(1).strip())
                # Check inserted XML snippets
                if result.changes:
                    for change in result.changes:
                        if change.xml_snippet:
                            for match in second_order_pattern.finditer(change.xml_snippet):
                                second_order_hints.append(match.group(1).strip())

                response_payload = {
                    "success": result.success,
                    "error": result.error,
                }
                # Add hint about second-order effects
                if second_order_hints:
                    response_payload["PENDING_SECOND_ORDER_EFFECTS"] = second_order_hints
                    response_payload["hint"] = "You must resolve these second-order effects before calling qed!"

                function_response_parts.append(
                    types.Part.from_function_response(name="apply_patch", response=response_payload)
                )
                handled_call = True

        # Append all function responses as user message
        if function_response_parts:
            contents.append(types.Content(role="user", parts=function_response_parts))

        if not handled_call:
            break

    if last_result:
        return state, last_narration, last_result, contents
    return state, "Nothing happened.", None, contents


def resolve_round_end(
    client: genai.Client,
    state: str,
    model: str,
    contents: list,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
) -> tuple[str, list]:
    """Process round-end effects as continuation of the resolve conversation.

    Handles DOT damage, countdowns, triggered abilities, etc.
    Returns (state, contents) to continue the conversation.
    """
    dlog.log_section("Round End Phase")

    # Run round-end auto sigils first (deterministic state changes)
    round_end_result = process_sigils(state, "round-end")
    state = round_end_result.state or state
    dlog.log_sigil_result(round_end_result.hints, round_end_result.tasks)

    # Log round-end hints and tasks
    if log is not None:
        log.add("round-end", marker="◎")
        for hint in round_end_result.hints:
            log.add(hint, marker="│", indent=2)
        for task in round_end_result.tasks:
            log.add(task, marker="│", indent=2)
        if round_end_result.hints or round_end_result.tasks:
            _refresh(refresh, state)

    # If no hints or tasks, skip LLM call
    if not round_end_result.hints and not round_end_result.tasks:
        dlog.log_state("After round-end (no effects)", state)
        return state, contents

    tools = types.Tool(
        function_declarations=[apply_patch_declaration, eval_formula_declaration, qed_declaration]
    )
    config = types.GenerateContentConfig(
        tools=[tools],
        temperature=0.5,
        thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )

    # Build prompt with hints and tasks
    effects_lines = []
    if round_end_result.hints:
        effects_lines.append("**Active effects (apply these):**")
        for hint in round_end_result.hints:
            effects_lines.append(f"- {hint}")
    if round_end_result.tasks:
        effects_lines.append("\n**Tasks:**")
        for task in round_end_result.tasks:
            effects_lines.append(f"- {task}")
    if round_end_result.warnings:
        effects_lines.append("\n**Sigil warnings:**")
        for warning in round_end_result.warnings:
            effects_lines.append(f"- {warning}")
    effects_section = "\n".join(effects_lines)

    prompt = RESOLVE_ROUND_END_PROMPT.format(effects_section=effects_section, state=state)
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

    for _ in range(6):
        with llm_status("Processing round end..."):
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        dlog.log_llm_response("round-end", response.candidates[0].content.parts)

        # Log text/thinking
        if log is not None:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    continue
                text = getattr(part, "text", None)
                if text and text.strip():
                    log.add(text.strip(), marker="│")
                    _refresh(refresh, state)

        # Check for qed
        for part in response.candidates[0].content.parts:
            if part.function_call and part.function_call.name == "qed":
                dlog.log_state("After round-end", state)
                return state, contents

        contents.append(response.candidates[0].content)
        function_response_parts = []

        for part in response.candidates[0].content.parts:
            if not part.function_call:
                continue

            if part.function_call.name == "eval_formula":
                args = part.function_call.args
                code = args.get("code", "")
                self_id = args.get("self_id")
                target_id = args.get("target_id")
                seed = args.get("seed")
                try:
                    context = build_context_from_xml(state, self_id=self_id, target_id=target_id, seed=seed)
                    eval_result = eval_formula(code, context=context)
                    response_payload = {"result": eval_result.result, "stdout": eval_result.stdout, "error": eval_result.error}
                except Exception as exc:
                    response_payload = {"result": None, "stdout": "", "error": str(exc)}
                function_response_parts.append(
                    types.Part.from_function_response(name="eval_formula", response=response_payload)
                )

            elif part.function_call.name == "apply_patch":
                ops = part.function_call.args.get("ops", [])
                narration = part.function_call.args.get("narration", "")

                if ops:
                    dlog.log_patch_ops(ops)
                    result = apply_patch(state, ops)
                    dlog.log_patch_result(result.success, result.changes, result.error, result.warnings)
                    if result.success and result.xml:
                        state = result.xml
                    if log is not None and result.changes:
                        log.add_patch_changes([_format_patch_change(change) for change in result.changes])
                        _refresh(refresh, state)
                    if log is not None and result.warnings:
                        for warning in result.warnings:
                            log.add(warning, marker="⚠")
                        _refresh(refresh, state)
                    if log is not None and narration:
                        log.add(narration, marker="★")
                        _refresh(refresh, state)
                    response_payload = {"success": result.success, "error": result.error}
                else:
                    response_payload = {"success": True, "error": None}

                function_response_parts.append(
                    types.Part.from_function_response(name="apply_patch", response=response_payload)
                )

        if function_response_parts:
            contents.append(types.Content(role="user", parts=function_response_parts))
        else:
            break

    dlog.log_state("After round-end", state)
    return state, contents


def resolve_cleanup(
    client: genai.Client,
    state: str,
    model: str,
    contents: list,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
) -> str:
    """Run final cleanup as continuation of the resolve conversation.

    Verifies narrated effects match state, removes dead/expired entities.
    """
    dlog.log_section("Resolution Cleanup")
    if log is not None:
        log.add("cleanup", marker="◎")

    tools = types.Tool(
        function_declarations=[apply_patch_declaration, eval_formula_declaration, qed_declaration]
    )
    config = types.GenerateContentConfig(
        tools=[tools],
        temperature=0.3,
        thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="ANY")
        ),
    )

    prompt = RESOLVE_CLEANUP_PROMPT.format(state=state)
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))

    for _ in range(4):
        with llm_status("Cleaning up..."):
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        dlog.log_llm_response("resolve-cleanup", response.candidates[0].content.parts)

        # Log any text/thinking to battle log
        if log is not None:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    continue
                text = getattr(part, "text", None)
                if text and text.strip():
                    log.add(text.strip(), marker="│")
                    _refresh(refresh, state)

        # Check for qed (we're done)
        for part in response.candidates[0].content.parts:
            if part.function_call and part.function_call.name == "qed":
                dlog.log_state("After resolve cleanup", state)
                return state

        # Append model's response to conversation history
        contents.append(response.candidates[0].content)

        # Process function calls and collect responses
        function_response_parts = []

        for part in response.candidates[0].content.parts:
            if not part.function_call:
                continue

            if part.function_call.name == "eval_formula":
                args = part.function_call.args
                code = args.get("code", "")
                self_id = args.get("self_id")
                target_id = args.get("target_id")
                seed = args.get("seed")
                try:
                    context = build_context_from_xml(state, self_id=self_id, target_id=target_id, seed=seed)
                    eval_result = eval_formula(code, context=context)
                    response_payload = {"result": eval_result.result, "stdout": eval_result.stdout, "error": eval_result.error}
                except Exception as exc:
                    response_payload = {"result": None, "stdout": "", "error": str(exc)}
                function_response_parts.append(
                    types.Part.from_function_response(name="eval_formula", response=response_payload)
                )

            elif part.function_call.name == "apply_patch":
                ops = part.function_call.args.get("ops", [])
                narration = part.function_call.args.get("narration", "")

                if ops:
                    dlog.log_patch_ops(ops)
                    result = apply_patch(state, ops)
                    dlog.log_patch_result(result.success, result.changes, result.error, result.warnings)
                    if result.success and result.xml:
                        state = result.xml
                    # Log changes to battle log
                    if log is not None and result.changes:
                        log.add_patch_changes([_format_patch_change(change) for change in result.changes])
                        _refresh(refresh, state)
                    if log is not None and result.warnings:
                        for warning in result.warnings:
                            log.add(warning, marker="⚠")
                        _refresh(refresh, state)
                    if log is not None and narration:
                        log.add(f"Cleanup: {narration}", marker="★")
                        _refresh(refresh, state)
                    response_payload = {"success": result.success, "error": result.error}
                else:
                    response_payload = {"success": True, "error": None}

                function_response_parts.append(
                    types.Part.from_function_response(name="apply_patch", response=response_payload)
                )

        # Append all function responses as user message
        if function_response_parts:
            contents.append(types.Content(role="user", parts=function_response_parts))
        else:
            # No function calls, break
            break

    dlog.log_state("After resolve cleanup", state)
    return state


def process_round_boundary(
    client: genai.Client,
    state: str,
    round_num: int,
    phase: str,  # "starting" or "ending"
    model: str,
    log: BattleLog | None = None,
    refresh: Callable[[], None] | None = None,
) -> str:
    """Process round boundary effects (sigils with tasks)."""

    phase_name = "round-start" if phase == "starting" else "round-end"

    # First, run auto-sigils
    result = process_sigils(state, phase_name)
    state = result.state or state

    if result.warnings:
        rprint(f"[red]Sigil warnings during {phase_name}:[/red]")
        for warning in result.warnings:
            rprint(f"  [red]- {warning}[/red]")

    # Show auto-processed hints
    if result.hints:
        rprint(f"[dim]Round {phase} effects:[/dim]")
        for hint in result.hints:
            rprint(f"  [dim]- {hint}[/dim]")

    # If there are tasks, call LLM to process them
    if result.tasks:
        rprint(f"[yellow]Processing {phase_name} tasks...[/yellow]")
        for task in result.tasks:
            rprint(f"  [yellow]- {task}[/yellow]")

        tools = types.Tool(
            function_declarations=[apply_patch_declaration, eval_formula_declaration]
        )
        config = types.GenerateContentConfig(
            tools=[tools],
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_level="low", include_thoughts=True),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="ANY")
            ),
        )

        tasks_str = "\n".join(f"- {t}" for t in result.tasks)
        if result.warnings:
            warnings_str = "\n".join(f"- {w}" for w in result.warnings)
            tasks_str = f"{tasks_str}\n\nSigil warnings:\n{warnings_str}"
        prompt = ROUND_BOUNDARY_PROMPT.format(
            round_num=round_num,
            phase=phase,
            tasks=tasks_str,
            state=state,
        )

        contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

        for _ in range(6):
            with llm_status("Processing effects..."):
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            if log is not None:
                for part in response.candidates[0].content.parts:
                    if part.function_call:
                        continue
                    text = getattr(part, "text", None)
                    if text and text.strip():
                        is_thought = bool(getattr(part, "thought", False))
                        log.add(
                            _format_model_summary(text, is_thought=is_thought),
                            marker="│",
                            is_markdown=True,
                        )
                        _refresh(refresh, state)

            # Append model's response to conversation history
            contents.append(response.candidates[0].content)

            # Process function calls and collect responses
            function_response_parts = []
            done = False

            for part in response.candidates[0].content.parts:
                if not part.function_call:
                    continue

                if part.function_call.name == "eval_formula":
                    args = part.function_call.args
                    code = args.get("code", "")
                    self_id = args.get("self_id")
                    target_id = args.get("target_id")
                    seed = args.get("seed")
                    try:
                        context = build_context_from_xml(
                            state, self_id=self_id, target_id=target_id, seed=seed
                        )
                        eval_result = eval_formula(code, context=context)
                        response_payload = {
                            "result": eval_result.result,
                            "stdout": eval_result.stdout,
                            "error": eval_result.error,
                        }
                        if log is not None:
                            log.add(
                                f"→ {_format_eval_log(code, eval_result.result, eval_result.stdout, eval_result.error)}",
                                marker="│",
                            )
                            _refresh(refresh, state)
                    except Exception as exc:
                        response_payload = {
                            "result": None,
                            "stdout": "",
                            "error": str(exc),
                        }
                        if log is not None:
                            log.add(f"→ {_format_eval_log(code, None, '', str(exc))}", marker="│")
                            _refresh(refresh, state)

                    function_response_parts.append(
                        types.Part.from_function_response(name="eval_formula", response=response_payload)
                    )

                elif part.function_call.name == "apply_patch":
                    narration = part.function_call.args.get("narration", "")
                    ops = part.function_call.args.get("ops", [])
                    done_flag = bool(part.function_call.args.get("done", False))

                    if ops:
                        patch_result = apply_patch(state, ops)

                        # Log warnings (e.g., duplicate ops)
                        if log is not None and patch_result.warnings:
                            for warning in patch_result.warnings:
                                log.add(warning, marker="⚠")
                            _refresh(refresh, state)

                        # Log the actual changes made
                        if log is not None and patch_result.changes:
                            log.add_patch_changes([_format_patch_change(change) for change in patch_result.changes])
                            _refresh(refresh, state)

                        if patch_result.success:
                            state = patch_result.xml
                            if log is not None and narration:
                                log.add(narration, marker="★")
                                _refresh(refresh, state)
                        else:
                            if log is not None:
                                log.add(f"Patch error: {patch_result.error}", marker="⚠")
                            else:
                                rprint(f"[red]Patch error: {patch_result.error}[/red]")
                        response_payload = {
                            "success": patch_result.success,
                            "xml": patch_result.xml,
                            "error": patch_result.error,
                        }
                        function_response_parts.append(
                            types.Part.from_function_response(name="apply_patch", response=response_payload)
                        )
                    elif narration:
                        if log is not None:
                            log.add(narration, marker="★")
                            _refresh(refresh, state)

                    if done_flag:
                        done = True

            # Append all function responses as user message
            if function_response_parts:
                contents.append(types.Content(role="user", parts=function_response_parts))

            if done:
                return state

            if not function_response_parts:
                break

    return state


def advance_turn_order(state: str) -> str:
    """Advance to next actor in turn order (no LLM needed)."""
    from lxml import etree

    root = etree.fromstring(state.encode())
    turn_order = root.find(".//turn-order")

    if turn_order is None:
        return state

    # Remove <next>
    next_elem = turn_order.find("next")
    if next_elem is not None:
        turn_order.remove(next_elem)

    # Promote first <queued> to <next>
    first_queued = turn_order.find("queued")
    if first_queued is not None:
        first_queued.tag = "next"

    return etree.tostring(root, pretty_print=True, encoding="unicode")


def reset_turn_order(state: str) -> str:
    """Reset turn order for a new round based on speed."""
    from lxml import etree

    root = etree.fromstring(state.encode())
    turn_order = root.find(".//turn-order")

    if turn_order is None:
        return state

    # Clear existing turn order
    for child in list(turn_order):
        turn_order.remove(child)

    # Gather all actors with their speed
    actors = []

    # Party members (stats directly on element or nested for backwards compat)
    for char in root.xpath("//character"):
        char_id = char.get("id")
        spd_val = char.get("spd")
        if spd_val is None:
            stats = char.find("stats")
            spd_val = stats.get("spd", "10") if stats is not None else "10"
        spd = int(spd_val)
        actors.append((char_id, spd))

    # Enemies
    for enemy in root.xpath("//enemy"):
        enemy_id = enemy.get("id")
        spd = int(enemy.get("spd", "10"))
        actors.append((enemy_id, spd))

    # Sort by speed (descending)
    actors.sort(key=lambda x: x[1], reverse=True)

    # Rebuild turn order
    if actors:
        first = etree.SubElement(turn_order, "next")
        first.set("actor", actors[0][0])

        for actor_id, _ in actors[1:]:
            queued = etree.SubElement(turn_order, "queued")
            queued.set("actor", actor_id)

    return etree.tostring(root, pretty_print=True, encoding="unicode")


# === Main Game Loop ===


def main():
    import argparse

    import readchar

    parser = argparse.ArgumentParser(description="JRPG Battle System")
    parser.add_argument(
        "--board", "-b",
        type=str,
        help="Path to XML game board file (uses built-in demo if not specified)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable")
        return

    client = genai.Client(api_key=api_key)
    model_planning = "gemini-3-flash-preview"
    model_resolve = "gemini-3-flash-preview"

    # Initialize debug logger
    logger = dlog.init_logger()
    dlog.log_info("Game starting", {"board": args.board or "built-in"})

    # Load game state from file or use built-in demo
    if args.board:
        with open(args.board, "r") as f:
            state = f.read()
        print(f"Loaded board from: {args.board}")
        print(f"Debug log: {logger.log_file}")
    else:
        state = INITIAL_STATE

    dlog.log_state("Initial state", state, full=True)

    log = BattleLog()

    round_num = 0
    while round_num < 10:  # safety limit
        round_num += 1
        dlog.log_round_start(round_num)
        log.reset()
        if round_num == 1:
            log.add("Battle begins!", marker="★")

        # === ROUND START (sigils) ===
        dlog.log_section("Round Start Sigils")
        result = process_sigils(state, "round-start")
        dlog.log_sigil_result(result.hints, result.tasks)
        state = result.state or state
        dlog.log_state("After round-start sigils", state)

        # Add round-start hints to log
        for hint in result.hints:
            log.add(hint, marker="◎")
        for warning in result.warnings:
            log.add(warning, marker="⚠")

        # Process round-start tasks with LLM
        if result.tasks:
            for task in result.tasks:
                log.add(task, marker="▶")

            state = process_round_boundary(
                client,
                state,
                round_num,
                "starting",
                model_resolve,
                log=log,
                refresh=lambda s: render_battle_hud(s, log, phase="resolve", round_num=round_num),
            )

        # === PLANNING PHASE ===
        dlog.log_section("Planning Phase")
        render_battle_hud(state, log, phase="resolve", round_num=round_num)
        console.print("\n[bold]Planning actions...[/bold]", style="yellow")

        party_trees, enemy_actions, state = plan_round(client, state, model_planning)
        dlog.log_enemy_actions(enemy_actions)
        dlog.log_state("After planning", state)

        # === SELECTION PHASE (keyboard navigation) ===
        dlog.log_section("Selection Phase")

        # Get character names for display
        from lxml import etree
        root = etree.fromstring(state.encode())
        char_names = {c.get("id"): c.get("name") for c in root.xpath("//character")}

        while True:
            party_choices: dict[str, Selection] = {}
            party_descriptions: dict[str, str] = {}
            selected_display: dict[str, list[str]] = {}

            for char_id, tree in party_trees.items():
                char_name = char_names.get(char_id, char_id)

                # Check if autonomous or single path - auto-select
                action_nodes = get_action_nodes(tree)
                action_count = len(action_nodes)
                is_autonomous = get_autonomous_hint(state, char_id) is not None

                if is_autonomous or action_count == 1:
                    if action_nodes:
                        auto_path, auto_node = action_nodes[0]
                        schema = build_action_schema(auto_node, auto_path, tree.refs)
                        selections = schema.trivial_facets()
                        for name, facet in schema.facets.items():
                            if name in selections:
                                continue
                            selections[name] = {encode_auto_facet(facet)}
                        selection = Selection(path=auto_path, facets=selections)
                    else:
                        selection = Selection(path=["defend"], facets={})
                else:
                    selection = select_action_keyboard(
                        tree=tree,
                        character_name=char_name,
                        state=state,
                        log=log,
                        current_actor=char_id,
                        selected_actions=selected_display,
                    )

                if selection:
                    party_choices[char_id] = selection
                    party_descriptions[char_id] = get_path_description(tree, selection.path)
                    selected_display[char_id] = selection.format_for_display()
                    dlog.log_player_selection(
                        char_id,
                        selection.format_for_display(),
                        auto=is_autonomous or action_count == 1,
                    )

            render_battle_hud(
                state,
                log,
                selected_actions=selected_display,
                phase="select",
                round_num=round_num,
            )
            console.print("  z begin round   x reselect", style="dim")
            key = readchar.readkey()
            if key in ("z", "Z", readchar.key.ENTER, "\r", "\n"):
                break
            if key in ("x", "X", readchar.key.LEFT, readchar.key.BACKSPACE, "\x7f", "\x1b"):
                continue
            if key in ("q", "\x03"):
                raise KeyboardInterrupt

        # === RESOLUTION PHASE ===
        dlog.log_section("Resolution Phase")
        turn_order = get_turn_order(state)
        resolve_contents = None  # Shared conversation across all resolves this round

        for actor in turn_order:
            # Check if actor still exists
            if is_enemy(actor, state):
                if f'enemy id="{actor}"' not in state:
                    continue
                action_path_str = enemy_actions.get(actor, "attack > hero")
                # Parse enemy action into Selection (no facets for enemies)
                action_path_parts = [p.strip() for p in action_path_str.replace(">", " > ").split(" > ") if p.strip()]
                selection = Selection(path=action_path_parts, facets={})
                actor_type = "enemy"
                # Look up skill description from XML for enemies
                action_description = ""
                skill_id = action_path_parts[0] if action_path_parts else "attack"
                root = etree.fromstring(state.encode())
                skill_elem = root.xpath(f"//enemy[@id='{actor}']//skill[@id='{skill_id}']/description")
                if skill_elem:
                    action_description = skill_elem[0].text or ""
            else:
                if f'character id="{actor}"' not in state:
                    continue
                selection = party_choices.get(actor, Selection(path=["defend"], facets={}))
                actor_type = "party member"
                action_description = party_descriptions.get(actor, "")

            action_path_display = selection.format_path()
            log.add(f"{actor}: {action_path_display}", marker="▶")
            render_battle_hud(
                state,
                log,
                current_actor=actor,
                selected_actions=selected_display,
                phase="resolve",
                round_num=round_num,
            )
            dlog.log_action_resolve(actor, action_path_display, actor_type)

            try:
                # === ACTOR TURN START ===
                turn_start_result = process_sigils(state, "actor-turn-start", actor=actor)
                state = turn_start_result.state or state
                for hint in turn_start_result.hints:
                    log.add(hint, marker="│")
                for warning in turn_start_result.warnings:
                    log.add(warning, marker="⚠")
                # If actor has tasks at turn start (e.g., "skip turn" effects), handle them
                # For now, we just log hints - tasks would need LLM processing

                state, narration, patch_result, resolve_contents = resolve_action(
                    client,
                    state,
                    actor,
                    selection,
                    actor_type,
                    model_resolve,
                    log=log,
                    refresh=lambda s: render_battle_hud(
                        s,
                        log,
                        current_actor=actor,
                        selected_actions=selected_display,
                        phase="resolve",
                        round_num=round_num,
                    ),
                    action_description=action_description,
                    contents=resolve_contents,
                )

                if patch_result and not patch_result.success:
                    log.add(f"Error: {patch_result.error}", marker="⚠")
                else:
                    log.add(narration, marker="★")

                # === ACTOR TURN END ===
                turn_end_result = process_sigils(state, "actor-turn-end", actor=actor)
                state = turn_end_result.state or state
                for hint in turn_end_result.hints:
                    log.add(hint, marker="│")
                for warning in turn_end_result.warnings:
                    log.add(warning, marker="⚠")

                # Advance turn order
                state = advance_turn_order(state)

                # Brief display
                render_battle_hud(state, log, phase="resolve", round_num=round_num)
                import time
                time.sleep(0.5)

            except Exception as e:
                log.add(f"Error: {e}", marker="⚠")
                import traceback
                traceback.print_exc()

        # === ROUND END (same conversation) ===
        if resolve_contents is not None:
            state, resolve_contents = resolve_round_end(
                client,
                state,
                model_resolve,
                resolve_contents,
                log=log,
                refresh=lambda s: render_battle_hud(s, log, phase="resolve", round_num=round_num),
            )

        # === CLEANUP (same conversation) ===
        if resolve_contents is not None:
            state = resolve_cleanup(
                client,
                state,
                model_resolve,
                resolve_contents,
                log=log,
                refresh=lambda s: render_battle_hud(s, log, phase="resolve", round_num=round_num),
            )

        # Show final state
        render_battle_hud(state, log, phase="resolve", round_num=round_num)

        # Check win/lose
        if "<enemy" not in state:
            console.print("\n[bold green]★ Victory! All enemies defeated! ★[/bold green]")
            dlog.log_info("Victory!")
            break

        if "<character" not in state:
            console.print("\n[bold red]✗ Game Over... The party was defeated. ✗[/bold red]")
            dlog.log_info("Game Over - party defeated")
            break

        # Reset turn order for next round
        state = reset_turn_order(state)

        # Wait for input before next round
        console.print("\n[dim]Press any key for next round...[/dim]")
        readchar.readkey()

    # Close logger
    dlog.log_state("Final state", state, full=True)
    logger.close()
    print(f"\nDebug log saved: {logger.log_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger = dlog.get_logger()
        if logger:
            dlog.log_info("Game interrupted by user")
            logger.close()
            print(f"\nDebug log saved: {logger.log_file}")
    except Exception as e:
        logger = dlog.get_logger()
        if logger:
            dlog.log_error("Unhandled exception", e)
            logger.close()
            print(f"\nDebug log saved: {logger.log_file}")
        raise
