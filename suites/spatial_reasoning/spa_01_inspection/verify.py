from itertools import product
from random import Random


def apply(state, moves):
    for move in moves:
        top, bottom, front, back, left, right = state
        state = {
            "X": (back, front, top, bottom, left, right),
            "Y": (left, right, front, back, bottom, top),
            "Z": (top, bottom, left, right, back, front),
        }[move]
    return "".join(state)


def build_prompt(seed: int = 0) -> tuple[str, dict]:
    rng = Random(seed + 1507)
    initial = "".join(rng.sample("ABCDEF", 6))
    moves = "".join(rng.choices("XYZ", k=9))
    trace = [apply(initial, moves[:i]) for i in range(1, len(moves) + 1)]
    pose = trace[-1]
    paths = {}
    for commands in product("XYZ", repeat=4):
        final = apply(pose, commands)
        paths.setdefault((final[0], final[2]), []).append("".join(commands))
    target = rng.choice(sorted(k for k, v in paths.items() if 3 <= len(v) <= 8))
    prompt = f"""A camera inspects a cube labeled on all faces. Its initial labels
in fixed order [top,bottom,front,back,left,right] form the string {initial}.
Each command moves labels among fixed positions in the stated cycle,
leaving the other two positions alone. The final position in a cycle
moves to the first.
X: top -> front -> bottom -> back -> top
Y: top -> right -> bottom -> left -> top
Z: front -> right -> back -> left -> front

Apply {moves} left to right. Return strings top_trace and right_trace,
each containing the label at that position after each of the nine
commands, excluding the initial state. Return pose as a string of all six
labels after those commands in the initial position order.
Starting from that pose, find every four-command string over XYZ ending
with {target[0]} on top and {target[1]} at front. Repetitions are allowed.
Return these strings in lexicographic order as array continuations."""
    return prompt, {
        "expected": {
            "top_trace": "".join(s[0] for s in trace),
            "right_trace": "".join(s[-1] for s in trace),
            "pose": pose,
            "continuations": paths[target],
        }
    }
