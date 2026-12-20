import json
from hashlib import sha256
ENGLISH = {
    "apple": "the apple", "banana": "the banana", "snack_carton": "the oat cracker box",
    "soft_bread": "the bread", "jelly_pouch": "the jelly pouch", "chips_bag": "the bag of chips",
    "table_chip": "the potato chip from the table", "bowl_chip": "one potato chip from the bowl",
}

DESTINATION = {"tray": "the green tray", "basket": "the basket"}

def english_case(row):
    # Historical task strings remain in the source index for integrity checks only.
    task = f"Pick up {ENGLISH[row['object']]} and place it in {DESTINATION[row['container']]}."
    return dict(row, task=task)
def prompt(name):
    return english_case(dict(object=name, container="tray"))["task"]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def save(path, value):
    def native(x):
        if isinstance(x, (set, tuple)):
            return list(x)
        return x.tolist()

    path.write_text(json.dumps(value, indent=2, default=native, allow_nan=False))

def score(env, name, actions):
    # Only scoring has access to the selected target and simulator state.
    if name in ("table_chip", "bowl_chip"):
        from snacks_joint_chip import score_actions
    elif name in ("soft_bread", "jelly_pouch", "chips_bag"):
        from snacks_joint_soft import score_actions
    else:
        from snacks_joint_collect import score_actions
    return score_actions(env, name, actions)
