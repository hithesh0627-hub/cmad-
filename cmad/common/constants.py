"""Dataset and model constants for 3D-AffordanceNet benchmark."""

# The 18 standard affordance classes in 3D-AffordanceNet
# Note: 'displaY' maintains exact casing match with raw dataset keys
AFFORDANCE_CLASSES = (
    "grasp",
    "contain",
    "lift",
    "openable",
    "layable",
    "sittable",
    "support",
    "wrap_grasp",
    "pourable",
    "move",
    "displaY",
    "pushable",
    "pull",
    "listen",
    "wear",
    "press",
    "cut",
    "stab",
)

# Canonical 23 object semantic classes in 3D-AffordanceNet
SEMANTIC_CLASSES = (
    "Bag",
    "Bed",
    "Bottle",
    "Bowl",
    "Chair",
    "Clock",
    "Dishwasher",
    "Display",
    "Door",
    "Earphone",
    "Faucet",
    "Hat",
    "Keyboard",
    "Knife",
    "Laptop",
    "Microwave",
    "Mug",
    "Refrigerator",
    "Scissors",
    "StorageFurniture",
    "Table",
    "TrashCan",
    "Vase",
)

DEFAULT_NUM_POINTS = 2048
AFFORDANCE_TO_IDX = {name: i for i, name in enumerate(AFFORDANCE_CLASSES)}
IDX_TO_AFFORDANCE = {i: name for i, name in enumerate(AFFORDANCE_CLASSES)}

