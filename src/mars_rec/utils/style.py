"""Shared visual identity of every figure mars-rec writes.

The training plots (:mod:`mars_rec.utils.plot`) and the architecture diagram
(:mod:`mars_rec.visualization`) draw from these tokens, so every artifact of a
run reads as one system:

- one categorical palette, used in a fixed order;
- fixed meanings: train is blue, validation is red, the model is blue and any
  reference (a baseline, a random classifier, a mean) is neutral gray;
- text in ink colors, never in a series color;
- a recessive grid and one font stack.
"""

#: Categorical palette (seaborn "muted"), always assigned in this order.
PALETTE = ["#4878D0", "#EE854A", "#6ACC64", "#D65F5F", "#956CB4", "#8C613C", "#DC7EC0", "#797979", "#D5BB67"]
BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, PINK, GRAY, YELLOW = PALETTE

#: Fixed series meanings shared by every figure.
TRAIN_COLOR = BLUE
VALIDATION_COLOR = RED
MODEL_COLOR = BLUE
REFERENCE_COLOR = GRAY

#: Text and chrome.
INK = "#222222"
INK_MUTED = "#666666"
GRID_COLOR = "#E6E6E6"
SPINE_COLOR = "#CCCCCC"
SURFACE = "#FFFFFF"

#: Font stack: matplotlib list and its CSS equivalent for SVG.
FONT_STACK = ["Arial", "DejaVu Sans", "Liberation Sans", "Bitstream Vera Sans", "sans-serif"]
SVG_FONT_FAMILY = "Arial, 'DejaVu Sans', 'Liberation Sans', sans-serif"
