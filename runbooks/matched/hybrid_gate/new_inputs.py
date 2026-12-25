"""Reproduce 16 new paired squares, 32 inputs in total."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"gate2"))
import hybrid_inputs as inputs

inputs.SQUARES = ((336, 29), (672, 57), (1296, 79), (1968, 94))
inputs.RECTANGLES = ()
inputs.SEED = 27925000
inputs.materialize(Path(sys.argv[1]), "--manifest-only" in sys.argv)
