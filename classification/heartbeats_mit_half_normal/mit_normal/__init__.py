"""Normal split entry points using the shared MIT experiment package."""

import sys
from pathlib import Path

MIT_HALF = Path(__file__).resolve().parents[2] / "heartbeats_mit_half"
if str(MIT_HALF) not in sys.path:
    sys.path.insert(0, str(MIT_HALF))
