"""MIT-BIH half-split classification."""

import sys
from pathlib import Path

# Direct script launches should find the checkout even without an editable install.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "bioqrc").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
