"""The plugin omits what it can't measure (e.g. the quest goal's distance while the player is indoors)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from companion.prompting.fahdon import scene_lines, system_prompt  # noqa: E402


def test_missing_distances_do_not_crash():
    sc = {"places": ["Bloodskal Barrow"], "interior": True,
          "nearby": [{"name": "Lydia", "metres": 3, "dir": "behind", "follower": True}, {"name": "Draugr"}],
          "landmarks": [{"name": "Raven Rock"}],
          "goal": {"objective": "Find the blade", "quest": "Lost Legacy", "place": "Raven Rock"}}
    text = "\n".join(scene_lines(sc))
    assert "Lydia (your friend's follower, 3 m behind)" in text
    assert "Draugr." in text or "Draugr;" in text
    assert "lies at Raven Rock, not here" in text


def test_malformed_scene_never_breaks_the_prompt():
    assert "Fahdon" in system_prompt("none", scene={"nearby": "garbage"})
