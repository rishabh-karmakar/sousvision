import pytest

from sousvision.recipe_parser import heuristic_parse, parse_recipe

RECIPE = """Ingredients
- 1 tortilla
Instructions
1. Lay the tortilla on the board.
2. Spread nutella. Slice a banana.
3. Stir the cinnamon in.
"""


def test_heuristic_numbered():
    g = heuristic_parse(RECIPE, "q")
    names = [s.name for s in g.steps]
    assert names == ["Lay the tortilla on the board", "Spread nutella", "Slice a banana",
                     "Stir the cinnamon in"]
    assert g.edges == [(1, 2), (2, 3), (3, 4)]
    assert g.step(4).repeatable


def test_parse_without_llm_falls_back():
    g = parse_recipe("Boil water\nAdd pasta\n", use_llm=False)
    assert len(g.steps) == 2 and g.source == "heuristic"


def test_empty_recipe_errors():
    with pytest.raises(ValueError):
        heuristic_parse("Ingredients\n", "x")
