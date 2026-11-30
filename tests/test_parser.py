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


def test_prose_recipe_with_title_inline_ingredients_and_wrapped_lines():
    text = ("Classic Omelette\n\nIngredients: 3 eggs, butter\n"
            "Crack the eggs into a bowl. Melt the butter in a pan.\n"
            "Pour in the eggs and stir\nwhile shaking the pan. Enjoy!")
    names = [s.name for s in heuristic_parse(text, "o").steps]
    assert names == ["Crack the eggs into a bowl", "Melt the butter in a pan",
                     "Pour in the eggs and stir while shaking the pan"]


def test_ingredient_quantities_skipped_and_meanwhile_is_any_order():
    text = ("Ingredients\n200 g spaghetti\n3 cloves garlic\nInstructions\n"
            "1. Boil water, then add the spaghetti.\n2. Meanwhile, mince the garlic.\n"
            "3. Toss the pasta with the garlic.")
    g = heuristic_parse(text, "p")
    assert [s.name for s in g.steps] == ["Boil water", "Add the spaghetti", "Mince the garlic",
                                         "Toss the pasta with the garlic"]
    assert g.any_order_flags() == [False, False, True, False]
    assert g.step(4).repeatable


def test_short_numbered_steps_are_not_ingredients():
    g = heuristic_parse("1. Boil water\n2. Add pasta\n3. Drain", "p")
    assert [s.name for s in g.steps] == ["Boil water", "Add pasta", "Drain"]
    # an unnumbered quantity line is still an ingredient
    g = heuristic_parse("3 eggs\nCrack the eggs into a bowl.", "o")
    assert [s.name for s in g.steps] == ["Crack the eggs into a bowl"]
