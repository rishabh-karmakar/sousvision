"""CaptainCook4D task graphs.

Edges are the official task graphs published by the CaptainCook4D authors
(github.com/CaptainCook4D/annotations, task_graphs/<task>.json, MIT License,
Copyright (c) 2023 Error-Dataset). Node ids in those files equal the action ids
in GTG2Vid's processed `action2idx.json` (checked for the three tasks below), so
no remapping is needed. Node 0 is a virtual START and node `last` a virtual END.
An edge (a, b) means a must happen before b; a step with several predecessors
needs all of them (AND), the same semantics as `StepGraph`.

Step names are kept here as well so the package works without the dataset.
"""

from __future__ import annotations

CAPTAINCOOK_TASKS = ["breakfastburritos", "cucumberraita", "microwaveeggsandwich"]

# Official category order (annotation_json/error_category_idx.json is 0 based;
# we add 1 so that 0 stays "normal", like EgoPER's action_type).
ERROR_CATEGORIES = ["Preparation Error", "Measurement Error", "Order Error", "Timing Error",
                    "Technique Error", "Temperature Error", "Missing Step", "Other"]
ACTIONTYPE2IDX = {"Normal": 0, **{c: i + 1 for i, c in enumerate(ERROR_CATEGORIES)}}

TASK_GRAPHS: dict[str, dict] = {
    "breakfastburritos": {
        "steps": {
            1: "Whisk-Whisk the egg",
            2: "Microwave-Microwave for 3 minutes, stirring in between",
            3: "Add-Add 1/2 tbsp sweet and sour sauce to the bowl",
            4: "Sprinkle-Sprinkle 1 tbsp shredded cheddar cheese on top of the egg",
            5: "Mix-Mix the contents of the bowl well",
            6: "add-Extract and add contents of an egg to a microwave-safe bowl",
            7: "Roll-Roll the tortilla from one end to another into a log shape, about 1.5 inches "
               "thick. Roll it tight enough to prevent gaps but not so tight that the filling leaks",
            8: "Pour-Pour egg mixture on top of the tortilla",
            9: "Add-Add 1 tbsp salsa to the bowl",
            10: "Place-Place 8 inch tortilla on a cutting board",
            11: "Sprinkle-Sprinkle oregano in the bowl",
        },
        "edges": [(6, 1), (1, 2), (2, 3), (8, 4), (11, 5), (9, 5), (3, 5), (4, 7), (10, 8),
                  (5, 8), (2, 9), (2, 11), (0, 6), (0, 10), (7, 12)],
        "last": 12,
    },
    "cucumberraita": {
        "steps": {
            1: "Add-1/4 teaspoon of red chilli powder to the bowl",
            2: "peel-peel the cucumber",
            3: "whisk-In a mixing bowl, whisk 1 cup of chilled curd until smooth. Use fresh "
               "homemade or packaged curd",
            4: "Add-1/4 teaspoon salt to the bowl",
            5: "chop or grate-chop or grate the cucumber",
            6: "Combine-Combine all the ingredients in the bowl",
            7: "add-add 1 tablespoon of chopped cilantro leaves to the bowl",
            8: "Add-Add 1 teaspoon of cumin powder to the bowl",
            9: "Rinse-Rinse 1 medium sized cucumber",
            10: "Add-Add the chopped or grated cucumber to the whisked curd",
            11: "Add-1/2 teaspoon of chaat masala powder to the bowl",
        },
        "edges": [(9, 2), (2, 5), (1, 6), (10, 6), (8, 6), (11, 6), (7, 6), (4, 6), (5, 10),
                  (3, 10), (3, 1), (0, 3), (3, 4), (3, 7), (3, 8), (0, 9), (3, 11), (6, 12)],
        "last": 12,
    },
    "microwaveeggsandwich": {
        "steps": {
            1: "Pour-Pour 1 egg into the ramekin cup",
            2: "Place -Place the egg from the cup over the lettuce",
            3: "Coat -Coat a 6-oz. ramekin cup with cooking spray",
            4: "Microwave-Microwave the ramekin cup uncovered on high for 30 seconds",
            5: "sprinkle -sprinkle 1 tablespoon of cheese on cup",
            6: "Top -Top cup with 1 tablespoon of salsa",
            7: "replace -replace the top of the English muffin",
            8: "Microwave -Continue to Microwave for 15-30 more seconds or until the egg is "
               "almost set",
            9: "Line -Line the bottom piece of the English muffin with lettuce",
            10: "Microwave -Microwave just until cheese melts, about 10 seconds",
            11: "stir-stir the ramekin cup",
            12: "Cut -Cut the English muffin into two pieces with a knife",
        },
        "edges": [(3, 1), (10, 2), (9, 2), (1, 4), (6, 5), (8, 6), (2, 7), (11, 8), (12, 9),
                  (5, 10), (4, 11), (0, 3), (0, 12), (7, 13)],
        "last": 13,
    },
}


def step_ids(task: str) -> list[int]:
    return sorted(TASK_GRAPHS[task]["steps"])


def step_edges(task: str) -> list[tuple[int, int]]:
    """Edges between real steps only (virtual START and END removed)."""
    g = TASK_GRAPHS[task]
    return [(a, b) for a, b in g["edges"] if a != 0 and b != g["last"]]


def pretty_step(raw: str) -> str:
    """'Whisk-Whisk the egg' -> 'Whisk the egg' (CaptainCook4D names are verb-description)."""
    _, _, rest = raw.partition("-")
    s = (rest or raw).strip()
    return s[:1].upper() + s[1:]
