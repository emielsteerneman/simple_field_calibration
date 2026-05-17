"""SSL field geometry as named points.

All units mm. Origin = field centre. +X = toward positive-half goal.
+Y to the (player's) left when facing the positive-half goal. Z up.

Preset values mirror ssl-vision FieldConstantsRoboCup2018A/B from
`shared/util/field_default_constants.h`; line names + endpoint construction
mirror `shared/util/field.cpp::updateFieldLinesAndArcs`.
"""

from dataclasses import dataclass


@dataclass
class FieldPoint:
    name: str
    p: tuple[float, float, float]
    group: str  # for UI grouping


@dataclass
class FieldLine:
    name: str
    points: list[str]  # ordered along the segment


def _build_points(length, width, goal_width, defense_depth, defense_width, penalty_mark):
    hl, hw = length / 2, width / 2
    hdw = defense_width / 2
    inner_l = -hl + defense_depth
    inner_r = hl - defense_depth

    return [
        FieldPoint("TopLeftCorner",     (-hl,  hw, 0.0), "Corners"),
        FieldPoint("TopRightCorner",    ( hl,  hw, 0.0), "Corners"),
        FieldPoint("BottomLeftCorner",  (-hl, -hw, 0.0), "Corners"),
        FieldPoint("BottomRightCorner", ( hl, -hw, 0.0), "Corners"),

        FieldPoint("HalfwayTop",        (0.0,  hw, 0.0), "Centre"),
        FieldPoint("HalfwayBottom",     (0.0, -hw, 0.0), "Centre"),
        FieldPoint("LeftGoalCenter",    (-hl, 0.0, 0.0), "Centre"),
        FieldPoint("RightGoalCenter",   ( hl, 0.0, 0.0), "Centre"),
        FieldPoint("CenterMark",        (0.0, 0.0, 0.0), "Centre"),

        FieldPoint("LeftPenaltyTopOuter",     (-hl,    hdw, 0.0), "Left penalty"),
        FieldPoint("LeftPenaltyBottomOuter",  (-hl,   -hdw, 0.0), "Left penalty"),
        FieldPoint("LeftPenaltyTopInner",     (inner_l,  hdw, 0.0), "Left penalty"),
        FieldPoint("LeftPenaltyBottomInner",  (inner_l, -hdw, 0.0), "Left penalty"),

        FieldPoint("RightPenaltyTopOuter",    ( hl,    hdw, 0.0), "Right penalty"),
        FieldPoint("RightPenaltyBottomOuter", ( hl,   -hdw, 0.0), "Right penalty"),
        FieldPoint("RightPenaltyTopInner",    (inner_r,  hdw, 0.0), "Right penalty"),
        FieldPoint("RightPenaltyBottomInner", (inner_r, -hdw, 0.0), "Right penalty"),
    ]


_LINES = [
    FieldLine("TopTouchLine",    ["TopLeftCorner", "HalfwayTop", "TopRightCorner"]),
    FieldLine("BottomTouchLine", ["BottomLeftCorner", "HalfwayBottom", "BottomRightCorner"]),
    FieldLine("LeftGoalLine",    ["TopLeftCorner", "LeftPenaltyTopOuter", "LeftGoalCenter",
                                  "LeftPenaltyBottomOuter", "BottomLeftCorner"]),
    FieldLine("RightGoalLine",   ["TopRightCorner", "RightPenaltyTopOuter", "RightGoalCenter",
                                  "RightPenaltyBottomOuter", "BottomRightCorner"]),
    FieldLine("HalfwayLine",     ["HalfwayTop", "CenterMark", "HalfwayBottom"]),
    FieldLine("CenterLine",      ["LeftGoalCenter", "CenterMark", "RightGoalCenter"]),

    FieldLine("LeftPenaltyStretch",           ["LeftPenaltyTopInner", "LeftPenaltyBottomInner"]),
    FieldLine("LeftFieldLeftPenaltyStretch",  ["LeftPenaltyTopOuter", "LeftPenaltyTopInner"]),
    FieldLine("LeftFieldRightPenaltyStretch", ["LeftPenaltyBottomOuter", "LeftPenaltyBottomInner"]),

    FieldLine("RightPenaltyStretch",           ["RightPenaltyTopInner", "RightPenaltyBottomInner"]),
    FieldLine("RightFieldLeftPenaltyStretch",  ["RightPenaltyTopOuter", "RightPenaltyTopInner"]),
    FieldLine("RightFieldRightPenaltyStretch", ["RightPenaltyBottomOuter", "RightPenaltyBottomInner"]),
]


PRESETS: dict[str, dict] = {
    "divA": dict(
        label="Division A",
        length=12000, width=9000,
        goal_width=1800, defense_depth=1800, defense_width=3600,
        penalty_mark=8000,
    ),
    "divB": dict(
        label="Division B",
        length=9000, width=6000,
        goal_width=1000, defense_depth=1000, defense_width=2000,
        penalty_mark=6000,
    ),
}


def get_points(preset: str, overrides: dict | None = None) -> list[FieldPoint]:
    spec = dict(PRESETS[preset]) if preset in PRESETS else {}
    if overrides:
        spec.update(overrides)
    return _build_points(
        length=spec["length"], width=spec["width"],
        goal_width=spec["goal_width"],
        defense_depth=spec["defense_depth"],
        defense_width=spec["defense_width"],
        penalty_mark=spec["penalty_mark"],
    )


def get_lines() -> list[FieldLine]:
    return list(_LINES)


def preset_summary() -> dict:
    return {k: {"label": v["label"], **{kk: v[kk] for kk in v if kk != "label"}} for k, v in PRESETS.items()}
