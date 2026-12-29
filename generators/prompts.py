"""Prompt assembly for the OBJVanish generator.

OBJVanish drives the generator with a single VOP prompt phi (Eq. 2); appearance
is left to a fixed, benign style suffix so the search stays over geometry
(verb/object/pose), as in the paper. The two helpers mirror the two MV-Adapter
stages: geometry (text->multi-view) and appearance (image->multi-view).
"""

DEFAULT_STYLE = "photorealistic, natural daylight, plain clothing"


def geometry_prompt(vop_prompt: str) -> str:
    return (vop_prompt or "").strip()


def appearance_prompt(vop_prompt: str, style: str = DEFAULT_STYLE) -> str:
    geo = geometry_prompt(vop_prompt)
    style = (style or "").strip().strip(",")
    if geo and style:
        return f"{geo}, {style}"
    return geo or style
