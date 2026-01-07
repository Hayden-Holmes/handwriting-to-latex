"""
InkML parsing utilities.

Parses InkML files into:
- raw stroke sequences
- LaTeX ground truth (if present)
"""

import xml.etree.ElementTree as ET


def parse_inkml(path: str):
    """
    Parse an InkML file.

    Returns:
        dict with keys:
            - "strokes": list of strokes
            - "latex": LaTeX string or None
    """
    tree = ET.parse(path)
    root = tree.getroot()

    ns = {"inkml": root.tag.split("}")[0].strip("{")}

    # -------------------------
    # Extract LaTeX truth
    # -------------------------
    latex = None
    for ann in root.findall("inkml:annotation", ns):
        if ann.attrib.get("type") == "truth":
            latex = ann.text.strip()
            break

    # Remove surrounding $ if present
    if latex is not None and latex.startswith("$") and latex.endswith("$"):
        latex = latex[1:-1].strip()

    # -------------------------
    # Extract strokes
    # -------------------------
    strokes = []

    for trace in root.findall("inkml:trace", ns):
        coords = trace.text.strip().split(",")

        stroke = []
        prev_t = 0.0

        for i, point in enumerate(coords):
            values = point.strip().split()
            x = float(values[0])
            y = float(values[1])

            if len(values) >= 3:
                t = float(values[2])
            else:
                t = prev_t + 1.0

            pen_state = 1
            stroke.append((x, y, t, pen_state))
            prev_t = t

        strokes.append(stroke)

    return {
        "strokes": strokes,
        "latex": latex,
    }
