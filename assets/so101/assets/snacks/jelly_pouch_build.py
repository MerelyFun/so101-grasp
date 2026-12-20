"""Rebuild the jelly sachet's MuJoCo include and original wrapper print."""

from itertools import combinations, permutations
from math import cos, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
CENTER = (0.203, 0.013)
YAW = 0.24
COUNT_X = 9
COUNT_Y = 5


def make_print():
    width, height = 640, 400
    pixels = Image.new("RGB", (width, height))
    for y in range(height):
        light = max(0, 18 - abs(y - 110) // 12)
        for x in range(width):
            center = 1 - abs(x - width / 2) / (width / 2)
            pixels.putpixel((x, y), (int(69 + 33 * center) + light, 19 + light, int(102 + 37 * center) + light))
    draw = ImageDraw.Draw(pixels)

    # Parallel crimp lines at the two fused film ends.
    draw.rectangle((0, 0, 79, height), fill="#4b1b70")
    draw.rectangle((561, 0, width, height), fill="#4b1b70")
    for x in [*range(7, 70, 9), *range(573, 637, 9)]:
        draw.line((x, 0, x, height), fill="#a466c1", width=2)
        draw.line((x + 3, 0, x + 3, height), fill="#341350", width=3)
    for x in (76, 563):
        draw.line((x, 0, x, height), fill="#c891eb", width=3)
    draw.line((81, 13, 558, 13), fill="#bd84d6", width=3)
    draw.line((81, 388, 558, 388), fill="#49216b", width=5)

    draw.rounded_rectangle((105, 68, 535, 335), radius=35, fill="#faf1e2", outline="#cba0df", width=5)
    draw.rounded_rectangle((117, 80, 523, 323), radius=29, outline="#ebd8f1", width=2)

    def font(size):
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)

    draw.text((136, 105), "ORCHARD", font=font(29), fill="#4c2871")
    draw.text((133, 140), "JELLY", font=font(76), fill="#2f174e")
    draw.rounded_rectangle((135, 249, 333, 289), radius=17, fill="#eac8f6")
    draw.text((153, 252), "GRAPE  /  12 g", font=font(22), fill="#452065")

    # Stylized two-tone grapes and a leaf keep the flavour readable at the training camera size.
    draw.arc((439, 100, 482, 167), 170, 284, fill="#557438", width=5)
    draw.polygon(((450, 137), (472, 111), (507, 103), (493, 128), (475, 138)), fill="#8aaf57")
    draw.line((453, 137, 491, 114), fill="#d2df9d", width=3)
    for x, y, color in [
        (434, 156, "#9f69cf"), (468, 153, "#8750b6"), (490, 177, "#5f2c94"),
        (420, 185, "#7a45ab"), (451, 183, "#aa70d6"), (478, 201, "#693ba0"),
        (430, 214, "#9357c5"), (455, 226, "#7543a8"), (439, 251, "#693698"),
    ]:
        draw.ellipse((x - 18, y - 18, x + 18, y + 18), fill=color, outline="#633388", width=2)
        draw.arc((x - 12, y - 12, x + 6, y + 5), 202, 282, fill="#dbb6f0", width=3)

    pixels.save(HERE / "jelly_pouch_print.png", optimize=True)


def lattice():
    positions = []
    texcoords = []
    for u in np.linspace(-1, 1, COUNT_X):
        for v in np.linspace(-1, 1, COUNT_Y):
            x = 0.025 * u * (1 - 0.05 * v**4)
            y = 0.016 * v * (1 - 0.08 * u**4)
            base = 0.00085 + 0.00055 * v**4
            thickness = 0.00155 + 0.00685 * (1 - u**6) * (0.22 + 0.78 * (1 - v * v) ** 0.7)
            for z in (base, base + thickness):
                positions.append((CENTER[0] + cos(YAW) * x - sin(YAW) * y,
                                  CENTER[1] + sin(YAW) * x + cos(YAW) * y, z))
                texcoords.append(((u + 1) / 2, (1 - v) / 2))
    return np.array(positions), texcoords


def tetrahedra(points):
    elements = []
    surface = {}
    strides = (COUNT_Y * 2, 2, 1)
    for i in range(COUNT_X - 1):
        for j in range(COUNT_Y - 1):
            first = 2 * (i * COUNT_Y + j)
            for a, b, c in permutations(strides):
                tet = [first, first + a, first + a + b, first + a + b + c]
                if np.linalg.det(points[tet[1:]] - points[tet[0]]) < 0:
                    tet[1], tet[2] = tet[2], tet[1]
                elements.append(tet)
                for face in combinations(tet, 3):
                    key = tuple(sorted(face))
                    if key in surface:
                        del surface[key]
                        continue
                    opposite, = set(tet) - set(face)
                    p, q, r = points[list(face)]
                    if np.dot(np.cross(q - p, r - p), points[opposite] - p) > 0:
                        face = (face[0], face[2], face[1])
                    surface[key] = face
    return elements, surface.values()


def write_include(points, texcoords, elements, faces):
    def floats(rows):
        return "\n".join("        " + " ".join(f"{value:.8f}" for value in row) for row in rows)

    def integers(rows):
        return "\n".join("        " + " ".join(str(value) for value in row) for row in rows)

    bones = []
    for index, point in enumerate(points):
        position = " ".join(f"{value:.8f}" for value in point)
        bones.append(f'      <bone body="jelly_pouch_{index}" bindpos="{position}" bindquat="1 0 0 0" vertid="{index}" vertweight="1"/>')
    (HERE.parent.parent / "snack_soft_jelly_pouch.xml").write_text(f'''<mujocoinclude>
  <!-- Generated by assets/snacks/jelly_pouch_build.py. The wrapper follows the flex vertices. -->
  <asset>
    <texture name="jelly_pouch_print" type="2d" file="assets/snacks/jelly_pouch_print.png"/>
    <material name="jelly_pouch_wrapper" texture="jelly_pouch_print" specular="0.28" shininess="0.38"/>
    <skin name="jelly_pouch_skin" material="jelly_pouch_wrapper" group="2"
      vertex="
{floats(points)}"
      texcoord="
{floats(texcoords)}"
      face="
{integers(faces)}">
{chr(10).join(bones)}
    </skin>
  </asset>
  <worldbody>
    <!-- A compliant tetrahedral solid approximates a gel-filled wrapper and thin seals. -->
    <flexcomp name="jelly_pouch" type="direct" dim="3" radius="0.00085" mass="0.012"
      rgba="0.41 0.11 0.65 0" point="
{floats(points)}"
      element="
{integers(elements)}">
      <contact condim="3" friction="1.05 0.008 0.001" priority="1" selfcollide="none" solref="0.009 1"/>
      <edge equality="true" solref="0.014 1" solimp="0.90 0.97 0.0015"/>
    </flexcomp>
  </worldbody>
</mujocoinclude>
''', encoding="utf-8")


if __name__ == "__main__":
    make_print()
    points, texcoords = lattice()
    elements, faces = tetrahedra(points)
    write_include(points, texcoords, elements, faces)
