import numpy as np
from PIL import Image
import argparse
import random

def sierpinski_bitwise(size=512, depth=None, margin=0, invert=False):
    """
    Generate Sierpiński triangle using Pascal triangle mod 2 property:
        pixel(x,y) = 1 if (x & y) == 0
    Works cleanly when size is power of 2.
    """
    if depth is None:
        depth = int(np.log2(size))

    # Effective triangle size
    tri_size = 2 ** depth
    if tri_size > size:
        raise ValueError("depth too large for image size")

    img = np.zeros((size, size), dtype=np.uint8)

    # Center triangle horizontally
    x_offset = (size - tri_size) // 2
    y_offset = margin

    for y in range(tri_size):
        for x in range(y + 1):
            if (x & y) == 0:
                img[y + y_offset, x + x_offset] = 255

    if invert:
        img = 255 - img

    return img


def sierpinski_chaos(size=512, iterations=200000, invert=False):
    """
    Generate Sierpiński triangle using chaos game.
    """
    img = np.zeros((size, size), dtype=np.uint8)

    # Triangle vertices
    v1 = np.array([size // 2, 0])
    v2 = np.array([0, size - 1])
    v3 = np.array([size - 1, size - 1])
    vertices = [v1, v2, v3]

    point = np.array([random.randint(0, size-1),
                      random.randint(0, size-1)])

    for _ in range(iterations):
        v = random.choice(vertices)
        point = (point + v) // 2
        img[point[1], point[0]] = 255

    if invert:
        img = 255 - img

    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--mode", type=str, default="bitwise",
                        choices=["bitwise", "chaos"])
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=200000)
    parser.add_argument("--margin", type=int, default=0)
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--output", type=str, default="sierpinski.png")

    args = parser.parse_args()

    if args.mode == "bitwise":
        img = sierpinski_bitwise(
            size=args.size,
            depth=args.depth,
            margin=args.margin,
            invert=args.invert
        )
    else:
        img = sierpinski_chaos(
            size=args.size,
            iterations=args.iterations,
            invert=args.invert
        )

    Image.fromarray(img).save(args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
