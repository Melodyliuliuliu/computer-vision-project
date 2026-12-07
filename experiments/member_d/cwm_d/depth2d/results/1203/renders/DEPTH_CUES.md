# Depth cues in a single frame (measured on the render masks)

In this room the main monocular depth cue is the height of an object's ground contact in the image (camera 3.7 m high, looking down 7.9°; farther is higher), followed by size. Positive values mean that B's ground contact is higher (farther) than A's.

| Condition | B | How many px B's ground contact is above A's (832 scale; A at x = −3, −1, +1 m) | 224 scale (CWM patch = 8 px) | B height relative to S0 |
|---|---|---|---|---|
| S0 | domino | 1, 2, 3 | 0 to 1 | 1.00 to 1.00 |
| S0 | vase | 5, 5, 6 | 2 to 3 | 1.00 to 1.00 |
| B15 | domino | 32, 31, 31 | 14 to 15 | 0.90 to 0.90 |
| B15 | vase | 35, 34, 33 | 15 to 16 | 0.90 to 0.91 |
| B40 | domino | 71, 69, 67 | 31 to 33 | 0.77 to 0.78 |
| B40 | vase | 74, 71, 69 | 32 to 35 | 0.77 to 0.78 |
| F15 | domino | -36, -34, -32 | -17 to -15 | 1.12 to 1.12 |
| F15 | vase | -31, -30, -28 | -14 to -13 | 1.11 to 1.12 |
| F25 | domino | -67, -64, -60 | -31 to -28 | 1.22 to 1.23 |
| F25 | vase | -61, -58, -56 | -28 to -26 | 1.21 to 1.22 |
| T0 | domino | 1, 1, 1 | 0 to 0 | 1.00 to 1.01 |
| T0 | vase | 5, 5, 4 | 2 to 2 | 1.00 to 1.01 |
| O40 | domino | 70, 67, 64 | 30 to 33 | 0.78 to 0.78 |
| O40 | vase | 71, 69, 66 | 31 to 33 | 0.78 to 0.79 |
| CH | domino | 6, 6, 6 | 3 to 3 | 0.99 to 0.99 |
| CH | vase | 10, 9, 8 | 4 to 5 | 0.98 to 1.00 |
| FAR | domino | 64, 61, 58 | 27 to 30 | 0.79 to 0.80 |
| FAR | vase | 66, 63, 60 | 28 to 31 | 0.80 to 0.82 |
