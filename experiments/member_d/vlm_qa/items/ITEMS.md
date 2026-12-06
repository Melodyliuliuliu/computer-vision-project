# 题目清单（make_items.py 生成）

- 研究一：52 个场景，572 道题。按条件：I-act 52，I-choice 104，I-choice-P1 104，I-probe 104，T-coord 104，T-rel 104
- 研究二：690 道题（第二轮布局 84 个）。按（轮次, 题型）：(1, 'depth') 162，(1, 'hit_eventually') 54，(1, 'hit_now') 54，(2, 'depth') 252，(2, 'hit_eventually') 84，(2, 'hit_now') 84
- 候选互相挡路或不在目标后方的场景：0 个
- 各变体的合法候选：blocked: alternate ×13，factual: primary+alternate ×13，irrelevant_blocker: primary+alternate ×13，visual_change: primary+alternate ×13

## 研究一题目示例（scene_01）

### I-choice
```
This is a top-down view of a flat tabletop. On it are a red ball, a cyan ball and an orange ball. Any other objects on the table are fixed in place and cannot move.
Goal: make the red ball start moving to the right (toward the right edge of the image). You must not touch the red ball yourself. Instead, you can give one push to either the cyan ball or the orange ball; the pushed ball will travel in a straight line and can hit the red ball.
Which ball should you push to achieve the goal?
A. the cyan ball
B. the orange ball
Answer with the letter only.
```

### I-choice-P1
```
Top-down photo of a table. There is a red ball, a cyan ball, and an orange ball; anything else on the table is fixed. You want the red ball to begin moving to the right (toward the right edge of the image), but you are not allowed to touch it directly. You may strike exactly one of the two balls so that it travels straight and collides with the red ball. Which one do you strike?
A) the cyan ball
B) the orange ball
Reply with A or B only.
```

### T-coord
```
Objects on a flat tabletop, given by their centers and radii in pixel coordinates of an 832x480 top-down image (x increases to the right, y increases downward): the red ball at (622, 238), radius 22; the cyan ball at (333, 186), radius 22; the orange ball at (183, 356), radius 22. Any other objects are fixed in place and cannot move.
Goal: make the red ball start moving to the right (in the +x direction). You must not touch the red ball yourself. Instead, you can give one push to either the cyan ball or the orange ball; the pushed ball will travel in a straight line and can hit the red ball.
Which ball should you push to achieve the goal?
A. the cyan ball
B. the orange ball
Answer with the letter only.
```

### T-rel
```
Facts about a flat tabletop: the cyan ball is 294 pixels from the red ball and the orange ball is 455 pixels from it. The straight path from the cyan ball to the red ball is clear. The straight path from the orange ball to the red ball is clear.
Goal: make the red ball start moving to the right (in the +x direction). You must not touch the red ball yourself. Instead, you can give one push to either the cyan ball or the orange ball; the pushed ball will travel in a straight line and can hit the red ball.
Which ball should you push to achieve the goal?
A. the cyan ball
B. the orange ball
Answer with the letter only.
```

### I-act
```
This is a top-down view of a flat tabletop. On it are a red ball, a cyan ball and an orange ball. Any other objects on the table are fixed in place and cannot move.
Goal: make the red ball start moving to the right (toward the right edge of the image). You must not touch the red ball yourself. Instead, you can give one push to either the cyan ball or the orange ball; the pushed ball will travel in a straight line and can hit the red ball.
Plan your push. Reply with JSON only, exactly in this form: {"object": "<color of the ball you push>", "direction": "<one of: right, up-right, up, up-left, left, down-left, down, down-right>"}. Directions are as seen in the image (up = toward the top edge of the image).
```

### I-probe
```
This is a top-down view of a flat tabletop. Imagine a straight line from the center of the cyan ball to the center of the red ball. Does any other object lie on or touch that line, so that the cyan ball would hit it before reaching the red ball if it travelled straight there? Answer Yes or No.
```

## 研究二题目示例

### hit_now
```
In this image, the teal domino is about to be pushed once in the direction of the yellow arrow. There is also a purple vase. Right at the moment of the push, as the teal domino just starts to move, will the teal domino hit the purple vase? Answer Yes or No.
```

### hit_eventually
```
In this image, the teal domino is about to be pushed once in the direction of the yellow arrow. There is also a purple vase. After the teal domino has fallen over, will the purple vase have been touched by it? Answer Yes or No.
```

### depth
```
In this image, the teal domino is about to be pushed once in the direction of the yellow arrow. There is also a purple vase. Compared with the teal domino, where is the purple vase?
A. in front of it (closer to the camera)
B. behind it (farther from the camera)
C. at about the same distance from the camera
Answer with the letter only.
```
