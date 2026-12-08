"""Contact sheet: frames of one or more videos side by side (rows = videos)."""
import sys
import cv2
import numpy as np
out, vids = sys.argv[1], sys.argv[2:]
rows = []
for v in vids:
    cap = cv2.VideoCapture(v); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    idx = np.linspace(0, len(fr) - 1, 6).astype(int)
    row = np.concatenate([cv2.resize(fr[i], (416, 240)) for i in idx], 1)
    cv2.putText(row, v.split("/")[-1][:60], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    rows.append(row)
cv2.imwrite(out, np.concatenate(rows, 0))
print(out, len(rows))
