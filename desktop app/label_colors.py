"""
Plate-colour dataset, step 2: label the upper-band colour of every plate.

    python label_colors.py

Each plate is shown large, with its upper band (top 35%) outlined, and the
rule-based guess is highlighted.
    Enter / Space   accept the highlighted guess
    1 ... 8         choose a colour (see the buttons)
    9               can't tell / not a real plate  (left out of training)
    Backspace / <-  go back to the previous plate
    ->              skip for now
Every answer is saved immediately to labels/plate_colors.csv, so you can
close the window at any time and continue later where you stopped.

Order: plates the rules called anything other than light blue, or were
unsure about, come first (these are the rare, hard cases the SVM most needs),
then the remaining plates in random order.

Judge the colour of the BAND as it was printed, not as the light makes it
look (a blue band under a yellow street lamp is still blue). If you are
unsure, use 9 rather than guessing.
"""

import csv
import random
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from plate_color import BAND_FRACTION, PLATE_COLORS

HERE = Path(__file__).resolve().parent
INDEX = HERE / "labels" / "plate_color_index.csv"
LABELS = HERE / "labels" / "plate_colors.csv"
IMAGES = HERE / "prepared" / "plates_det" / "images"

KEYS = [c[0] for c in PLATE_COLORS]          # 1..8 in this order
UNKNOWN = "unknown"                           # key 9
VIEW_W = 640                                  # width of the enlarged plate


def load_order():
    with open(INDEX, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hard = [r for r in rows if r["rule_guess"] != "light_blue"
            or float(r["rule_confidence"]) < 0.35]
    easy = [r for r in rows if r not in hard]
    hard.sort(key=lambda r: (r["rule_guess"], r["plate_id"]))
    random.Random(0).shuffle(easy)
    return hard + easy


def load_labels():
    if not LABELS.is_file():
        return {}
    with open(LABELS, encoding="utf-8") as f:
        return {r["plate_id"]: r["label"] for r in csv.DictReader(f)}


class Labeller(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Plate colour labelling")
        self.rows = load_order()
        self.labels = load_labels()
        # start at the first plate without a label
        self.i = next((k for k, r in enumerate(self.rows)
                       if r["plate_id"] not in self.labels), len(self.rows) - 1)
        self._img_cache = {}

        self.info = tk.Label(self, font=("Segoe UI", 11), anchor="w")
        self.info.pack(fill="x", padx=10, pady=(8, 0))
        view = tk.Frame(self)
        view.pack(padx=10, pady=6)
        self.plate_lbl = tk.Label(view)
        self.plate_lbl.pack(side="left")
        self.ctx_lbl = tk.Label(view)
        self.ctx_lbl.pack(side="left", padx=10)

        bar = tk.Frame(self)
        bar.pack(padx=10, pady=(0, 6))
        self.buttons = {}
        short = {"light_blue": "Private", "orange": "Taxi", "red": "Truck",
                 "gray": "Bus / govt.", "beige": "Limo / tourist",
                 "green": "Diplomatic", "yellow": "Customs", "dark_blue": "Police"}
        for n, (key, name, _, meaning, _, shades) in enumerate(PLATE_COLORS, 1):
            b = tk.Button(bar, text=f"   {n}  {name}\n   {short[key]}", width=16, height=3,
                          font=("Segoe UI", 9), compound="left",
                          command=lambda k=key: self.answer(k))
            sw = tk.Frame(b, width=14, height=40, bg="#%02x%02x%02x" % shades[0])
            sw.place(x=2, y=4)
            b.grid(row=0, column=n - 1, padx=2)
            self.buttons[key] = b
        b = tk.Button(bar, text="9  Can't tell /\nnot a plate", width=14, height=3,
                      font=("Segoe UI", 9), command=lambda: self.answer(UNKNOWN))
        b.grid(row=0, column=8, padx=2)
        self.buttons[UNKNOWN] = b
        tk.Label(self, fg="#555", font=("Segoe UI", 9),
                 text="Enter/Space = accept highlighted guess   1-8 = colour   "
                      "9 = can't tell   Backspace = back   -> = skip").pack(pady=(0, 8))

        self.bind("<Return>", lambda e: self.accept())
        self.bind("<space>", lambda e: self.accept())
        self.bind("<BackSpace>", lambda e: self.move(-1))
        self.bind("<Left>", lambda e: self.move(-1))
        self.bind("<Right>", lambda e: self.move(1))
        for n, key in enumerate(KEYS + [UNKNOWN], 1):
            self.bind(str(n), lambda e, k=key: self.answer(k))
        self.show()

    # ---- data ----------------------------------------------------------------
    def save(self):
        LABELS.parent.mkdir(exist_ok=True)
        tmp = LABELS.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["plate_id", "label"])
            for r in self.rows:                       # keep a stable order
                if r["plate_id"] in self.labels:
                    w.writerow([r["plate_id"], self.labels[r["plate_id"]]])
        tmp.replace(LABELS)                           # never a half-written file

    def photo(self, rel):
        if rel not in self._img_cache:
            self._img_cache = {rel: cv2.imdecode(
                np.fromfile(str(IMAGES / rel), np.uint8), cv2.IMREAD_COLOR)}
        return self._img_cache[rel]

    # ---- actions -------------------------------------------------------------
    def current(self):
        return self.rows[self.i]

    def suggestion(self):
        r = self.current()
        return self.labels.get(r["plate_id"], r["rule_guess"])

    def accept(self):
        self.answer(self.suggestion())

    def answer(self, key):
        self.labels[self.current()["plate_id"]] = key
        self.save()
        self.move(1)

    def move(self, step):
        j = self.i + step
        if j >= len(self.rows):
            done = sum(1 for r in self.rows if r["plate_id"] in self.labels)
            messagebox.showinfo("Done", f"End of the list - {done} of "
                                        f"{len(self.rows)} plates are labelled.")
            return
        self.i = max(0, j)
        self.show()

    # ---- display -------------------------------------------------------------
    def show(self):
        r = self.current()
        img = self.photo(r["image"])
        H, W = img.shape[:2]
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        mx, my = int((x2 - x1) * 0.25), int((y2 - y1) * 0.25)
        cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
        cx2, cy2 = min(W, x2 + mx), min(H, y2 + my)
        crop = Image.fromarray(cv2.cvtColor(img[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB))
        s = VIEW_W / crop.width
        crop = crop.resize((VIEW_W, max(1, round(crop.height * s))), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        bx1, by1 = (x1 - cx1) * s, (y1 - cy1) * s
        bx2, by2 = (x2 - cx1) * s, (y2 - cy1) * s
        d.rectangle((bx1, by1, bx2, by1 + (by2 - by1) * BAND_FRACTION),
                    outline=(255, 0, 255), width=3)        # the band
        d.rectangle((bx1, by1, bx2, by2), outline=(255, 255, 255), width=1)
        self._tk_plate = ImageTk.PhotoImage(crop)
        self.plate_lbl.config(image=self._tk_plate)

        ctx = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(ctx).rectangle((x1, y1, x2, y2), outline=(255, 0, 255),
                                      width=max(2, W // 200))
        ctx.thumbnail((300, 300))
        self._tk_ctx = ImageTk.PhotoImage(ctx)
        self.ctx_lbl.config(image=self._tk_ctx)

        sug = self.suggestion()
        for key, b in self.buttons.items():
            b.config(relief="sunken" if key == sug else "raised",
                     bg="#ffe680" if key == sug else "SystemButtonFace")
        done = sum(1 for x in self.rows if x["plate_id"] in self.labels)
        state = ("your label" if r["plate_id"] in self.labels else "rule guess")
        self.info.config(text=f"Plate {self.i + 1} / {len(self.rows)}   "
                              f"({done} labelled)      {r['plate_id']}      "
                              f"highlighted = {state}")


if __name__ == "__main__":
    Labeller().mainloop()
