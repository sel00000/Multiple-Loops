"""Keyboard teleoperation client for 'assembly live --operator umi' with default calibration."""

import argparse
import base64
import json
import socket
import time
from collections import deque
from io import BytesIO

from .remote import HOST


class Keyboard:
    """Hold Space to command translations. Releasing Space never starts the policy."""

    def __init__(self):
        self.keys = set()
        self.events = deque()
        self.grip = 0.0
        self.xyz = [0.0] * 3
        self.index = None

    def press(self, key):
        if key in self.keys:
            return
        self.keys.add(key)
        if key == "space":
            self.xyz = [0.0] * 3
            self.events.clear()
            self.events.append({"enable": False})
        elif key == "return" and "space" not in self.keys:
            self.events.extend([{"enable": False}, {"event": "resume"}])
        elif key in ("x", "y", "n", "escape"):
            self.keys.discard("space")
            self.events.clear()
            self.events.append(
                {"event": {"x": "hold", "y": "success", "n": "failure", "escape": "stop"}[key]}
            )

    def release(self, key):
        if key == "space" and key in self.keys:
            self.events.append({"enable": False})
        self.keys.discard(key)

    def hold(self):
        self.keys.clear()
        self.events.clear()
        self.events.append({"event": "hold"})

    def packet(self, dt):
        if self.events:
            return self.events.popleft()
        if "space" not in self.keys:
            return {"event": "status"}
        speed = 0.02 if "shift_l" in self.keys or "shift_r" in self.keys else 0.16
        for i, (up, down) in enumerate(("ws", "ad", "rf")):
            self.xyz[i] += speed * dt * ((up in self.keys) - (down in self.keys))
        self.grip = min(1, max(0, self.grip + 1.5 * dt * (("e" in self.keys) - ("q" in self.keys))))
        return {
            "enable": True,
            "tracked": True,
            "position_m": self.xyz.copy(),
            "quaternion_xyzw": [0, 0, 0, 1],
            "width_m": 0.085 * (1 - self.grip),
        }

    def observe(self, feedback):
        if feedback["index"] != self.index:
            self.keys.clear()
            self.events.clear()
            self.index = feedback["index"]
        if "space" not in self.keys:
            self.grip = feedback["grip_command"]


def main():
    import tkinter as tk

    from PIL import Image, ImageTk

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    keys = Keyboard()
    window = tk.Tk()
    window.title("A0912 | Live imitation")
    preview = tk.Label(window)
    preview.pack()
    status = tk.Label(window, font=("TkFixedFont", 11), justify="left")
    status.pack(pady=6)
    tk.Label(
        window,
        justify="left",
        text=(
            "Hold Space to teach    W/S ±X    A/D ±Y    R/F ±Z    Shift fine    E/Q close/open\n"
            "Release Space to hold    Enter run policy    X hold    Y success    N failure    Esc stop"
        ),
    ).pack(padx=15, pady=8)
    # X11 key repeat sends adjacent release/press events even while Space is held.
    pending = {}

    def press(event):
        key = event.keysym.lower()
        if key in pending:
            window.after_cancel(pending.pop(key))
        keys.press(key)

    def release(event):
        key = event.keysym.lower()

        def finish():
            pending.pop(key, None)
            keys.release(key)

        pending[key] = window.after_idle(finish)

    window.bind("<KeyPress>", press)
    window.bind("<KeyRelease>", release)
    window.bind("<FocusOut>", lambda _: keys.hold())
    window.protocol("WM_DELETE_WINDOW", lambda: keys.press("escape"))
    with (
        socket.create_connection((HOST, args.port), timeout=2) as conn,
        conn.makefile("rb") as reader,
    ):
        seq, last = 0, time.monotonic()

        def poll():
            nonlocal seq, last
            now = time.monotonic()
            data = keys.packet(min(0.1, now - last))
            data.update(seq=seq, stamp=time.time())
            seq, last = seq + 1, now
            try:
                conn.sendall((json.dumps(data) + "\n").encode())
                line = reader.readline()
            except OSError:
                line = b""
            if not line or data.get("event") == "stop":
                window.destroy()
                return
            reply = json.loads(line)
            if reply.get("jpeg"):
                keys.observe(reply)
                rgb = Image.open(BytesIO(base64.b64decode(reply["jpeg"])))
                preview.photo = ImageTk.PhotoImage(rgb.resize((640, 512)))
                preview.configure(image=preview.photo)
                xyz = " ".join(f"{v * 1000:5.0f}" for v in reply["tcp"])
                status.configure(
                    text=(
                        f"Layout {reply['index']}   Tick {reply['tick']}   {reply['phase']}   {reply['reason']}   {reply['score']}\n"
                        f"TCP mm  {xyz}   Grip {keys.grip:.2f}   Updates {reply['updates']}"
                    )
                )
            window.after(45, poll)

        poll()
        window.mainloop()


if __name__ == "__main__":
    main()
