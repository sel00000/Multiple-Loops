"""Render the README overview directly from the two Multiple Loops simulations."""

from scripts import autonomy_movie as movie
from scripts.assemble import execute


def clip(number, frames, durations):
    prompt, index, _ = movie.CLIPS[number]
    paired = number == 2
    camera = movie.Capture(paired)
    count = movie.STEPS if paired else movie.TICKS * 3

    def view(rig):
        if camera.tick % (6 if paired else 4) == 0:
            frames.append(camera.render(rig))
            durations.append(66)
        if camera.tick == count - 1:
            frames.append(camera.render(rig, final=True))
            durations.append(1200)
        camera.tick += 1

    try:
        report = execute(prompt, index=index, hook=view)
    finally:
        camera.close()
    if not report["success"] or camera.tick != count:
        raise RuntimeError("overview run failed")
    print(report["rig"], report["steps"], report["model_sha256"], flush=True)


if __name__ == "__main__":
    movie.W, movie.VIEW = 1000, 396
    images, ms = [], []
    for idx in (0, 2):
        clip(idx, images, ms)
    images[0].save(movie.ROOT / "docs/overview.webp", save_all=True, append_images=images[1:],
                   quality=78, method=3, loop=0, duration=ms)
