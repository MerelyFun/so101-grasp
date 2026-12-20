import av
import pi05_snacks_pilot as sim
def save_video(path, images, fps):
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=fps)
        stream.width = stream.height = sim.SIZE
        stream.pix_fmt = "yuv420p"
        for rgb in images:
            video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        video.mux(stream.encode())
