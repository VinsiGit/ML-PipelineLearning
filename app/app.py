import av
import asyncio
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, HTMLResponse
import threading
import queue
import io
import torch
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from my_models import ColorAdjustNet
import platform

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, rgb_signal_tensor, camera_container, is_processing, capture_thread

    # Setup model and camera
    setup_model_and_globals("./models/color_adjust_net.pth", [0, 1, 1])
    setup_camera()
    is_processing = True

    # Start camera capture thread
    capture_thread = threading.Thread(target=camera_capture_thread, daemon=True)
    capture_thread.start()

    yield

    # Cleanup resources
    is_processing = False
    if camera_container:
        camera_container.close()
    model = None
    rgb_signal_tensor = None


app = FastAPI(lifespan=lifespan)

# Global variables
camera_container = None
processing_queue = queue.Queue(maxsize=1)
is_processing = False
current_rgb_signal = [0.0, 0.0, 0.0]


av.logging.set_level(av.logging.ERROR)  # Reduce log verbosity

# --- Global Variables for Model & Device ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = None
rgb_signal_tensor = None
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# --- PyTorch Model Definition ---


def setup_model_and_globals(model_path, rgb_signal_list):
    global model, rgb_signal_tensor, device

    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    torch.backends.cudnn.benchmark = True

    print(f"[INFO] Loading model from {model_path}...")
    model = ColorAdjustNet()
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Use half precision only on GPU
    if device == "cuda":
        model.half()

    signal = torch.tensor(rgb_signal_list, dtype=torch.float32, device=device).clamp(0, 1)
    rgb_signal_tensor = signal.view(1, 3, 1, 1)
    print(f"[INFO] Model and signal tensor ready. RGB Signal: {rgb_signal_list}")


def run_on_tensor(tensor):
    global model, rgb_signal_tensor, device

    with torch.no_grad():
        input_tensor = tensor.unsqueeze(0)
        if device == "cuda":
            input_tensor = input_tensor.half()

        if device == "cuda":
            torch.cuda.synchronize()

        processed_tensor = model(input_tensor, rgb_signal_tensor)

        if device == "cuda":
            torch.cuda.synchronize()

        output_tensor = processed_tensor.squeeze(0).float()
    return output_tensor


# --- Helper Functions ---
def frame_to_tensor(frame):
    img = frame.to_rgb().to_ndarray()  # HWC uint8
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # CHW float32
    return tensor.to(device)


def tensor_to_frame(tensor):
    img = (tensor * 255).clamp(0, 255).byte()  # uint8
    img = img.permute(1, 2, 0).cpu().numpy()  # HWC on CPU
    return av.VideoFrame.from_ndarray(img, format="rgb24")


def setup_camera():
    global camera_container

    camera_container = av.open("/dev/video0", format="v4l2", mode="r")


def frame_to_jpeg_bytes(frame):
    try:
        output_buffer = io.BytesIO()
        container = av.open(output_buffer, format="mjpeg", mode="w")
        stream = container.add_stream("mjpeg", rate=30)
        stream.width = frame.width
        stream.height = frame.height
        stream.pix_fmt = "yuvj420p"

        for packet in stream.encode(frame):
            container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)

        container.close()

        output_buffer.seek(0)
        jpeg_data = output_buffer.read()
        output_buffer.close()

        return jpeg_data
    except:
        return b""


def camera_capture_thread():
    global camera_container, processing_queue, is_processing

    if camera_container is None:
        return

    try:
        for packet in camera_container.demux():
            if not is_processing:
                break

            if packet.stream.type != "video":
                continue

            try:
                for frame in packet.decode():
                    if not is_processing:
                        break

                    if not processing_queue.full():
                        processing_queue.put_nowait(frame)
            except:
                continue
    except:
        pass


async def generate_frames():
    global model, rgb_signal_tensor, current_rgb_signal

    while True:
        try:
            frame = processing_queue.get_nowait()

            # Update model input with current RGB signal
            signal = torch.tensor(
                current_rgb_signal, dtype=torch.float16, device=device
            ).clamp(0, 1)
            rgb_signal_tensor = signal.view(1, 3, 1, 1)

            # Process the frame with neural network
            tensor = frame_to_tensor(frame)
            processed_tensor = run_on_tensor(tensor)
            new_frame = tensor_to_frame(processed_tensor)

            jpeg_data = frame_to_jpeg_bytes(new_frame)

            if jpeg_data:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_data + b"\r\n"
                )

            await asyncio.sleep(1 / 30)
        except:
            await asyncio.sleep(0.1)


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.api_route("/update_colors", methods=["GET", "POST"])
async def update_colors(
    request: Request, red: float = 0.0, green: float = 0.0, blue: float = 0.0
):
    global current_rgb_signal

    if request.method == "POST":
        data = await request.json()
        red = float(data.get("red", red))
        green = float(data.get("green", green))
        blue = float(data.get("blue", blue))

    current_rgb_signal = [red, green, blue]
    return {"status": "success", "colors": current_rgb_signal}


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame"
    )
