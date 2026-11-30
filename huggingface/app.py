import spaces
import gradio as gr
import torch
import numpy as np
from PIL import Image, ImageOps
from spandrel import ModelLoader
from pathlib import Path
import math, tempfile, urllib.request, os, time, shutil


# Official Real-ESRGAN checkpoints, loaded once at startup as ZeroGPU recommends.
WEIGHTS = Path("weights")
WEIGHTS.mkdir(exist_ok=True)
MODELS = {}
for key, name, release in [
    ("photo", "RealESRGAN_x4plus", "v0.1.0"),
    ("logo", "RealESRGAN_x4plus_anime_6B", "v0.2.2.4"),
]:
    path = WEIGHTS / (name + ".pth")
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(
            f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release}/{name}.pth", tmp
        )
        tmp.replace(path)
    model = ModelLoader().load_from_file(str(path))
    assert model.scale == 4
    MODELS[key] = model.to(device="cuda", dtype=torch.float16).eval()

def prepare_image(path, scale, quality):
    if not path or os.path.getsize(path) > 25 * 1024**2:
        raise gr.Error("Choose an image under 25 MB.")
    with Image.open(path) as im:
        if im.width * im.height > 40_000_000:
            raise gr.Error("Maximum input: 40 megapixels.")
        img = ImageOps.exif_transpose(im).convert("RGBA")
    w, h = img.size
    factor = 7680 / max(w,h) if scale == "8k" else int(scale)
    factor = min(factor, 8192 / max(w,h), math.sqrt(33_554_432 / (w*h)))
    ow, oh = max(1, round(w*factor)), max(1, round(h*factor))
    limit = 1536 if quality == "detail" else 768
    area = 1_500_000 if quality == "detail" else 500_000
    f = min(1, limit / max(w,h), math.sqrt(area/(w*h)))
    iw, ih = max(1, round(w*f)), max(1, round(h*f))
    src = img.resize((iw,ih),Image.Resampling.LANCZOS) if f < 1 else img
    rgb = Image.new("RGB", src.size, "white")
    rgb.paste(src.convert("RGB"), mask=src.getchannel("A"))
    return img, np.array(rgb), (ow,oh)

@spaces.GPU(duration=60)
def enhance(path, mode, scale, quality, progress=gr.Progress()):
    if mode not in MODELS or scale not in ("2","4","8k") or quality not in ("balanced","detail"):
        raise gr.Error("Invalid enhancement settings.")
    progress(0.02, desc="Preparing image")
    source, rgb, target = prepare_image(path, scale, quality)
    h,w = rgb.shape[:2]
    model=MODELS[mode]
    tile,pad,s=192,24,4
    result=np.empty((h*s,w*s,3),dtype=np.uint8)
    total=math.ceil(h/tile)*math.ceil(w/tile)
    completed=0
    try:
        with torch.inference_mode():
            for y in range(0,h,tile):
                for x in range(0,w,tile):
                    y1,x1=min(h,y+tile),min(w,x+tile)
                    ya,xa=max(0,y-pad),max(0,x-pad)
                    yb,xb=min(h,y1+pad),min(w,x1+pad)
                    t=torch.from_numpy(rgb[ya:yb,xa:xb].copy()).permute(2,0,1).unsqueeze(0).to("cuda",dtype=torch.float16)/255
                    pred=model(t)
                    crop=pred[0,:, (y-ya)*s:(y1-ya)*s,(x-xa)*s:(x1-xa)*s]
                    result[y*s:y1*s,x*s:x1*s]=(crop.clamp(0,1)*255).round().to(torch.uint8).permute(1,2,0).cpu().numpy()
                    del t,pred,crop
                    completed+=1
                    progress(.05+.80*completed/total,desc="GPU tile processing")
    except torch.cuda.OutOfMemoryError:
        raise gr.Error("GPU memory full. Try Balanced mode.")
    finally:
        torch.cuda.empty_cache()
    progress(.88,desc="Preparing export")
    out=Image.fromarray(result)
    del result
    if out.size != target:
        out=out.resize(target,Image.Resampling.LANCZOS)
    alpha=source.getchannel("A")
    if alpha.getextrema()[0]<255:
        out.putalpha(alpha.resize(target,Image.Resampling.LANCZOS))
    # Remove older original exports; Gradio separately cleans its managed cache.
    for old in Path("/tmp").glob("hires-*"):
        if old.is_dir() and not old.is_symlink() and time.time()-old.stat().st_mtime>3600:
            shutil.rmtree(old,ignore_errors=True)
    folder=Path(tempfile.mkdtemp(prefix="hires-",dir="/tmp"))
    full=folder/f"hires-{target[0]}x{target[1]}.png"
    preview=folder/"preview.png"
    out.save(full,compress_level=1)
    out.thumbnail((1200,1200),Image.Resampling.LANCZOS)
    out.save(preview)
    return str(full),str(preview),f"{target[0]} × {target[1]} px | Cloud GPU | AI input {w} × {h} | 4× AI + resize where needed"

with gr.Blocks(delete_cache=(3600,3600)) as demo:
    gr.Markdown("# HiRes Cloud GPU\nReal-ESRGAN. Images are uploaded to this Space. Avoid confidential images.")
    inp=gr.File(label="Photo / logo",file_types=["image"],type="filepath")
    mode=gr.Radio(["photo","logo"],value="photo",label="Image type")
    scale=gr.Radio(["2","4","8k"],value="4",label="Resolution")
    quality=gr.Radio(["balanced","detail"],value="balanced",label="Quality")
    go=gr.Button("Enhance",variant="primary")
    result=gr.File(label="Full resolution PNG")
    preview=gr.File(label="Preview")
    info=gr.Textbox(label="Details")
    go.click(enhance,[inp,mode,scale,quality],[result,preview,info],api_name="enhance",concurrency_limit=1)
demo.queue(max_size=10,default_concurrency_limit=1).launch(max_file_size="25mb")
