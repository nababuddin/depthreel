# DepthReel 🎬

[English](README.md) · বাংলা

**যেকোনো ভিডিওকে grayscale depth-map ভিডিওতে রূপান্তর করুন — সাদা = কাছে,
কালো = দূরে — আপনার CPU-তেই লোকালভাবে। কোনো upload নেই, কোনো API key নেই,
GPU লাগবে না।**

> ▶️ **ব্রাউজারে ফ্রিতে চেষ্টা করুন:** https://nababuddin.github.io/depthreel/ — install লাগবে না, কিছু upload হয় না (প্রথম 15s, আপনার device-এই চলে)।

তৈরি করা হয়েছে AI video creator-দের জন্য, যাদের control / reference signal
হিসেবে পরিষ্কার depth pass দরকার: ControlNet-style depth conditioning, video
model-এর জন্য motion ও structure guidance, relighting ও VFX compositing,
parallax এবং 3D-photo effect।

```
input.mp4 ──► ffmpeg decode ──► Depth Anything V2 Small (ONNX, CPU)
          ──► temporally-smoothed normalization (no brightness flicker)
          ──► ffmpeg encode ──► input-depth.mp4
```

## আগে / পরে

| মূল frame | DepthReel output |
|---|---|
| আপনার clip, যেমনটা তোলা হয়েছে | একই framing ও timing, grayscale: সামনের subject রেন্ডার হয় **উজ্জ্বল সাদা**, background ধীরে ধীরে **কালো** হয়ে যায়, মাঝখানে মসৃণ gradient |

Normalization range ~0.5 s window জুড়ে median-smoothed হওয়ায় depth-এর
brightness frame-to-frame স্থির থাকে, pump বা flicker করে না — অন্য model
যখন এটাকে guidance হিসেবে ব্যবহার করে তখন এটা গুরুত্বপূর্ণ।

> 📸 আসল before/after demo (মূল footage) আসছে। সাহায্য করতে চান?
> [`ISSUES.md`](ISSUES.md) দেখুন।

## প্রয়োজনীয়তা

- Python **3.10+**
- আপনার PATH-এ **ffmpeg** (`ffprobe` সহ) —
  [download](https://ffmpeg.org/download.html), অথবা
  `sudo apt install ffmpeg` · `brew install ffmpeg` ·
  `winget install Gyan.FFmpeg`
- Depth Anything V2 **Small** ONNX weights (একবারের download, নিচে)

## Install

```bash
git clone https://github.com/nababuddin/depthreel.git
cd depthreel
pip install .
```

অথবা development-এর জন্য:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m depthreel --help
```

## Model সংগ্রহ

Model weights এই repo-তে **অন্তর্ভুক্ত নয়**। Hugging Face থেকে quantized
Depth Anything V2 Small ONNX model (~26 MB) download করুন:

```bash
pip install -U huggingface_hub
hf download onnx-community/depth-anything-v2-small \
  onnx/model_quantized.onnx --local-dir models
```

এতে আপনি পাবেন `models/onnx/model_quantized.onnx`। সেটা `--model` দিয়ে
দিন, অথবা `models/model_quantized.onnx`-এ রাখুন/copy করুন (এটাই default
path যেখানে DepthReel খোঁজে)।

> **⚠️ Model licensing — এটা পড়ুন।**
> DepthReel-এর নিজের code MIT। Model আলাদা:
> **Depth Anything V2 _Small_ Apache-2.0** (commercial ব্যবহার ঠিক আছে), কিন্তু
> **Base / Large / Giant CC-BY-NC-4.0 — শুধু non-commercial।**
> DepthReel Small model-এর জন্যই তৈরি ও documented। আপনি যদি `--model`-কে
> বড় variant-এর দিকে নির্দেশ করেন, সেই license আপনার দায়িত্ব।
> সূত্র: [Depth Anything V2 repository](https://github.com/DepthAnything/Depth-Anything-V2)
> বলে "Depth-Anything-V2-Small model is under the Apache-2.0 license.
> Depth-Anything-V2-Base/Large/Giant models are under the CC-BY-NC-4.0
> license"; এখানে ব্যবহৃত [ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/main/onnx)-এ
> tag আছে `license:apache-2.0`।

## Docker দিয়ে চালানো

Image-এ DepthReel ও `ffmpeg` আছে, কিন্তু model weights **নেই**: model
(উপরে "Model সংগ্রহ" অনুযায়ী download করা), আপনার input এবং output
directory volume হিসেবে mount করুন।

```bash
docker build -t depthreel .

mkdir -p input output
# put clip.mp4 in input/, and the weights at models/onnx/model_quantized.onnx
docker run --rm \
  -v "$PWD/input:/input:ro" \
  -v "$PWD/output:/output" \
  -v "$PWD/models:/models:ro" \
  depthreel /input/clip.mp4 \
    -o /output/clip-depth.mp4 \
    --model /models/onnx/model_quantized.onnx
```

Container non-root user (UID 10001) হিসেবে চলে। আপনার host-এ `/output` যদি
সেই user-এর জন্য writable না হয়, `docker run` command-এ
`--user "$(id -u):$(id -g)"` যোগ করুন যাতে output file-এর মালিক আপনি হন।
Usage section-এর যেকোনো `depthreel` flag একইভাবে শেষে যোগ করা যায়, আর
`docker run --rm depthreel --help` সবগুলো তালিকাভুক্ত করে।

## ব্যবহার

```bash
# Simplest: writes clip-depth.mp4 next to the input
depthreel clip.mp4 --model models/onnx/model_quantized.onnx

# Choose the output, force 24 fps, keep the original audio
depthreel clip.mp4 -o depth.mp4 --fps 24 --keep-audio

# Trim first (seconds), e.g. cut black head/tail
depthreel clip.mp4 --start 3.9 --end 35.7

# Some tools expect near = black
depthreel clip.mp4 --invert

# Faster on a weak CPU: smaller model input, more threads
depthreel clip.mp4 --max-model-side 392 --threads 8

# Side-by-side demo video (original left / depth right; stacked for 9:16)
depthreel clip.mp4 --side-by-side --keep-audio -o demo.mp4
```

Output resolution ও aspect ratio source-এর সঙ্গে মেলে (বেজোড় dimension
x264/yuv420p-এর জন্য 1 px ছাঁটা হয়)। Vertical 9:16 reel, 16:9, square —
সবই ঠিক আছে। প্রতিটি flag-এর জন্য `depthreel --help` চালান।

### Options

| Flag | Default | অর্থ |
|---|---|---|
| `-o, --output` | `<input>-depth.mp4` | Output video path |
| `--model` | `models/model_quantized.onnx` | ONNX weights path |
| `--fps` | source fps | Output frame rate |
| `--start` / `--end` | — | Trim, সেকেন্ডে |
| `--invert` | off | কাছে = সাদার বদলে কালো |
| `--batch-size` | 8 | প্রতি inference batch-এ frame |
| `--threads` | 4 | Inference-এর জন্য CPU thread |
| `--crf` | 16 | x264 quality (কম = ভালো/বড়) |
| `--keep-audio` | off | Source audio copy করা, মিলিয়ে trim করা |
| `--max-model-side` | 518 | Model input-এর লম্বা দিকের সীমা (কম = দ্রুত, নরম) |
| `--quiet` | off | শুধু error ও চূড়ান্ত output path print করা |
| `--verbose` | off | ffmpeg command ও প্রতি-stage timing দেখানো |
| `--side-by-side` | off | এক ভিডিওতে মূল + depth (side-by-side, অথবা vertical-এর জন্য stacked) |

### কতটা দ্রুত?

সাধারণ CPU-তে, default 518 px model input ও quantized model দিয়ে প্রতি
frame-এ মোটামুটি **0.3–0.7 s** আশা করুন — 30 s / 30 fps clip (900 frame)
লাগবে 5–11 মিনিটের মতো। (ছোট shared-CPU cloud VM-এ মাপা ~0.7 s/frame;
desktop CPU আরও দ্রুত হবে।) শুধু দ্রুত preview দরকার হলে `--fps` ও
`--max-model-side` কমান। (আসল machine-এর benchmark contribution হিসেবে খুবই
স্বাগত — `ISSUES.md` দেখুন।)

### টিপস

- **Letterboxed footage:** DepthReel পুরো frame process করে, কালো bar সহ।
  সবচেয়ে পরিষ্কার depth-এর জন্য আগে bar trim/crop করুন
  (`ffmpeg -vf crop=...`), অথবা auto letterbox detection যোগ করতে আমাদের
  সাহায্য করুন — এটা `ISSUES.md`-তে আছে।
- **Memory:** প্রতিটি frame-এর raw depth RAM-এ রাখা হয় (float16) যাতে
  normalization সময় জুড়ে smooth করা যায়। খুব লম্বা clip অনেক memory
  ব্যবহার করবে; `--start/--end` দিয়ে trim করে chunk-এ process করুন।
  Streaming support roadmap-এ আছে।
- **ffmpeg/model না থাকার error** স্পষ্ট — DepthReel ঠিক বলে দেয় কী install
  বা download করতে হবে।
- আরও উত্তর? [FAQ ও troubleshooting guide](docs/faq.md) দেখুন।

## Roadmap

- [ ] Still-image input (একক depth map PNG)
- [ ] Batch folder mode
- [ ] GIF / WebM output
- [ ] Preview-এর জন্য color depth colormap (turbo, inferno)
- [ ] ETA সহ progress bar
- [ ] Auto letterbox (কালো-bar) detection ও crop
- [ ] লম্বা ভিডিওর জন্য streaming pipeline (কম memory)
- [ ] ঐচ্ছিক GPU execution provider (CUDA / CoreML / DirectML)
- [x] Docker image
- [ ] PyPI-তে `pip install depthreel`

## অবদান

**Contributor চাই — বিশেষ করে AI-video community থেকে প্রথমবার open-source-এ
অবদান রাখছেন যারা।** [`ISSUES.md`](ISSUES.md)-তে 25টি ready-to-pick-up
issue তালিকাভুক্ত, অনেকগুলোতে `good first issue` tag, আর
[`CONTRIBUTING.md`](CONTRIBUTING.md) পুরো flow ব্যাখ্যা করে। Docs, test,
আপনার OS-এর install guide, example clip, feature — সবই গণনা হয়, আর প্রতিটি
merged PR যথাযথ review ও credit পায়।

## Maintainer

তৈরি ও রক্ষণাবেক্ষণ করেন **Seikh Nabab Uddin**
([@nababuddin](https://github.com/nababuddin)) — **Emperor AI**-এর পেছনের AI
video creator। DepthReel শুরু হয়েছিল cinematic AI video কাজের জন্য depth
pass তৈরির internal tool হিসেবে, এখন সবার ব্যবহারের জন্য generalized।

## License

MIT © 2026 Seikh Nabab Uddin — [`LICENSE`](LICENSE) দেখুন।
Model weights এই license-এর আওতায় **নয়**; উপরে "Model সংগ্রহ" দেখুন।
