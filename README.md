# ComfyUI-Cosmos3

ComfyUI custom nodes for the **NVIDIA Cosmos3** Mixture-of-Transformers family (**Cosmos3-Edge**, **Cosmos3-Nano**, **Cosmos3-Super**) with native single-file **ConvRot (`INT8`, `INT6`, `INT4`)** support via `comfy-kitchen` and built-in **Cosmos3-Edge VLM Reasoning (`<think>` & VQA)** — requiring **zero** git-branch `diffusers` or `transformers` installs.

---

## Supported Hugging Face Models

| Model | Precision | Hugging Face Repo |
| :--- | :--- | :--- |
| **Cosmos3-Edge ConvRot** | `INT8` (3.92 GB) / `INT6` (3.40 GB) / `INT4` (2.69 GB) | [SUSSYEATING/Cosmos3-Edge-ConvRot](https://huggingface.co/SUSSYEATING/Cosmos3-Edge-ConvRot) |
| **Cosmos3-Edge (Base)** | `BF16` (6.74 GB) | [nvidia/Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) |

Browse all ConvRot models on [huggingface.co/SUSSYEATING](https://huggingface.co/SUSSYEATING).

---

## Nodes (`Cosmos3` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `Cosmos3Loader` | **Cosmos3 Loader** | Single-file ConvRot `.safetensors` dropdown + folder loader with native ComfyUI `ModelPatcherDynamic` VRAM streaming and auto-fetched VAE/tokenizer/config |
| `Cosmos3UndTowerLoader` | **Cosmos3 Und Tower Loader (reasoner)** | Optional layer-streaming understanding tower for `split_reasoner` mode |
| `Cosmos3TextEncode` | **Cosmos3 Text Encode** | Prompt tokenization for Text-to-Video, Image-to-Video, and Text-to-Image (`num_frames=1`) |
| `Cosmos3DefaultNegativePrompt` | **Cosmos3 Default Negative Prompt** | Bundled negative prompt helper |
| `Cosmos3EmptyLatentVideo` | **Cosmos3 Empty Latent Video** | Empty Wan2.2 48-ch latent (`length=1` for T2I, `4k+1` for video) |
| `Cosmos3ImageToVideo` | **Cosmos3 Image to Video** | First-frame I2V conditioning |
| `Cosmos3Scheduler` | **Cosmos3 Scheduler (UniPC sigmas)** | FlowUniPC shifted sigmas (`5.0` @ 480p, `10.0` @ 720p, or `distilled_4step`) |
| `Cosmos3Reasoner` | **Cosmos3 Edge Reasoner (VLM / `<think>`)** | Pure-PyTorch SigLIP2 + ConvRot UND VLM Reasoning (`<think>` + VQA) over images, video frame batches, or text with native ComfyUI DynamicVRAM streaming |
| `Cosmos3EmptyAVLatentVideo` / `Cosmos3SplitAVLatent` / `Cosmos3AudioDecode` | **Cosmos3 AV Nodes** | Joint 48 kHz stereo Audio+Video nodes for checkpoints with a `sound_tokenizer` (e.g. Cosmos3-Nano) |

---

## Installation

### Option 1: ComfyUI Manager / ComfyUI Registry
Search for **ComfyUI Cosmos3** in ComfyUI Manager, or run:
```bash
comfy node install comfyui-cosmos3
```

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SUSSYEATING/ComfyUI-Cosmos3.git
pip install -r ComfyUI-Cosmos3/requirements.txt
```

### Model Placement
1. Place any Cosmos3 `.safetensors` checkpoint (e.g. `cosmos3-edge-int8-convrot.safetensors`, `int6`, or `int4`) into `ComfyUI/models/cosmos3/` (or `ComfyUI/models/diffusion_models/`).
2. Auxiliary files (`transformer/config.json`, `vae/`, tokenizer, and `vision_encoder/` for reasoning) load locally from `ComfyUI/models/cosmos3/<ModelName>/` if present or download automatically from Hugging Face Hub on first run and reuse offline afterward.
3. Restart ComfyUI and wire **Cosmos3 Loader** → **Cosmos3 Text Encode** → **CFGGuider** + **SamplerCustomAdvanced** (`uni_pc_bh2`, `Cosmos3 Scheduler`) → **VAEDecode**, or run **Cosmos3 Edge Reasoner** directly on images/video frames.

---

## Example Workflows

Drag any image below into ComfyUI to load the workflow, or download the JSON directly. Also available in ComfyUI's **Templates** browser after installing the node pack.

<table>
<tr>
<td align="center"><img src="example_workflows/cosmos3_edge_t2v.png" width="165" alt="Text to Video"><br><b>Text to Video</b><br><a href="example_workflows/cosmos3_edge_t2v.json">JSON</a> · <a href="example_workflows/cosmos3_edge_t2v.png">PNG</a></td>
<td align="center"><img src="example_workflows/cosmos3_edge_i2v.png" width="165" alt="Image to Video"><br><b>Image to Video</b><br><a href="example_workflows/cosmos3_edge_i2v.json">JSON</a> · <a href="example_workflows/cosmos3_edge_i2v.png">PNG</a></td>
<td align="center"><img src="example_workflows/cosmos3_edge_t2i.png" width="165" alt="Text to Image"><br><b>Text to Image</b><br><a href="example_workflows/cosmos3_edge_t2i.json">JSON</a> · <a href="example_workflows/cosmos3_edge_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/cosmos3_edge_reasoner.png" width="165" alt="Reasoner (VLM)"><br><b>Reasoner (VLM)</b><br><a href="example_workflows/cosmos3_edge_reasoner.json">JSON</a> · <a href="example_workflows/cosmos3_edge_reasoner.png">PNG</a></td>
</tr>
</table>

---

## License

Node code is MIT-licensed (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE), including Apache-2.0 vision/mRoPE notices from Hugging Face `transformers`). NVIDIA Cosmos3 model weights remain under **OpenMDW-1.1**.
