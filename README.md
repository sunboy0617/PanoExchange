<h1 align="center">PanoExchange: Consistent Multi-Agent<br>World Modeling with&nbsp;a&nbsp;Shared Panoramic&nbsp;State</h1>

<p align="center">
  <a href="https://haowensun-me.github.io/">Haowen Sun</a><sup>1,*</sup>, &nbsp;
  Yiwei Zhang<sup>1,*</sup>, &nbsp;
  Ruian Zeng<sup>1</sup>, &nbsp;
  <a href="https://yanran-zhang.github.io/">Yanran Zhang</a><sup>1</sup>,<br>
  <a href="https://wzzheng.net/">Wenzhao Zheng</a><sup>1,2</sup>, &nbsp;
  <a href="https://www.au.tsinghua.edu.cn/en/info/1078/3196.htm">Jie Zhou</a><sup>1</sup>, &nbsp;
  <a href="https://vinuni.edu.vn/people/tan-yap-peng/">Yap-Peng Tan</a><sup>3</sup>, &nbsp;
  <a href="https://ivg.au.tsinghua.edu.cn/jiwen_lu/">Jiwen Lu</a><sup>1,†</sup>
  <br>
  <sup>1</sup>Tsinghua&nbsp;University &nbsp;
  <sup>2</sup>University&nbsp;of&nbsp;California,&nbsp;Berkeley &nbsp;
  <sup>3</sup>VinUniversity
  <br>
  <sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.47118"><img src="https://img.shields.io/badge/arXiv-2612.47118-b31b1b.svg" alt="arXiv 2612.47118"/></a> &nbsp;
  <a href="https://haowensun-me.github.io/panoexchange"><img src="https://img.shields.io/badge/Project_Page-Website-green.svg" alt="Project page"/></a> &nbsp;
  <a href="https://huggingface.co/datasets/Sunboy0617/PanoXAgent"><img src="assets/hugging-face-tasks.svg" alt="Hugging Face Dataset"/></a> &nbsp;
  <a href="#-1-installation"><img src="https://img.shields.io/badge/Installation-Python_3.10-blue.svg" alt="Installation for Python 3.10"/></a> &nbsp;
  <a href="#-2-model-configuration"><img src="https://img.shields.io/badge/Model-Config-yellow.svg" alt="Model configuration"/></a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="PanoExchange teaser showing two agents exploring a shared environment and their views in a common panorama" width="100%"/>
  <br>
  Geometry-guided joint panoramic and multi-agent video generation.
</p>

## 🔥 News
- **[2026/12]** — Release the PanoExchange [paper](https://arxiv.org/abs/2612.47118) and [project page](https://haowensun-me.github.io/panoexchange/).
- **[2026/12]** — Release inference and data processing code here, and [PanoXAgent dataset](https://huggingface.co/datasets/Sunboy0617/PanoXAgent) .


## 📢 Release Status

- [x] Environment setup guidance
- [x] PanoXAgent Dataset on [Hugging Face](https://huggingface.co/datasets/Sunboy0617/PanoXAgent)
- [x] Data preprocessing tools
- [x] Inference code and configurations
- [ ] Pretrained checkpoints
- [ ] Training code and configurations

Remaining resources will be added in future updates (within 2 weeks).


## 📦 1. Installation

We use a single environment for panoramic completion, geometry processing, and
video generation. The setup has been tested on Linux with Python 3.10,
PyTorch 2.6.0 / CUDA 12.4, and an NVIDIA H20-3e GPU.

From the repository root:

```bash
conda create -n panoexchange python=3.10.20 pip -y
conda activate panoexchange

python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/unified-py310-cu124.lock.txt
```

An NVIDIA driver compatible with CUDA 12.4 is required. The tested setup uses
PyTorch SDPA; FlashAttention is optional. DiffSynth and Depth Anything 3 source
components are included in `third_party/`, and video IO dependencies are included
in the requirements. Separate MoVerse or GenRec installations are not needed.

Optionally check CUDA availability:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 🔧 2. Model Configuration

**Trained PanoExchange checkpoints are not yet publicly available.** Running
the examples requires compatible trained checkpoints in addition to the public
backbone weights.

Create a local configuration:

```bash
mkdir -p .local
cp -n configs/runtime.example.json .local/runtime.json
python -c "import sys; print(sys.executable)"
```

Edit `.local/runtime.json` with absolute paths. Set `stage1_python` and
`stage2_python` to the same Python executable printed above, and `da3_source` to
this repository's `third_party` directory.

| Setting | Required asset |
|---|---|
| `flux_model` | FLUX.1-Fill-dev model directory |
| `gimbal_lora` | Gimbal LoRA `.safetensors` file |
| `stage1_checkpoint` | Trained Stage 1 adapter directory |
| `wan22_dir` | Wan2.2-TI2V-5B model directory |
| `da3_model` | DA3NESTED-GIANT-LARGE-1.1 model directory |
| `pano_lora`, `pano_action` | Panoramic LoRA and action weight files |
| `pov_control_checkpoint` | Perspective camera-control weight file |
| `perspective_base_checkpoint` | Trained perspective-base checkpoint directory |
| `stage2_checkpoint` | Complete trained Stage 2 checkpoint directory, including metadata |

Local configuration files under `.local/` are ignored by Git.

## 🚀 3. Run Examples

Each example provides the agents' first-frame images, prompts, and camera
trajectories. Stage 1 completes a shared panorama; Stage 2 generates the
perspective and panoramic videos jointly.

| Example | Agents | Input directory |
|---|---:|---|
| CARLA night | 2 | `examples/carla_night/` |
| CARLA multi-agent | 3 | `examples/carla_3agent/` |
| CARLA multi-agent | 4 | `examples/carla_4agent/` |

With the environment activated and model paths configured, choose an example:

```bash
# 2 agents
GPU=0 bash scripts/inference/demo_2agent.sh

# 3 agents
GPU=0 bash scripts/inference/demo_3agent.sh

# 4 agents
GPU=0 bash scripts/inference/demo_4agent.sh
```

To run the stages separately:

```bash
GPU=0 bash scripts/inference/demo_2agent.sh --stage stage1
GPU=0 bash scripts/inference/demo_2agent.sh --stage stage2
```

Generated files are saved under `outputs/demos/<example>/`:

```text
stage1/
├── projection.png
├── projection_known_mask.png
└── pano.png
stage2/
├── a.mp4
├── b.mp4
├── ...          # c.mp4 / d.mp4 for additional agents
└── pano.mp4
```

Videos contain 77 frames at 15 fps. Intermediate caches are stored in
`cache/demos/<example>/`. Outputs and caches are generated locally.

The unified environment has passed an end-to-end test of `carla_night`.
The 3/4-agent examples were previously tested in the original environments.

## 📚 Citation

If you use PanoExchange in your research, please consider to cite our paper:

```bibtex
@misc{panoexchange,
  title  = {{PanoExchange}: Consistent Multi-Agent World Modeling with a Shared Panoramic State},
  author  = {Sun, Haowen and Zhang, Yiwei and Zeng, Ruian and Zhang, Yanran and Zheng, Wenzhao and Zhou, Jie and Tan, Yap-Peng and Lu, Jiwen},
  journal = {arXiv preprint arXiv:2612.47118},
  year    = {2026}
}
```

## 🤝 Acknowledgements

We thank the authors of [Gamma-World](https://github.com/nv-tlabs/Gamma-World),
[Solaris](https://github.com/solaris-wm/solaris),
[MultiWorld](https://github.com/CIntellifusion/MultiWorld) for sharing their code and research
on multi-agent world model!
