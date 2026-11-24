# ViDiHand: The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction

<p align="center">
<a href="https://github.com/NTUYWANG103">Yuxi Wang</a>, <a href="https://scholar.google.com/citations?user=t2LceXoAAAAJ&hl=en">Chengkai Jin</a>, <a href="https://scholar.google.com/citations?user=1974qvQAAAAJ&hl=en">Yufei Liu</a>, <a href="https://vicky0522.github.io/Wenqi-Ouyang/">Wenqi Ouyang</a>, <a href="https://wtybest.github.io/">Tianyi Wei</a>, <a href="https://dr.ntu.edu.sg/browse?type=author&value=Zeng,+Zhiwei">Zhiwei Zeng</a>, <a href="https://scholar.google.com/citations?user=QNkS4KEAAAAJ&hl=zh-CN">Siyuan Huang</a>, <a href="https://personal.ntu.edu.sg/zqshen/">Zhiqi Shen</a>, <a href="https://xingangpan.github.io/">Xingang Pan</a>
</p>

<p align="center">Nanyang Technological University &nbsp;·&nbsp; Shanghai Jiao Tong University</p>

<p align="center">
<a href="https://arxiv.org/abs/2606.30308"><img src='https://img.shields.io/badge/arXiv-2606.30308-b31b1b.svg'></a>
<a href="https://vidihand.github.io/"><img src='https://img.shields.io/badge/Project-Page-green.svg'></a>
<a href="https://huggingface.co/spaces/WANG-XIXI/ViDiHand2"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-yellow'></a>
<a href="https://huggingface.co/WANG-XIXI/ViDiHand"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow'></a>
</p>

<div align="center">
  <video src="https://github.com/user-attachments/assets/62c8ce5c-8ae2-413d-9976-19005385d5b4" width="100%" controls></video>
</div>

## Latest News

- **[2026-11]** ViDiHand2 is released. <a href="https://arxiv.org/abs/2611.30597"><img src='https://img.shields.io/badge/arXiv-2611.30597-b31b1b.svg'></a> <a href="https://vidihand2.github.io/"><img src='https://img.shields.io/badge/Project-Page-green.svg'></a>

## Installation

```bash
conda create -n vidihand python=3.10 -y && conda activate vidihand
pip install -r requirements.txt
```

## Quick Start

```python
from utils.io import load_sample, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model  # ViDiHand: vidihand_v1.inference

sample = load_sample("datasets/sample/plant.mp4", "datasets/sample/plant_camera.json")
prediction = load_model()(sample)
frames = Visualizer().render_mano(prediction["mano"], sample["video"], sample["K"])
save_video("results/vidihand_v2/plant/mano.mp4", frames, sample["fps"])
```

More examples: [demo.ipynb](demo.ipynb). Gradio demo: `python demo_gradio/app.py`.

## Checkpoints

Both models are trained on [EgoHandBench](https://github.com/NTUYWANG103/EgoHandBench). The weights download automatically into `checkpoints/` on first use.

| Model | Weights |
|---|---|
| ViDiHand2 | [🤗 Hugging Face](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v2) |
| ViDiHand | [🤗 Hugging Face](https://huggingface.co/WANG-XIXI/ViDiHand/tree/main/vidihand_v1) |

## SLAM

Without a camera calibration, record the iPhone's intrinsics or estimate them with one of these tools, then save them in the camera JSON
format of [datasets/sample/](datasets/sample/):

- [iPhone Hardware SDK](https://github.com/NTUYWANG103/Hand2World/tree/master/hand2world_demo/hand2world-cam)
- [ViPE](https://github.com/nv-tlabs/vipe)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [MoGe](https://github.com/microsoft/MoGe)
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)

## Citation

If you find our work useful, please consider giving a star and citing:

```bibtex
@misc{wang2026surprisingeffectivenessvideodiffusion,
      title={The Surprising Effectiveness of Video Diffusion Models for Hand Motion Reconstruction},
      author={Yuxi Wang and Chengkai Jin and Yufei Liu and Wenqi Ouyang and Tianyi Wei and Zhiwei Zeng and Siyuan Huang and Zhiqi Shen and Xingang Pan},
      year={2026},
      eprint={2606.30308},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.30308},
}

@misc{wang2026vidihand2unifyingvideodiffusion,
      title={ViDiHand2: Unifying Video Diffusion Priors and Hand Geometry for 3D Hand Motion Reconstruction in the Wild},
      author={Yuxi Wang and Yufei Liu and Chengkai Jin and Qingyue Chen and Wenqi Ouyang and Tianyi Wei and Kerui Ren and Siyuan Huang and Zhiqi Shen and Hongsheng Li and Xingang Pan},
      year={2026},
      eprint={2611.30597},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.30597},
}
```
