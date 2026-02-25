# TLQ
This repository is the official implementation of [Rethinking Practical and Efficient Quantization Calibration for Vision-Language Models ](https://arxiv.org/abs/2602.07899).

## Method
![method](./imgs/methods.png)
Overview of our proposed **T**oken-level Importance-aware **L**ayer-wise **Q**uantization framework. 
**(a)** Gradient-guided token selection identifies output-sensitive tokens for calibration, reducing token-agnostic bias from redundant tokens.
**(b)** Quantization-exposed layer-wise calibration propagates quantized activations across layers to align calibration with the inference path. **(c)** Memory-efficient calibration under deployment constraints is achieved by decoupling layer-wise inference, scale computation, and loss evaluation across multiple GPUs, enabling calibration on three 24GB RTX3090 GPUs instead of a single 80GB A100.

## Overall
![overall](./imgs/visual.png)
**Left**: TLQ is compared with three representative PTQ baselines across two vision–language models with three model scales under two quantization settings. TLQ achieves the highest percentage of FP16 accuracy retained after quantization across all settings, demonstrating strong stability. **Right**: Illustration of the hardware efficiency of the proposed framework, which reduces the requirement from a single 80GB A100 GPU to a practical setup using three 24GB RTX3090 GPUs.



## Set up
```
git clone --recurse-submodules https://github.com/chairman-lu/TLQ.git
cd TLQ
conda create -n tlq python=3.10
conda activate tlq
bash set_env.sh
```
## Calibration
```
python3 -W ignore quant.py \
    --config configs/LLaVA-onevision-05B/7b_weight_activation.yaml
```
## Evaluation
```
python3 -W ignore quant.py \
    --config configs/LLaVA-onevision-05B/eval1.yaml
```
## Citation
```
@article{shang2026tlq,
  title={Rethinking Practical and Efficient Quantization Calibration for Vision-Language Models},
  author={Shang, Zhenhao and Jing, Haizhao and Wei, Guoting and Zhang, Haokui and Xiao, Rong and Gao, Jianqing and Wang, Peng},
  journal={arXiv preprint arXiv:2602.07899},
  year={2026}
}
```
## Acknowledgement
This repository is partially built upon:
- https://github.com/thu-nics/MBQ

We thank the original authors for their contributions.

## Contact us
- Zhenhao Shang: shangzhenhao@mail.nwpu.edu.cn
- Haizhao Jing: haizhao_jing@mail.nwpu.edu.cn