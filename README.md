<h1 align="center">Atlases Are Already Inside:<br>Recovering Population Templates from Pretrained Diffusion Models</h1>

<p align="center">
  Jian Shi<sup>1</sup> &nbsp;·&nbsp; John Femiani<sup>2</sup> &nbsp;·&nbsp; Peter Wonka<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>KAUST &nbsp;&nbsp; <sup>2</sup>Miami University
</p>

<p align="center"><b>ICLR 2027</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.30566"><img src="https://img.shields.io/badge/arXiv-2609.30566-b31b1b" alt="Paper on arXiv"/></a>
  <a href="https://huggingface.co/shijianjian/Atlas-In-Diffusion"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffc107" alt="Weights on Hugging Face"/></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-4c6ef5" alt="Citation"/></a>
</p>

<p align="center">
  <img src="examples/3d/t1_brain.gif" width="190"/>
  <img src="examples/3d/airplane.gif" width="190"/>
  <img src="examples/3d/chair.gif" width="190"/>
</p>

A diffusion model trained only to generate images of a population already contains a template
of that population. Running its reverse process without the noise term, from any random seed,
converges to one image: the *intrinsic atlas*. No registration, no optimisation and no
atlas-specific training are involved, and a pretrained model can be used as released.

<table align="center">
  <tr>
    <td align="center"><img src="examples/anatomies/MRT1Brain.png" width="150"/></td>
    <td align="center"><img src="examples/anatomies/MRT2Brain.png" width="150"/></td>
    <td align="center"><img src="examples/anatomies/CTLegs.png" width="150"/></td>
    <td align="center"><img src="examples/modalities/chestxray.png" width="150"/></td>
  </tr>
  <tr>
    <td align="center">T1 brain (3D)</td>
    <td align="center">T2 brain (3D)</td>
    <td align="center">leg CT (3D)</td>
    <td align="center">chest X-ray (2D)</td>
  </tr>
</table>

The atlases are full 3D volumes. The animations at the top show the T1 brain atlas (192³)
recovered from the released 3D-MedDiffusion generator, and the atlases of two ModelNet40 shape
categories, airplane and chair (32³), recovered from a small voxel diffusion model trained
with `generic/`. Below, three orthogonal slices of the brain atlas.

<p align="center"><img src="examples/3d/t1_brain_slices.png" width="620"/></p>

These views are made with `scripts/render3d.py` (needs `scikit-image`):

```bash
python scripts/render3d.py outputs/t1_brain.nii.gz --out examples/3d/t1_brain --level 0.4 --max_size 128
```

## Install

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Tested with Python 3.9, PyTorch 2.1.2 and CUDA 11.8.

## Weights

| file | size | what it is | where it comes from |
|---|---|---|---|
| `PatchVolume4x_s2.ckpt` | 0.2 GB | autoencoder, needed for every 3D atlas | [3D-MedDiffusion release](https://drive.google.com/drive/folders/1h1Ina5iUkjfSAyvM5rUs4n1iqg33zB-J) |
| `BiFlowNet_4x.pt` | 2.5 GB | released generator, "Ours (off-the-shelf)" | same |
| `age_cond_mixjit.pt` | 1.3 GB | our fine-tuned, age-conditioned generator | downloaded automatically from [our Hugging Face repository](https://huggingface.co/shijianjian/Atlas-In-Diffusion) |
| `ddpm2d_chestxray_128.pt` | 0.6 GB | our 2D chest X-ray model | downloaded automatically |

Download the two 3D-MedDiffusion files by hand and put them in `weights/` (or in any folder
named by `ATLAS_WEIGHTS_DIR`). A file found there is always used in place of a download.
Our own files are fetched on first use and kept in the Hugging Face cache.

`age_cond_mixjit.pt` (md5 `0deab765d4425d8110e115f51d314169`) is the model of the paper. The
earlier release used an older checkpoint, `age_cond.pt`, which stays on the Hugging Face
repository and still runs with `python recover.py --weights age_cond.pt --age 50`.

## Recover an atlas

```bash
python recover.py                      # T1 brain, released generator     -> outputs/t1_brain.nii.gz
python recover.py --class 4            # T2 brain; classes are listed by --help
python recover.py --finetuned          # T1 brain, fine-tuned generator   -> outputs/t1_brain_finetuned.nii.gz
python recover.py --age 50             # age-specific atlas               -> outputs/age50.nii.gz
python recover.py --ages 25,45,65      # a family of age-specific atlases
python recover.py --domain chestxray   # 2D chest X-ray                   -> outputs/chestxray.png
```

The three T1 read-outs correspond to the paper as follows.

| command | paper |
|---|---|
| `python recover.py` | Ours (off-the-shelf) |
| `python recover.py --finetuned` | Ours (fine-tuned): the fine-tuned generator with its null age token |
| `python recover.py --age N` | age-conditioned family; the paper reports ages 22 to 75 |

<table align="center">
  <tr>
    <td align="center"><img src="examples/age_family/age25.png" width="110"/></td>
    <td align="center"><img src="examples/age_family/age35.png" width="110"/></td>
    <td align="center"><img src="examples/age_family/age45.png" width="110"/></td>
    <td align="center"><img src="examples/age_family/age55.png" width="110"/></td>
    <td align="center"><img src="examples/age_family/age65.png" width="110"/></td>
    <td align="center"><img src="examples/age_family/age75.png" width="110"/></td>
  </tr>
  <tr>
    <td align="center">25</td><td align="center">35</td><td align="center">45</td>
    <td align="center">55</td><td align="center">65</td><td align="center">75</td>
  </tr>
</table>

Options: `--seed` (starting noise, default 0), `--tstar` (stopping time, default 99),
`--cfg` (age guidance scale, default 1), `--weights` (another fine-tuned checkpoint),
`--out` (output folder).

Of the seven anatomy classes of the released generator, T1 brain, T2 brain, leg CT and knee MR
give a sharp atlas. Chest-abdomen CT and head-neck CT converge to a blurred image and abdomen
MR does not converge across seeds; the paper analyses these as failure cases of populations
that are not coherent.

### Cost

Measured with the default settings, one atlas:

| atlas | GPU | time | peak GPU memory |
|---|---|---|---|
| 3D, 48³ latent (T1/T2 brain) | V100 32 GB | 2.8 min | 18 GB |
| 3D, 48³ latent (T1/T2 brain) | RTX 3090 24 GB | 4.2 min | same; the GPU must be otherwise free |
| 2D chest X-ray | V100 | 35 s | under 1 GB |

The other anatomy classes use larger latents and need more memory.

### Reproducibility

Recovery is seeded and runs cuDNN in deterministic mode, so repeating a command on one machine
gives a bit-identical file. Across GPU models and software versions the result changes
slightly, because the floating-point differences of about 900 denoiser calls accumulate. The
atlases used in the paper were produced before deterministic mode was added, so they are not
reproduced byte for byte either. Compare with a tolerance:

```bash
python scripts/compare.py outputs/t1_brain.nii.gz reference/t1_brain_offtheshelf.nii.gz
```

A recovery on a V100 and one on an RTX 3090 both match the paper's two reference atlases with
correlation 1.0000 and SSIM of at least 0.9997. Set `ATLAS_NONDETERMINISTIC=1` to trade
repeatability for speed.

## Evaluate an atlas as a registration target

`eval/brain_eval.py` reproduces the protocol of Table 1 on IBSR18, Mindboggle101 and ABIDE:
Dice, centrality, displacement and SDlogJ under one ANTs registration per subject. Data
layout, download instructions and expected numbers are in [eval/README.md](eval/README.md).
Atlases recovered with this code give the paper's numbers on IBSR18 and Mindboggle101, for
example Dice 0.733 (released generator) and 0.742 (fine-tuned) on IBSR18.

```bash
pip install -r requirements-eval.txt
python eval/brain_eval.py --template outputs/t1_brain.nii.gz --dataset ibsr18 --data_root DATA
pytest                                 # metric test suite (41 checks) and pipeline tests
```

## Fine-tune the generator on your own T1 cohort

This is the recipe of the paper's fine-tuned model. Scans must be skull-stripped first.

```bash
python recover.py                                                        # atlas that defines the model's grid
python train/preprocess.py --target outputs/t1_brain.nii.gz in.nii.gz prep/subject_prep.nii.gz
python train/encode_latents.py --prep prep --out latents
python train/finetune_age.py --table table.csv --out checkpoints/age_cond   # table.csv: columns latent, age
python recover.py --weights checkpoints/age_cond/ckpt_final.pt --age 50
```

The defaults are the paper's setting: 80,000 steps at batch size 2, about 8 hours on a V100.

## Other populations

`generic/` holds the small pixel- and voxel-space DDPM used for the paper's non-medical
domains, for use on your own data: a `.npy` array of images `(N, H, W, 3)` or volumes
`(N, D, H, W)`.

```bash
python generic/train.py --data faces.npy --out runs/faces          # add --dims 3 for volumes
python generic/recover.py --run runs/faces
```

The 3D shape populations of the paper (ModelNet40 airplane and chair) are rebuilt with
`generic/prepare_modelnet.py`, which needs `pyarrow`:

```bash
huggingface-cli download jxie/modelnet40 --repo-type dataset --local-dir modelnet40
python generic/prepare_modelnet.py --raw modelnet40/data --category airplane --out airplane.npy
python generic/train.py --data airplane.npy --out runs/airplane --dims 3
python generic/recover.py --run runs/airplane
```

`generic/recover.py` writes the atlas and reports how well different seeds agree, next to two controls
(stochastic sampling and deterministic DDIM). The atlas is only as coherent as the population:
objects that vary in pose or framing give a blurred atlas.

## Repository layout

```
recover.py          command-line recovery (3D medical, 2D chest X-ray)
atlas/              recovery pipeline, checkpoint resolution, bundled model code (_vendor/)
eval/               registration benchmark and metrics
train/              preprocessing, latent encoding, fine-tuning
generic/            small DDPM for other populations: training, recovery, controls
tests/              metric test suite and pipeline tests
scripts/compare.py  compare an atlas with a reference volume
scripts/render3d.py rotating surface and orthogonal slices of a 3D atlas
```

## Citation

```bibtex
@inproceedings{shi2027atlases,
  title     = {Atlases Are Already Inside: Recovering Population Templates from Pretrained Diffusion Models},
  author    = {Shi, Jian and Femiani, John and Wonka, Peter},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgement

`atlas/_vendor/ddpm/` and `atlas/_vendor/AutoEncoder/` are a copy of the model code of
[3D-MedDiffusion](https://github.com/ShanghaiTech-IMPACT/3D-MedDiffusion) (arXiv:2412.13059),
with age conditioning added to `BiFlowNet.py`. The posterior-mean iteration in the two
`trajectory.py` files is this work. `atlas/_vendor/ddpm2d/model.py` follows
[denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).
The metric functions in `eval/metrics.py` are ported from
[Learn2Reg](https://github.com/MDL-UzL/L2R) and [VoxelMorph](https://github.com/voxelmorph/voxelmorph).
