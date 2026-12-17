# Registration benchmark (Table 1, brain MRI)

`brain_eval.py` scores a T1 template as a registration target on a held-out cohort. Every
subject is registered to the template with the same ANTs call
(`antsRegistrationSyNQuick[b]`), and four numbers are reported: Dice, centrality, mean
displacement, and SDlogJ. Their definitions are in the docstring of `brain_eval.py`; the
implementations are in `metrics.py` and are checked by `tests/test_metrics.py`.

```bash
pip install -r requirements-eval.txt
python eval/brain_eval.py --template outputs/t1_brain.nii.gz --dataset ibsr18 --data_root DATA
```

## Data

The cohorts are not redistributed here. Place them under one folder:

```
DATA/
  IBSR_v2.0/IBSR_01/IBSR_01_ana_strip.nii.gz, IBSR_01_segTRI_ana.nii.gz, ...      18 subjects
  Mindboggle101/<site>_volumes/<subject>/t1weighted_brain.nii.gz,
                                         labels.DKT31.manual.nii.gz               80 used
  abide/nii/<id>/brain.nii.gz, aparc+aseg.nii.gz                                  163 subjects
```

- **IBSR18**: https://www.nitrc.org/projects/ibsr (registration required). Skull-stripped
  images and three-tissue labels as distributed.
- **Mindboggle101**: https://mindboggle.info/data.html. The script excludes the OASIS-TRT
  subjects, because OASIS is one of our fine-tuning sources, which leaves 80.
- **ABIDE-I**: `python eval/prepare_abide.py --data_root DATA` downloads the FreeSurfer 5.1
  outputs of the 163 adult typical controls listed in `abide_subjects.txt` from the public
  FCP-INDI bucket and converts them to NIfTI.

## Expected results

Mean of three runs, as in the paper. A single run differs from these in the fourth decimal of
Dice, because ANTs samples its metric at random points.

| template | cohort | Dice | centrality (mm) | \|u\| (mm) | SDlogJ |
|---|---|---|---|---|---|
| Ours (off-the-shelf) | IBSR18 | 0.733 | 1.65 | 2.59 | 0.062 |
| | Mindboggle101 | 0.529 | 1.59 | 2.74 | 0.065 |
| | ABIDE | 0.675 | 1.58 | 2.43 | 0.055 |
| Ours (fine-tuned) | IBSR18 | 0.742 | 1.52 | 2.53 | 0.060 |
| | Mindboggle101 | 0.542 | 1.41 | 2.72 | 0.066 |
| | ABIDE | 0.687 | 1.53 | 2.43 | 0.056 |

These rows were measured on the two reference atlases (`reference/` on our Hugging Face
repository). An atlas recovered on your machine is not bit-identical to them, see the main
README; its scores agree to within the run-to-run spread reported there.

## Metric test suite

```bash
pytest tests/test_metrics.py
```

41 checks: the ported Learn2Reg and VoxelMorph functions have the same syntax tree as the
upstream code at pinned commits and return the same arrays, the Jacobian determinant is correct
on analytic fields, the ANTs frame conversion is correct, and centrality, displacement and the
brain mask behave as defined on edge cases. The upstream comparison needs network access and
the frame checks need `antspyx`; a missing requirement is reported as skipped.
