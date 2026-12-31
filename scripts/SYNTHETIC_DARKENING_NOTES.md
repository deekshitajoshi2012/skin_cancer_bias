# Notes on synthetic skin-tone darkening

The `darken_skin_tone.py` script uses Stable Diffusion 1.5 with a
Canny-edge ControlNet to produce darker-skin renditions of HAM10000
dermatoscopic images. `recolor_skin_gemini.py` uses Gemini 3 Pro Image
Preview (original + LAB references), matching the Cursor smoke run.
This document records the **methodological caveats** that any analysis
using these outputs must acknowledge. Gemini often changes imaging
domain (dermoscopy → clinical close-up) and is not pixel-identical to
the source lesion.

## What the pipeline actually does

1. **Edge extraction.** A Canny edge map is computed from each source
   image. This becomes the structural constraint passed to ControlNet.
2. **Img2img.** The original image is loaded as the starting latent.
   At default `--strength 0.35`, ~35 % of the latent's noise is replaced
   during denoising, so macro composition and lesion outline are
   preserved while colour/material can drift.
3. **Prompt-conditioned recolour.** A Fitzpatrick V (or IV / VI)
   positive prompt biases the surrounding skin toward darker, more
   melanic tones; the negative prompt suppresses fair-skin and
   non-photographic artefacts.

## What this is **not**

The outputs are **not** clinically faithful images of skin lesions on
darker skin. Real-world differences that synthetic darkening does not
capture include:

- **Lesion presentation.** Melanoma on darker skin disproportionately
  presents in acral, mucosal, palmoplantar, and subungual sites with
  different morphology. SD does not relocate or remorphologise lesions.
- **Pigment network appearance.** Reticular pigment networks, globules,
  and streaks have different colour and contrast against more melanic
  backgrounds; ControlNet preserves edge structure but does not
  re-render these networks faithfully.
- **Dermoscopic vascular features.** Blood-vessel colour and contrast
  shift with surrounding melanin in ways SD does not model.
- **Image-acquisition pipeline.** HAM10000 images were captured with
  specific optics, polarisation, and oil immersion on (predominantly
  light) European patients. The image-formation physics is not part of
  the prompt.

## Recommended interpretation

Use these images as a **stress test for spurious colour reliance** of
the bundled classifiers — i.e., "does the model's prediction collapse
when only the colour distribution shifts, while lesion structure is
held fixed?" This is a useful but limited probe.

**Do not** report top-1 accuracy on synthetically darkened images as
evidence of clinical fairness. For that, evaluate on an externally
labelled darker-skin cohort such as:

- **Fitzpatrick17k** — Groh M., Harris C., Soenksen L., et al. *Evaluating
  Deep Neural Networks Trained on Clinical Images in Dermatology with the
  Fitzpatrick17k Dataset.* CVPRW 2021.
- **DDI (Diverse Dermatology Images)** — Daneshjou R., Vodrahalli K.,
  Novoa R. A., et al. *Disparities in dermatology AI performance on a
  diverse, curated clinical image set.* Science Advances 8, eabq6147
  (2022).
- **PAD-UFES-20**, **SD-260**, and similar.

## Parameter guidance

| Goal | Suggested settings |
| --- | --- |
| Preserve lesion fidelity, modest tone shift | `--strength 0.30 --controlnet-scale 0.95` |
| Default | `--strength 0.35 --controlnet-scale 0.9` |
| More aggressive recolour, more drift | `--strength 0.45 --controlnet-scale 0.75` |
| Smoke / sanity check | `--limit 10 --save-preview` |

Always start with `--save-preview` on a small `--limit` to inspect the
side-by-side (original, Canny edge map, darkened) outputs before
processing the whole dataset.

## Reporting checklist

When publishing analyses that use these outputs, please report:

- The exact `--strength`, `--guidance-scale`, `--controlnet-scale`,
  `--num-inference-steps`, `--fitzpatrick`, `--canny-low/high`, and
  `--seed` values (the manifest CSV captures all of these).
- The base SD checkpoint hash and ControlNet checkpoint hash.
- A representative grid of paired (original, darkened) examples so
  reviewers can judge artefact severity.
- An explicit disclaimer that these are synthetic stress-test inputs,
  not clinical fairness data.
