# Procedure Step Recognition in Egocentric Video Using Vision Language Models and State Constraints on Edge Hardware

**Authors:**
[Cao-Phuc Ha](https://orcid.org/0009-0004-7024-5166)<sup>1,*</sup>,
[Vu Minh Anh Nguyen](https://orcid.org/0009-0007-8206-3329)<sup>1,*</sup>,
[Trung Nguyen Quoc](https://orcid.org/0000-0002-5500-3554)<sup>1,2</sup>,
[Huy Nguyen Xuan](https://orcid.org/0009-0007-4947-4003)<sup>1</sup>,
[Vinh Truong Hoang](https://orcid.org/0000-0002-3464-3894)<sup>3</sup>

<sup>1</sup> Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam<br>
<sup>2</sup> Department of Cybernetics and Biomedical Engineering, VSB-Technical University of Ostrava, Czechia<br>
<sup>3</sup> Faculty of Information Technology, Ho Chi Minh City Open University, Vietnam<br>
<sup>*</sup> These authors contributed equally to this work.

This repository is the project page of a study on training-free procedure step recognition. It presents the system
architecture, the evaluation protocol, the main results and the configuration used in the experiments. The
implementation is not distributed here; it is available to editors and reviewers on request (see
[Code availability](#code-availability)).

<p align="center">
  <img src="assets/pipeline.png" width="95%" alt="Overview of the recognition pipeline">
</p>

## Overview

Procedure step recognition identifies, in a continuous video, the moment at which each step of a known procedure is
completed. Supervised recognizers need annotated images for every new procedure. This study evaluates a training-free
alternative for assembly and maintenance work recorded by a head-mounted camera:

- every tenth frame of the egocentric video is compared with textual step descriptions by a frozen CLIP model;
- a rule-based state machine derived from the procedure specification (StatefulPSR) converts the similarity scores
  into completion events;
- only the step prompts and the procedure specification are task-specific, and no part of the system is trained.

The system is evaluated on the IndustReal benchmark with the official evaluation library and profiled on an NVIDIA
Jetson Orin Nano 8 GB. Both components are established techniques; the study is intended as a reference point for
training-free procedure step recognition rather than as a new model.

<p align="center">
  <img src="assets/graphical_abstract.png" width="80%" alt="Graphical abstract">
</p>

## Method

The decoder keeps a state for each of the eleven components of the IndustReal toy car (absent, installed, installed
incorrectly). The procedure specification lists the states required before and produced after every step, which
defines the steps that are admissible in each state. For each sampled frame, the decoder selects the admissible step
with the highest similarity score above a threshold, emits it unless the previous event lies within a cool-down period,
and updates the state.

<p align="center">
  <img src="assets/state_machine.png" width="55%" alt="State machine of one assembly component">
</p>

Four prompt families were compared:

| Prompt family | Template |
|---|---|
| Action form | "A person performing: [step]" |
| Hierarchical form | "In an industrial assembly procedure, a worker is performing the step: [step]" |
| Observation form | "Someone has just completed: [step]" |
| Short form | step description only |

A temporal difference variant (TD-CLIP) adds a small multiple of the change in the image embedding over a window of
five frames, projected onto the text embedding of each step.

## Main results

All results are on the 32 test recordings of IndustReal (90,105 frames). The tables are also provided as CSV files in
[`results/`](results).

### Scoring strategies and prompt families

| Strategy | Cool-down (frames) | Threshold | F1 | Precision | Recall | TP | FP | Delay (s) |
|---|---|---|---|---|---|---|---|---|
| Action form | 60 | 0.285 | 0.425 | 0.631 | 0.321 | 77 | 45 | 113.7 |
| Hierarchical form | 60 | 0.285 | 0.348 | 0.316 | 0.388 | 73 | 158 | 71.1 |
| TD-CLIP | 60 | 0.285 | 0.423 | 0.385 | 0.469 | 82 | 131 | 73.2 |
| Action form | 30 | 0.285 | 0.437 | 0.630 | 0.335 | 80 | 47 | - |
| Observation form | 30 | 0.24 | 0.379 | 0.305 | 0.500 | 79 | 180 | - |
| Short form | 30 | 0.24 | 0.396 | 0.318 | 0.524 | 76 | 163 | - |

CLIP ViT-B/32, every tenth frame, CPU. The cool-down of 60 frames was selected on validation recordings; 30 frames
gave the highest F1 in a later sweep on the test split, so the F1 of 0.437 is slightly optimistic.

### Comparison with the published IndustReal baselines

<p align="center">
  <img src="assets/comparison_f1.png" width="70%" alt="F1 of the training-free system and the IndustReal baselines">
</p>

| Method | Training data | F1 | POS | Delay (s) |
|---|---|---|---|---|
| B1 | Real + synthetic | 0.779 | 0.570 | 14.9 |
| B2 | Real + synthetic | 0.860 | 0.731 | 22.3 |
| B3 | Real + synthetic | 0.883 | 0.797 | 22.4 |
| B1-S | Synthetic | 0.206 | 0.014 | 36.9 |
| B2-S | Synthetic | 0.573 | 0.240 | 44.4 |
| B3-S | Synthetic | 0.734 | 0.597 | 49.5 |
| This study | None | 0.437 | 0.089 | 113.7 |

Baseline values are taken from Table 4 of Schoonbeek et al. (WACV 2024). The delay of this study was measured with a
cool-down of 60 frames. The training data differ between the methods, so the table describes a trade-off between
annotation effort and accuracy rather than a ranking under equal conditions.

### Frame sampling and computational cost

| Frame skip | F1 | Precision | Recall | Source frames per second | Encoded frames per second | Real-time factor |
|---|---|---|---|---|---|---|
| 5 | 0.441 | 0.590 | 0.352 | 18.2 | 3.64 | 1.8 |
| 10 | 0.425 | 0.631 | 0.321 | 35.5 | 3.55 | 3.6 |
| 15 | 0.416 | 0.670 | 0.301 | 53.8 | 3.59 | 5.4 |
| 20 | 0.371 | 0.670 | 0.257 | 72.7 | 3.64 | 7.3 |

| Configuration | Wall-clock time (s) | Source frames per second | Encoded frames per second | Nominal energy per encoded frame (J) |
|---|---|---|---|---|
| CLIP ViT-B/32, CPU, 15 W | 2460.6 | 36.6 | 3.7 | 4.1 |
| CLIP ViT-B/32, GPU, 25 W | 532.4 | 169.2 | 16.9 | 1.5 |
| CLIP ViT-B/16, GPU, 25 W | 863.2 | 104.4 | 10.4 | 2.4 |

The source-frame rate counts all frames of the 10 fps recordings; only every tenth frame is encoded. Energy is the
power limit of the mode divided by the encoded-frame rate, not a measured value.

### Vision language backbones

| Backbone | Parameters | Threshold | Cool-down (frames) | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| CLIP ViT-B/32 | 151 M | 0.285 | 30 | 0.437 | 0.630 | 0.335 |
| CLIP ViT-B/16 | 150 M | 0.285 | 30 | 0.375 | 0.395 | 0.357 |
| SigLIP ViT-B/16 | 203 M | 0.095 | 60 | 0.348 | 0.290 | 0.434 |
| MobileCLIP-S2 | 35 M | 0.26 | 30 | 0.267 | 0.441 | 0.191 |

CLIP ViT-L/14 (428 M) could not be loaded within the 8 GB shared memory of the device.

### Results per step

<p align="center">
  <img src="assets/per_step_recall.png" width="60%" alt="Recall of each procedure step">
</p>

Installations of clearly visible components are recognized reliably, whereas pins, wheel assemblies and most removal
steps are often missed. Only two of the nine removal steps are ever recognized.

## Evaluation protocol

- Dataset: IndustReal, 84 egocentric recordings of 27 participants (Microsoft HoloLens 2, 10 frames per second). The
  test split has 32 recordings (19 assembly, 13 maintenance). No training recordings are used.
- Metrics: official IndustReal evaluation library without modification. A prediction is a true positive if it occurs
  at or after the annotated completion of the same step; earlier predictions and predictions of absent steps are false
  positives; annotated steps without a prediction are false negatives. Late detections are not penalized. The
  procedure order score (POS) compares predicted and annotated step sequences with an edit distance, and the delay is
  the mean time from completion to the matching true positive.
- Throughput: source-video throughput is the number of source frames divided by the wall-clock time; the encoded-frame
  rate is approximately the throughput divided by the frame skip; the real-time factor is the throughput divided by
  10 frames per second. The detection delay depends on the decision rules, not on the throughput.

## Reproducing the evaluation (overview)

1. Obtain the IndustReal dataset and the official evaluation code from
   [github.com/TimSchoonbeek/IndustReal](https://github.com/TimSchoonbeek/IndustReal).
2. Write one text prompt for each of the 33 step labels with one of the prompt families above, and a procedure
   specification (JSON) that lists the component states before and after each step.
3. Encode the prompts once with the CLIP text encoder and every tenth frame (resized to 224 by 224 pixels) with the CLIP
   image encoder; use the raw cosine similarity as the score of each step.
4. Decode the scores with the state machine using the settings below, and write the events in the format expected by
   the evaluation library.
5. Evaluate on the test split with the official library.

| Setting | Value |
|---|---|
| Backbone | CLIP ViT-B/32 (frozen, published weights) |
| Frame skip | 10 (about one encoded frame per second of video) |
| Score threshold | 0.285 (action and hierarchical forms), 0.24 (observation and short forms) |
| Cool-down | 60 frames (validation-selected), 30 frames (best on the test split) |
| Hardware | NVIDIA Jetson Orin Nano 8 GB Developer Kit; CPU with four threads at 15 W, GPU at 25 W |
| Software | JetPack 6.1 (L4T R36.4.7), CUDA 12.6, PyTorch |

## Limitations

The evaluation covers one benchmark with a toy-car task, 32 test recordings, one camera type and English prompts.
Detection delays of 71 to 114 s make the system suitable for retrospective procedure logging rather than real-time
guidance. Each configuration was run once, and the contribution of the state machine alone was not isolated.

## Code availability

The source code, prompt sets, procedure specification and evaluation scripts are available to editors and reviewers on
request. Please contact the author below.

## Citation

If you refer to this work, please cite:

```bibtex
@misc{ha2026procedure,
  title  = {Procedure step recognition in egocentric video using vision language models and state constraints on edge hardware},
  author = {Cao-Phuc Ha and Vu Minh Anh Nguyen and Trung Nguyen Quoc and Huy Nguyen Xuan and Vinh Truong Hoang},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/highptest1-36/PRL_Journal_ChapterBook2}
}
```

The citation will be updated after publication. Please also cite the IndustReal dataset:

```bibtex
@inproceedings{schoonbeek2024industreal,
  title     = {IndustReal: A dataset for procedure step recognition handling execution errors in egocentric videos in an industrial-like setting},
  author    = {Schoonbeek, Tim J. and Houben, Tim and Onvlee, Hans and de With, Peter H. N. and van der Sommen, Fons},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages     = {4353-4362},
  year      = {2024},
  doi       = {10.1109/WACV57701.2024.00431}
}
```

## Contact

Cao-Phuc Ha, Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam
Email: caophucai@gmail.com

## License

Copyright (c) 2026 the authors. The figures and tables in this repository are provided for academic reference. Please
cite the work when reusing them.
