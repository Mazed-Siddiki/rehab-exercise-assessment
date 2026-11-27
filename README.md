# Finding wrong rehabilitation exercises in normal video

*Personal project, November to December 2026.*

In physiotherapy, patients do exercises at home. Nobody checks if they do them correctly.
In this project I ask two questions:

1. Can a computer find wrong exercise repetitions using only a normal camera (no markers on the body)?
2. Does it still work for a new person that the computer has never seen?

I also test one simple idea for **personalised assessment**: the computer first sees a few correct
repetitions of the new person.

## Data

I use the **REHAB24-6** dataset (Černek, Sedmidubsky, Budikova, SISAP 2024;
[Zenodo](https://zenodo.org/records/13305826), licence CC BY-NC 4.0).

- 10 healthy adults, 6 exercises, 1,072 repetitions.
- Every repetition has a label: correct or incorrect.
- The people made the mistakes on purpose. A physiotherapist told them what to do.
- I use the video from one camera (camera 17).
- The data is not in this repository. You can download it from Zenodo.

| Exercise | Correct | Incorrect |
|---|---|---|
| Arm abduction | 90 | 88 |
| Arm VW | 94 | 114 |
| Push-ups | 52 | 55 |
| Leg abduction | 120 | 90 |
| Leg lunge | 78 | 96 |
| Squats | 134 | 61 |

## Pipeline

```
video -> MediaPipe Pose -> 33 body points in every frame -> cut into repetitions -> normalise -> 60 x 12 joints x 3
         (step 1)                                            (step 2)
```

In step 2, I make all people comparable:

- I put the hips at the centre.
- I divide by the torso length, so tall and short people have the same size.
- I turn the body so it faces the front.
- For exercises with a left and a right version, I mirror the left version.
- I stretch or shorten every repetition to 60 time steps.

| Step | Script | What it does |
|---|---|---|
| 0 | `scripts/00_inspect_dataset.py` | Checks the download (files, labels, counts) |
| 1 | `scripts/01_extract_pose.py` | Runs MediaPipe Pose on every video (CPU, about 1.6 hours for 65 videos) |
| 2 | `scripts/02_build_repetitions.py` | Cuts, checks, normalises and resizes every repetition |
| 3 | `scripts/03_evaluate.py` | Detection methods, tested on one new person at a time |
| 4 | `scripts/04_personalise.py` | Simple personalisation with kNN |
| 5 | `scripts/05_make_figures.py` | Figures 1 and 2 |
| 6 | `scripts/06_pose_overlay_figure.py` | Figure 0 (pose check on real video frames) |

### Pose detection check

After step 2, all 1,072 of 1,072 repetitions are kept. No frame inside a repetition is missing.
The quality check did not find any jump to another person.

This is important because in many videos **a second person is in the room**. The figure below shows
the skeleton from step 1 on the real video frame. In these examples the skeleton stays on the person
who does the exercise, and the second person (yellow box) is not tracked.

![Pose check on video frames](figures/fig0_pose_overlay.png)

*Orange dots: the 12 joints I use. Yellow box: a second person in the room. Faces are blurred.
I show only frames where the second person is clearly separate from the exerciser.*

### What the movement looks like

![Correct vs incorrect repetitions](figures/fig1_trajectories.png)

*On average, wrong repetitions are different from correct ones (for example, the arm does not go up
as high). But single repetitions overlap a lot.*

## Method

Every method gives every repetition a score. A low score means "looks like the correct repetitions".
A high score means "looks unusual". All methods except the last one learn **only from correct repetitions**.

- **template**: distance to the average correct repetition.
- **kNN**: average distance to the 5 most similar correct repetitions.
- **PCA**: make the repetition smaller (8 numbers) and then build it again. The error of the rebuild is the score.
- **VAE**: the same idea as PCA, but with a small neural network (2,160 to 256 to 64 to 8 and back).
  I train it 3 times and take the average.
- **supervised** (only for comparison): logistic regression. It also sees wrong repetitions of the other people.

**Test on new people:** for each exercise, I train on 8 or 9 people and test on the one person who is left.
I repeat this for every person.

**Score:** AUROC. It is the chance that a random wrong repetition of the test person gets a higher score
than a random correct one. 0.5 means random guessing. 1.0 means perfect.
I fixed all settings before the test. I never changed them to fit the test person.

## Results

### 1. Detection on new people (AUROC, average over persons 1 to 9)

| Exercise | template | kNN | PCA | VAE | supervised* |
|---|---|---|---|---|---|
| Arm abduction | 0.63 | 0.79 | 0.80 | 0.79 | 0.83 |
| Arm VW | 0.66 | 0.66 | 0.67 | 0.65 | 0.80 |
| Push-ups | 0.83 | 0.88 | 0.97 | 0.86 | 0.84 |
| Leg abduction | 0.69 | 0.83 | 0.83 | 0.83 | 0.84 |
| Leg lunge | 0.66 | 0.65 | 0.62 | 0.65 | 0.79 |
| Squats | 0.61 | 0.70 | 0.67 | 0.69 | 0.87 |
| **All** | **0.68** | **0.75** | **0.76** | **0.74** | **0.83** |

\*This method sees examples of mistakes. So it is only a reference, not a fair comparison.

Person 10 has only push-ups (8 repetitions). I report this person separately: all methods get 1.00.

What I learned:

- kNN, PCA and the VAE learn only from correct movements. On new people they reach about **0.75**.
- **The VAE is not better than PCA.** There are only about 80 correct examples per exercise.
  This is not enough for the neural network to learn something extra.
- The results change a lot **from person to person** (about 0.2 up or down). For some people the score is
  below 0.5 (for example squats, persons 5 and 8). Their correct movement looks unusual compared
  to the other people.

### 2. Simple personalisation (kNN)

The method gets 5 correct repetitions of the new person. I test two versions:

- **added**: the 5 repetitions are added to the examples of the other people.
- **only**: the method uses only these 5 repetitions.

I remove these 5 repetitions from the test set. I repeat everything 10 times with a random choice
of the 5 repetitions. I use only person/exercise pairs with at least 7 correct and 2 incorrect
repetitions (40 pairs).

![Personalisation results](figures/fig2_personalisation.png)

| | general | + 5 personal reps | only 5 personal reps |
|---|---|---|---|
| All 40 pairs | 0.71 | **0.80** | 0.79 |
| 12 weak pairs (general < 0.6) | 0.47 | 0.62 | **0.71** |

What I learned:

- 5 correct repetitions of the new person raise the average from **0.71 to 0.80**.
- The biggest help is for the people where the general method failed (from 0.47 to 0.71).
  Example: squats, person 7, from 0.34 to 0.93.
- Adding personal examples to the general ones is the safe choice. Using only personal examples
  helps unusual people most, but it can be worse for typical people (leg abduction: from 0.80 to 0.75).
- Not every case gets better. Arm VW person 5 and lunge person 2 stay near 0.5 to 0.6.
- The push-ups bar uses **only one person**. The other people have too few correct repetitions.
- The general value here (0.71) is lower than in table 1 (0.75). The reason: 5 correct repetitions
  per person are taken out of the test, and 11 pairs are skipped. So please compare numbers only
  inside this table.

### Result files

The numbers above come from these files in `outputs/`:

- `results_step3_v2.csv`: AUROC of every method for every exercise and test person (step 3).
- `results_step4.csv`: AUROC of the personalisation versions for every person and exercise pair (step 4).
- `dataset_cam17_v2.csv`: one row per repetition with its labels and quality checks (step 2).

## Limitations

- The people are healthy adults. They made the mistakes on purpose. They are not real patients.
- The data is small: 8 to 30 test repetitions per person, and 41 to 124 correct training
  repetitions per exercise.
- I use only one camera. MediaPipe's depth value (z) is less exact than x and y.
- MediaPipe gives almost the same body size for everybody (torso 0.44 to 0.54 m).
  So it cannot measure the real body size.

## How to run

```
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put these files in place: `data/REHAB24-6/videos/` (unzipped `videos.zip`),
`data/REHAB24-6/Segmentation.csv`, and `models/pose_landmarker_full.task`
([download](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task)).

```
python scripts/00_inspect_dataset.py --data data/REHAB24-6
python scripts/01_extract_pose.py --videos data/REHAB24-6/videos --model models/pose_landmarker_full.task --out outputs/pose --camera cam17
python scripts/02_build_repetitions.py --pose outputs/pose/cam17 --seg data/REHAB24-6/Segmentation.csv --out outputs/dataset_cam17_v2.npz
python scripts/03_evaluate.py --data outputs/dataset_cam17_v2.npz --out outputs/results_step3_v2.csv
python scripts/04_personalise.py --data outputs/dataset_cam17_v2.npz --out outputs/results_step4.csv
python scripts/05_make_figures.py --data outputs/dataset_cam17_v2.npz --step4 outputs/results_step4.csv --out figures
python scripts/06_pose_overlay_figure.py --videos data/REHAB24-6/videos --pose outputs/pose/cam17 --seg data/REHAB24-6/Segmentation.csv --model models/pose_landmarker_full.task --out figures/fig0_pose_overlay.png
```

Everything runs on a normal laptop CPU. You do not need a GPU.

## Related work

The group that made the dataset also studied personalised evaluation on this kind of data
(Jánošová, Budíková, Sedmidubský, *Personalized Similarity Models for Evaluating Rehabilitation
Exercises from Monocular Videos*, SISAP 2024). My personalisation is a very simple version of the
same general idea (kNN with a few examples of the new person). It is not a new method.

## References

- Černek, A., Sedmidubský, J., Budíková, P. *REHAB24-6: Physical Therapy Dataset for Analyzing Pose
  Estimation Methods.* SISAP 2024, Springer LNCS, pp. 18-33. https://doi.org/10.1007/978-3-031-75823-2_2
  Dataset: https://zenodo.org/records/13305826
- Jánošová, M., Budíková, P., Sedmidubský, J. *Personalized Similarity Models for Evaluating
  Rehabilitation Exercises from Monocular Videos.* SISAP 2024.
- MediaPipe Pose Landmarker (Google): https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
