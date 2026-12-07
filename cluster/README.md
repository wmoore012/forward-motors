# Scripts we ran on the UNC Charlotte GPU cluster

The notebooks read these runs' saved outputs, so they run in minutes without a GPU. Each `job*.sh` is the Slurm job that ran the script beside it.

| Folder | What it ran | Report |
|---|---|---|
| `detector/` | Trained Mask R-CNN on CarDD four ways, scored it on CarDD's test photos and the 400 listings, timed it, rescored the from-scratch run, and drew the outline and listing figures | Damage detector results, Figures 2 to 4 |
| `gsa_screen/` | Qwen3.5-9B's yes or no on each listing photo | Table 10 |
| `qwen_v2/` | Qwen read as a score, on the whole photo and on four zoomed-in tiles | Since our presentation |
| `followup/` | The detector retrained with flips, crops and brightness, and with zoomed-out photos, plus the README's zoom-out picture | Since our presentation |
| `ablation/` | The tree price model with and without the inspector's condition grade | Figure 7 |

The rules for the follow-ups were written into `docs/stage5_test_plan.md` (sections 9 and 10) before they ran.
