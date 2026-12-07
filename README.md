# Forward Motors: pricing used cars at auction, and spotting damage in listing photos

Will Moore and Mam Salan Njie · UNC Charlotte, DSBA 6165 AI and Deep Learning · Fall 2026

**[Final report (PDF)](reports/final_report_revised.pdf)** · [as submitted](reports/final_report_as_submitted.pdf) · [test plan](docs/stage5_test_plan.md)

Most dealers at wholesale auctions bid from one guide price, Manheim's MMR. On a single car it's off by **$1,083** on average. CarMax made about **$317** of profit per used car in fiscal 2026, so one bad bid can erase the profit on three.

We asked two questions. Can a model price each car closer than MMR? And can a car's listing photos warn a buyer about damage before they bid?

## Price: tree models beat our neural network, and both beat MMR

![Average pricing error per car: MMR $1,083, our network $971, gradient-boosted trees $902](docs/images/price_error_per_car.png)

- **548,202 real auction sales.** Every test sale happened after everything the models learned from, the way a buyer meets them.
- **A fair fight.** Both models got the same 8 tuning tries. The trees won by $70 a car, and $46 of that came from a tuning window we set too small.
- **Biggest gain on the cars MMR prices worst.** On condition codes 11 to 20, the network removed 28% of MMR's error, about $405 a car.

## Damage: a general AI found more damage than the detector we trained

![Our detector outlined the Nissan Frontier's buckled hood and drew nothing on the Chevrolet Malibu's crushed rear corner](docs/images/listing_caught_vs_missed.png)

We trained a damage detector on 4,000 close-up damage photos. It outlines damage at **51.9 out of 100**, ahead of the 48.4 the dataset's own paper reports for the same model.

![A person's outline of a dent beside the outlines our pretrained and from-scratch models drew](docs/images/outline_example.png)

Left, the dent a person outlined. Middle, our model, which started from one already trained on everyday photos. Right, the same model trained from scratch. On CarDD's test photos, that head start nearly doubled the score, 51.9 against 26.4.

Then we tested it where buyers actually look: **400 government auction listings we labeled ourselves.**

Close-ups don't look like listings. The Frontier's dent fills the frame, so the detector caught it. The Malibu was shot from across the lot, and it drew nothing.

![Damaged listings caught, of 29, when each model may flag 1 clean car in 10](docs/images/damage_caught_of_29.png)

Qwen3.5-9B, a general AI we used as released, caught **18 of 29** damaged cars while flagging 1 clean car in 10. Our detector caught 7.

![A CarDD close-up, the same photo zoomed out onto a gray canvas, and a real GSA listing](docs/images/zoom_out_training.png)

So we retrained it with half its photos zoomed out, to look more like listings. It caught 12 damaged cars instead of 8 when 1 clean car in 5 could be flagged, and 8 instead of 7 at 1 in 10, short of the 12 we set as its passing bar before training. That's a hint worth testing on more listings, not proof.

## The link between the two: the inspector's grade is worth $117 a car

![Removing the inspector's condition grade raises the price model's error by $117 a car, and $357 on condition codes 11 to 20](docs/images/condition_grade_worth.png)

Take the inspector's condition grade away and the price model's error rises **$117 a car**, and $357 on condition codes 11 to 20. A buyer bidding online often has only the photos. A photo screener that stands in for that grade is how the two halves connect. We haven't measured that end to end: no public dataset pairs listing photos with the prices those cars sold for.

## Since our presentation

Every follow-up was written into the [test plan](docs/stage5_test_plan.md) (sections 9 and 10) before it ran.

| Run | Damaged caught, of 29 | Clean flagged, of 184 |
|---|---:|---:|
| Our detector, Stage 5 version | 7 | 14 |
| **Qwen, answer read as a score** | **18** | 16 |
| Qwen score, plus four zoomed-in tiles | 15 | 18 |
| Detector retrained on zoomed-out photos | 8 | 12 |
| Detector with flips, crops and brightness | 6 | 9 |

## What's in here

| Path | What it is |
|---|---|
| [`reports/`](reports) | The final report, revised after submission, and the version we turned in |
| [`notebooks/stage5_price_model.ipynb`](notebooks/stage5_price_model.ipynb) | Price: MMR, gradient boosting, an entity-embedding network and a feature transformer, scored once on the test sales |
| [`notebooks/stage5_damage_detector.ipynb`](notebooks/stage5_damage_detector.ipynb) | Damage: the detector and Qwen on the 400 listings, plus the follow-ups. Runs in about a minute without a GPU |
| [`cluster/`](cluster) | The scripts we ran on UNC Charlotte's GPU cluster: detector training, Qwen screening, the follow-ups and the condition-grade test |
| [`docs/stage5_test_plan.md`](docs/stage5_test_plan.md) | The rules, written before any Stage 5 model ran |
| `notebooks/stage3_eda.ipynb`, `notebooks/stage4_baseline_price_model.ipynb` | The earlier stages |

**Built with** TensorFlow and Keras, scikit-learn, Optuna, PyTorch and torchvision (Mask R-CNN), Hugging Face (Qwen3.5-9B), and Slurm on a shared GPU cluster.

## Run it

1. Download a notebook from `notebooks/` and open it in Colab with *File → Upload notebook*.
2. Choose *Runtime → Run all*. The price notebook needs a GPU runtime. Every notebook downloads its own data.

## Data

- **Auction sales:** [Vehicle Sales Data](https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data) (Afridi, Kaggle), 558,837 sales from 2014 and 2015.
- **Damage photos:** [CarDD](https://cardd-ustc.github.io/) (Wang, Li and Wu, 2023), 4,000 photos with damage outlined by hand.
- **Listing photos:** [GSA Auctions](https://gsaauctions.gov/), where the U.S. government sells its used fleet cars. We labeled 400.

## Who did what

Salan led the price model and Will led the damage detector. Together we built the labeling app, labeled the 400 listing photos, wrote the test plan, and reviewed each other's notebook before every submission. Will ran the detector and Qwen on the GPU cluster, including the runs since our presentation.

`data/vin_recovery_candidates.csv.gz` stays at this path. The Stage 3 notebook loads it from this public repo.
