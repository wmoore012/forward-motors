# Forward Motors: Auction Value Intelligence

DSBA 6165 AI and Deep Learning | Mam Salan Njie and Will Moore

A pricing tool for wholesale vehicle auctions. MMR is the price guide dealers rely on. It is
accurate on average but can miss badly on an individual car, and at roughly 1% margins a few
hundred dollars of mispricing erases the profit on a unit. We estimate what each vehicle will
sell for, with a likely range, before the bidding starts.

## Research questions

1. **Price.** Can a model given MMR plus the vehicle's details predict where MMR will miss?
2. **Range.** Does a prediction range that updates with new sales stay near 90% coverage, while
   one calibrated once drifts?
3. **Damage.** Does pretraining help a damage detector trained on only 4,000 photos, and does it
   hold up on real auction listing photos?

## Repository layout

```
notebooks/
  stage3_eda.ipynb               The Stage 3 notebook: auction prices (Salan's EDA, expanded)
                                 and CarDD damage images (Will). Runs on any account; data
                                 downloads automatically if it isn't on your Drive.
  stage4_baseline_price_model.ipynb
                                 The Stage 4 notebook: baseline neural network against MMR and
                                 gradient boosting. Needs a GPU runtime; about 70 minutes in Colab.
  stage5_price_model.ipynb       Stage 5, price (Salan): the casing fix, equal tuning for the
                                 network and gradient boosting, and the test sales scored once.
                                 Needs a GPU runtime.
  stage5_damage_detector.ipynb   Stage 5, damage (Will): the 400 GSA listing photos we labeled
                                 and what 29 damaged photos can tell us. Runs without a GPU.
data/                            Not tracked, except vin_recovery_candidates.csv.gz (VIN-free
                                 lookup results the notebook reloads). See "Getting the data" below.
```

## How the stages fit together

**Stage 3 asked where MMR goes wrong.** It's right on average, but more than \$1,000 off on 37% of
cars, and it's worst on cars with low condition codes.

**Stage 4 asked whether a network can fix that.** Given MMR plus the car's details, our network
cut MMR's average error from \$1,083 to \$949 a car on the 86,324 newest sales. Gradient boosting
did a little better, \$920, without any tuning at all. After Stage 4 we found a bug: the file
spells body styles "Sedan" in older sales and "sedan" in newer ones, so 20.3% of the test cars had
a body label the model had never seen.

**Stage 5 asks the two things a dealer needs before bidding.** What will this car really sell
for? With the bug fixed and the same tuning for both models, does our network finally beat the
trees? And is anything wrong with it that the photos show?

- **Price (`stage5_price_model.ipynb`):** no. Tuned gradient boosting misses by \$902 a car,
  our network by \$971 and MMR by \$1,083. A second deep model, a feature transformer, lost too.
  These are against the MMR values recorded in the data, which already move with mileage.
- **Damage (`stage5_damage_detector.ipynb`):** a detector trained on CarDD is scored on CarDD's
  and VehiDE's test photos. We also labeled 400 public GSA auction listing photos before the
  detector saw them, but only 29 show damage, so that part is a first look, not a grade.

## Run it

The class GitHub organization doesn't let Colab open notebooks straight from this repo, so:

1. Download the notebook you want from `notebooks/`.
2. In Colab, choose *File → Upload notebook*.
3. Choose *Runtime → Run all*. For Stage 4, first choose *Runtime → Change runtime type → GPU*.
   It takes about 70 minutes.

Every notebook downloads its own data.

## Getting the data

**Auction prices.** "Vehicle Sales Data" by Syed Anwar Afridi on Kaggle, about 558,000 wholesale
auction sales from 2014 to 2015.
https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data

Download `car_prices.csv` and place it beside the notebook, or in
`/content/drive/MyDrive/forward-motors/`. The notebook checks both before falling back to a Kaggle
download.

**Damage images.** CarDD (Wang, Li and Wu, 2023), 4,000 images with over 9,000 annotated damage
instances. https://cardd-ustc.github.io/

Data files are not committed. They are large, and the Kaggle terms are better served by linking.

## Who does what

**Salan:** auction data cleaning and splitting, MMR and gradient boosting baselines, the
TensorFlow price model, the tabular foundation model, the mispricing-caught replay.

**Will:** standard versus adaptive prediction ranges, CarDD preparation, damage models and the
vision-language check, auction photographs and labeling, the past-sale demo.

Notebook cleanup, the final report and the presentation are shared.
