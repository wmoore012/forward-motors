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
   hold up on photographs taken at a real auction lot?

## Repository layout

```
notebooks/
  stage3_eda.ipynb               The Stage 3 notebook: auction prices (Salan's EDA, expanded)
                                 and CarDD damage images (Will). Runs on any account; data
                                 downloads automatically if it isn't on your Drive.
  stage4_baseline_price_model.ipynb
                                 The Stage 4 notebook: baseline neural network against MMR and
                                 gradient boosting. Needs a GPU runtime; about 70 minutes in Colab.
data/                            Not tracked, except vin_recovery_candidates.csv.gz (VIN-free
                                 lookup results the notebook reloads). See "Getting the data" below.
```

**Run it:** [Open notebooks/stage3_eda.ipynb in Colab](https://colab.research.google.com/github/uncc-dl/Fall-2026-DSBA-6165-Group-10/blob/main/notebooks/stage3_eda.ipynb), then Runtime → Run all.
[Open notebooks/stage4_baseline_price_model.ipynb in Colab](https://colab.research.google.com/github/uncc-dl/Fall-2026-DSBA-6165-Group-10/blob/main/notebooks/stage4_baseline_price_model.ipynb), then Runtime → Change runtime type → GPU, then Runtime → Run all.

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
