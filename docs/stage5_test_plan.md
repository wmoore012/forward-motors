# Stage 5 test plan

**Locked on 2026-11-17, before any Stage 5 model runs.** The commit date on this file is the proof. If we change a rule later, we change it in a new commit and say why in the report.

Forward Motors · Group 10 · Mam Salan Njie and Will Moore

## TL;DR

- **The main question.** Does the final network beat gradient boosting when both get the same tuning budget?
- **It counts as a win only if** the network's error is lower on the same test cars, and the 95% range for the difference stays below $0.
- **The test sales get scored once**, after everything below is settled on the practice sales.
- **If the trees win, we report it.** That's a result too.

## Words used here

| Word | Plain meaning |
|---|---|
| MMR | Manheim's guide price for each car, the benchmark dealers bid with |
| MMR's error | Sale price minus MMR. Our network predicts this, then adds it back to MMR |
| Learn / tune / test sales | Homework, practice exam, final exam. The final is taken once |
| Seed | The random shuffle a training run starts from. A new seed gives a slightly different score |
| Resampling days | Rebuilding the test period 10,000 times from randomly picked sale days, to see how much a result moves by luck |
| Leakage | Information from the test period sneaking into training, like peeking at the answer key |

## 1. Data and split (fixed)

- **Sales:** the 548,202 cleaned sales Stage 4 used, so before and after compare on identical cars.
- **Learn:** through 2015-03-05, 384,673 sales.
- **Tune:** 2015-03-06 to 2015-06-02, 77,205 sales. For Stage 5 models, early stopping and tuning use 2015-03-06 to 2015-05-04. The price ranges are calibrated on 2015-05-05 to 2015-06-02, days no model was fitted or picked on.
- **Test:** 2015-06-03 to 2015-07-21, 86,324 sales on 33 sale days.
- **Disclosed:** Stage 4 already scored these test sales, and Stage 3 counted their unseen body labels. We call this a reused benchmark. No later sales exist to confirm on.

## 2. Changes, in this order

Each change is added on its own and scored on the tune sales before the next one.

1. **Lowercase and trim every text column**, for every model. The Stage 4 numbers ($949 network, $920 trees, $1,083 MMR) stay in a "before" column. *Changed 2026-11-19, before any Stage 5 model run:* we dropped the casing-only rerun of Stage 4. The new spellings only start in the test period, so the fix can't show up on the tune sales, and both final models get it, so the main comparison stays fair.
2. **Rescale MMR's error** using the learn sales' average and spread.
3. **Huber loss,** with its switch point picked on the tune sales.
4. **Equal tuning.** 20 Optuna trials for the network and 20 for the trees, on the tune sales only. The network's search includes 1, 2 or 3 hidden layers.
5. **5 seeds** for each final setting. We report the average and the spread.
6. **Score the test sales once.**

Stretch, after 1 to 6: TabICLv2 with learn sales only as its context, a model with no MMR input, and the 20-sale GRU against a plain 20-sale average. A stretch result never replaces the main comparison.

## 3. What counts as a result

| Comparison | Test | Counts if |
|---|---|---|
| **Main:** final network vs. tuned trees | Per-car error difference on the same test cars. Resample the 33 sale days 10,000 times | 95% range below $0 |
| Final network vs. Stage 4 network, vs. MMR | Same test, with a stricter bar because we test 2 things (Holm correction) | Adjusted range below $0 |
| Big enough to matter? | A bar of $10 a car, set now | Range below −$10 |
| Does error grow with time? | Retrain at a few cutoffs inside learn and tune, and score the month after each | Reported as error by months ahead |

## 4. Leak rules

- Fit every scaler, median, category list and code map on learn sales only.
- Tune and pick settings on tune sales only.
- TabICLv2 gets learn sales as its context, never tune or test rows.
- The daily range update uses only sale days before the day it predicts.
- The 20-sale sequence uses only earlier sale days, never same-day sales or the car's own sale.
- No VIN-history features and no same-day market averages.

## 5. Price ranges

- **Target:** 90% of sale prices inside the range.
- **Set once (CQR)** vs. **adjusted after every sale day (ACI)**, both from the same base model.
- **Report:** share of prices inside, per car and per sale day, and the average width in dollars.

## 6. Review list

- **Flag** the 10% of test cars where our estimate and MMR disagree most. The cutoff is set on the tune sales.
- **Report:** the share of flagged cars that MMR had $1,000+ wrong, and the share of all $1,000+ errors the list caught.
- These are warnings. We make no profit claims.

## 7. Damage detector

- **Training data:** CarDD's official split, 2,816 / 810 / 374 photos.
- **Runs:** COCO-pretrained Mask R-CNN, fine-tuned three ways (backbone frozen, last layers, everything). The best one is run again with and without augmentation (left-right flips, crops, brightness; never upside down).
- **Thresholds** (how sure the detector must be to say "damage") are set on CarDD's 810 validation photos, then locked.
- **VehiDE:** its 2,324 validation photos, after a photo-fingerprint check removes any image also in CarDD. The map from VehiDE's 8 damage types to CarDD's 6 is written down before scoring.
- **GSA listing photos (changed 2026-11-17, before any detector run):** 200 listing photos, 170 from GSA Fleet and 30 from GSA Auctions, 100 labeled by each of us with no overlap, before the detector runs on them. We dropped the plan to both label every photo and report agreement. One clear damage rule, written in the app, does that job, and it doubles the photos we can score. "Can't tell" photos are left out of the score.
- **Damage rule:** a dent or crease, a scrape through the paint, a cracked or broken bumper or trim, broken glass, a broken light, a flat tire, or a missing part. Not dirt, glare, stickers, rock chips, surface rust or tire wear. Every type counts the same. We also report how many of the detector's flags were flat tires only, since auctions often inflate tires before the sale.
- **If there's too little damage to score:** if fewer than 40 of the 200 show damage, we label 100 more GSA listing photos (50 each) before the detector runs on any of them.
- **Changed 2026-11-19, before any detector run: 400 photos, not 200.** Will's first 100 labels had 14 with damage, so 200 photos would likely give about 28, under the 40 we need. A 100-photo top-up would reach 40 only about two times in three. 200 more gets there about 19 times in 20, so we added 200 GSA Fleet photos picked at random from that day's listings (cars, SUVs, pickups and vans, same as before; never picked by how damaged they look). Each of us labels 200, no overlap. The fewer-than-40 check still applies to all 400.
- **Changed 2026-11-22, before any detector run: labeling is closed at 29 damaged photos.** All 400 are labeled: 29 damage, 369 no damage, 2 can't tell. That's under the 40 we set, and the deadline leaves no time for another round. So the GSA result is reported as a proof of concept, not a scored test. We report the detector's catches and misses on all 29 damaged photos and its false alarms on the 369 clean ones, with 95% ranges, and we make no claim about how well it works on GSA photos in general. CarDD and VehiDE stay the scored tests.
- **Main detector number:** the share of damaged photos the detector misses, at a false-alarm rate of 10% on clean photos. Clean photos for picking that threshold are set aside from the ones used to score it.
- Mask AP, the paper's own metric, is reported on CarDD and VehiDE, so we compare to CarDD's 57.0 on the same metric.

## 8. Things we keep as they are

- **Condition codes:** main results use the codes as recorded. Putting them on one 0 to 5 scale is a separate experiment, reported apart.
- **We never claim:** "beats MMR today," profit, "rough cars" before the scale check, "works on U.S. lots," or any dollar value for a dent.

## 9. Addendum, 2026-12-01: Qwen screener, version 2 (written before the run)

Stage 5 is graded. This is a follow-up for the final report, written before any full v2 run. Only a 3-photo speed test (fleet001 to fleet003) has run, and its scores aren't used to choose anything.

- **Why a v2:**
  - **No score.** v1 answered only yes or no, so it can't be held to the 10% false-alarm rate in section 7.
  - **Shrunk photos.** v1 also shrank every photo to 1,024 pixels on its long side, which may hide small damage.
- **What stays the same:** the model (Qwen3.5-9B, fp16, thinking off), the prompt, word for word, and the 398 labeled photos. The job never sees our labels, and nothing is tuned on these photos.
- **What changes:**
  - **Score:** read Qwen's probability of "yes" at the answer, instead of letting it write a reply.
  - **Full:** the whole photo, shrunk to 1,024 pixels, as in v1.
  - **Full + tiles:** the highest score of the full photo and four overlapping quarter tiles, each at up to twice the detail.
- **Main number, the same as the detector's:** damaged photos caught at a 10% false-alarm rate.
  - **Cutoff:** the lowest that flags at most 10% of a random half of the 369 clean photos (seed 42, the same 185 / 184 split as the detector).
  - **Scoring:** on the other 184 clean photos and all 29 damaged ones, with 95% ranges.
- **Main question:** at that rate, does full + tiles catch more of the 29 than full? A paired McNemar test on the 29.
- **Pass gate:** full + tiles catches at least 15 of 29 at the 10% rate, twice the detector's 7.
- **Check:** at a probability of 0.5, "full" should agree with v1's yes or no on most photos. We report the agreement.

## 10. Addendum, 2026-12-01: two detector follow-ups (written before training)

Both run after the Stage 5 presentation. Each uses the chosen recipe exactly: COCO-pretrained Mask R-CNN with the last 3 backbone stages unfrozen, seed 42, 12 epochs, the same SGD schedule, and the best epoch picked on CarDD's 810 validation photos.

- **Planned augmentation (section 7's skipped run):** left-right flips, random crops and brightness changes, as written in `train_detector.py`.
- **Zoom-out (new):** the only change from the chosen recipe is torchvision's `RandomZoomOut`. Half the training photos are placed on a gray canvas 1 to 4 times wider, so the damage covers less of the frame, closer to how it sits in a listing photo. No flips or other changes.
- **Main number:** GSA damaged photos caught at a 10% false-alarm rate. The cutoff is set on the same 185 clean photos as section 7's detector result, then scored on the other 184 clean photos and all 29 damaged ones.
- **Reported for each run:**
  - catches out of 29 *and* false alarms out of 184
  - the photos it gains and loses against the original detector (7 of 29, 14 of 184), with a paired McNemar test
  - CarDD validation mask AP, and CarDD test mask AP scored once
- **Pass gate for zoom-out:** at least 12 of 29 caught at that rate.
- **Scope:** a gain supports this recipe on these 29 photos. Padding changes the damage's size, the framing and the background at once, so it can't say which one mattered. Only a fresh set of listing photos would show whether a gain holds up.
