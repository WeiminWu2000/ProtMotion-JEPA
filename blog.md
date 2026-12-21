# ProtMotion-JEPA | Can a model anticipate a protein opening?

*Predicting future features improved the forecast on 17 of 20 simulated paths. How much did it help, and what would you see in a single movie?*

Pause the [movie](demo/index.html) at frame 52. After eight frames of adenylate kinase, where would you draw the tip of its flexible lid ten frames later?

We picked this moment before scoring the models. The latest JEPA model misses the simulated backbone by **0.5416 Å**. Its counterpart, trained to reconstruct the present, misses by **0.5411 Å**. The control wins this frame.

Now average over the 32 starting points on that same path. The result flips.

## What should the model learn to predict?

In [Genome-JEPA](https://weiminwu2000.github.io/blog/genome-jepa.html), we hid part of a DNA sequence and asked a model to predict a representation of the whole. Here, time supplies the missing information. During training, we can show the model what a future protein structure looks like to a frozen structure encoder. At forecast time, it sees only the past.

We used 200 simulated openings of *E. coli* adenylate kinase. We aligned each frame on the central core so the lid and a second mobile region, NMP, could move relative to it. We split whole paths into 160 for training, 20 for validation and 20 for testing.

Our first attempt added a future-feature prediction task to a recurrent network. It made coordinate forecasts slightly worse, raising mean error from 0.6834 to 0.6863 Å. The [offline viewer](demo/index.html) preserves this experiment. Play the eight frames, choose a forecast and select **Reveal simulation** to see where it misses.

![Original experiment. A recurrent network predicts coordinates, with an optional training head for future features.](method.png)

## Change one thing in the comparison

For the follow-up, we gave both models the same starting forecast. A frozen encoder, ESM-IF1, summarizes each of the three regions. We removed the variation in those summaries that the starting forecast already explained. Could the remaining information help correct the coordinates?

Both models used the same eight frames, predictor size and eight calibration coefficients. The control learned to reconstruct the encoder features at the last observed frame. The Joint-Embedding Predictive Architecture (JEPA) model learned to predict them ten frames later. Both converted their predictions into corrections for each region’s overall motion and internal shape.

## How much did the target matter?

We measured root mean square deviation (RMSD) across all 214 Cα atoms, averaging within paths and then equally across paths.

| Forecast | Mean error (Å) |
| --- | ---: |
| Transformer | 0.658774 |
| GVP-GNN | 0.646302 |
| EGNN | 0.644231 |
| Shared starting forecast | 0.569661 |
| Reconstruct current features | 0.569627 |
| **Predict future features** | **0.569237** |

![Paired errors on 20 paths. Predicting future features improved 17 paths and worsened three.](bridge/paired_paths.svg)

The full model beat EGNN by 11.64%. Most of that advantage was already present in the starting forecast. Changing the feature target from present to future reduced error by **0.068%**, or 0.000390 Å. The paired 95% bootstrap interval was 0.000257–0.000519 Å. A two-sided sign-flip test gave *p* = 0.00016 after Holm adjustment across seven comparisons.

## What can we conclude?

The advantage appeared in all five development folds. We also examined the same test paths across several experiments, so an independent replication remains open. The small gain has no established biological significance.

These [DIMS simulations](https://doi.org/10.6084/m9.figshare.7165306.v2) follow a directed opening of one protein. Ten saved frames have no calibrated physical duration. Forecasting the shape along that route tells us little about when the enzyme would open spontaneously.

[Code and methods](README.md) · [Paired results](bridge/axes_test.json) · [Development folds](bridge/axes.json)

Data by Oliver Beckstein, Sean L. Seyler and Avishek Kumar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aligned the structures and extracted backbone traces.
