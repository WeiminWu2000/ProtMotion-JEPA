# ProtMotion-JEPA | Can a model anticipate a protein opening?

*ProtMotion-JEPA beat three neural baselines on every test path. How much of that gain came from predicting future features?*

Pause the [movie](demo/index.html) at frame 52. After eight frames of adenylate kinase, where would you draw the tip of its flexible lid ten frames later?

We chose this frame before scoring. JEPA misses by **0.5416 Å**. The current-feature control misses by **0.5411 Å**. The control wins this frame.

Now average over the 32 starting points on that same path. The result flips.

## What should the model learn to predict?

In [Genome-JEPA](https://weiminwu2000.github.io/blog/genome-jepa.html), we hid part of a DNA sequence and asked a model to predict a representation of the whole. Here, time supplies the missing information. Training uses a frozen encoder’s description of a future structure. Forecasting uses only the past.

We used 200 simulated openings of *E. coli* adenylate kinase. We aligned each frame on the central core so the lid and a second mobile region, NMP, could move relative to it. We split whole paths into 160 for training, 20 for validation and 20 for testing.

Our first attempt added a future-feature prediction task to a recurrent network. It made coordinate forecasts slightly worse, raising mean error from 0.6834 to 0.6863 Å. The [offline viewer](demo/index.html) preserves this experiment. Select **Reveal simulation** to compare the traces.

![Original experiment. A recurrent network predicts coordinates, with an optional training head for future features.](method.png)

## Change one thing in the comparison

For the follow-up, we gave both models the same starting forecast. A frozen encoder, ESM-IF1, summarizes each of the three regions. We removed the variation in those summaries that the starting forecast already explained. Could the remaining information help correct the coordinates?

Both models used the same eight frames, predictor size and eight calibration coefficients. The control learned to reconstruct the encoder features at the last observed frame. The Joint-Embedding Predictive Architecture (JEPA) model learned to predict them ten frames later. Both converted their predictions into corrections for each region’s overall motion and internal shape.

## Does ProtMotion-JEPA beat the neural baselines?

We scored the same 640 forecasts across 20 paths. Each score measures root mean square deviation (RMSD) across 214 Cα atoms. We averaged within paths, then weighted paths equally. Each neural baseline averages three training seeds.

| Forecast | RMSD (Å) | Error reduction with ProtMotion-JEPA |
| --- | ---: | ---: |
| Transformer | 0.658774 | 13.59% |
| GVP-GNN | 0.646302 | 11.92% |
| EGNN | 0.644231 | 11.64% |
| **ProtMotion-JEPA** | **0.569237** | — |

![ProtMotion-JEPA had lower error than all three neural baselines on every test path.](bridge/baseline_paths.svg)

ProtMotion-JEPA beat all three baselines on **20 of 20 paths** (adjusted *p* < 0.00002 each). The baselines used coordinate histories. Our model also used pretrained ESM-IF1 features.

## How much did JEPA contribute?

The shared starting forecast already reached 0.569661 Å. Reconstructing current features brought it to 0.569627 Å. Predicting future features lowered it to **0.569237 Å**, a further **0.068%**.

![Predicting future features improved 17 paths and worsened three.](bridge/paired_paths.svg)

The matched gain was 0.000390 Å (paired bootstrap 95% interval 0.000257–0.000519 Å). Two-sided paired sign-flip tests gave *p* = 0.00016 for this comparison after Holm adjustment across seven controls.

## What can we conclude?

The matched advantage appeared in all five development folds. We reused the test paths across experiments. Independent replication remains open. The small gain has no established biological significance.

These [DIMS simulations](https://doi.org/10.6084/m9.figshare.7165306.v2) follow a directed opening of one protein. Ten saved frames have no calibrated physical duration. Forecasting the shape along that route tells us little about when the enzyme would open spontaneously.

[Code and methods](README.md) · [Paired results](bridge/axes_test.json) · [Development folds](bridge/axes.json)

Data by Oliver Beckstein, Sean L. Seyler and Avishek Kumar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We aligned the structures and extracted backbone traces.
