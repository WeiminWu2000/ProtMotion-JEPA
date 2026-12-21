# ProtMotion-JEPA

[Read the research story](blog.md) · [Explore the original movie](demo/index.html) · [View the paired test plot](bridge/paired_paths.svg)

## How does ProtMotion-JEPA compare with the baselines?

**ProtMotion-JEPA reached 0.569237 Å and beat all three neural baselines on every test path.** Mean Cα RMSD fell by **13.59% versus Transformer, 11.92% versus GVP-GNN and 11.64% versus EGNN**. All models forecast the same 640 windows, using eight observed frames to predict the structure ten frames ahead. The three coordinate-based baselines average three seeds per path. ProtMotion-JEPA also uses a frozen ESM-IF1 encoder.

![Path-level RMSD for ProtMotion-JEPA, Transformer, GVP-GNN and EGNN on the same 20 paths](bridge/baseline_paths.svg)

**How much did the JEPA objective contribute?** Holding model capacity and inputs fixed, predicting future features instead of reconstructing current ones reduced RMSD on 17 of 20 paths. The mean gain was 0.000390 Å (0.068%, paired bootstrap 95% interval 0.000257–0.000519 Å). Most of the advantage over the neural baselines was already present in the shared forecast. These results are exploratory because we reused the test paths during development.

| Forecast | Test RMSD (Å) | RMSD reduction with ProtMotion-JEPA | Paths improved | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Transformer | 0.658774 | 13.591% | 20/20 | 0.0000134 |
| GVP-GNN | 0.646302 | 11.924% | 20/20 | 0.0000134 |
| EGNN | 0.644231 | 11.641% | 20/20 | 0.0000134 |
| Earlier stacked supervised | 0.570437 | 0.210% | 16/20 | 0.000813 |
| Earlier stacked present ESM | 0.570393 | 0.203% | 16/20 | 0.000813 |
| Shared non-JEPA forecast | 0.569661 | 0.074% | 19/20 | 0.0000229 |
| Matched current ESM target | 0.569627 | 0.068% | 17/20 | 0.000160 |
| **ProtMotion-JEPA** | **0.569237** | — | — | — |

Both arms start with the same non-JEPA forecast. They use the mean and change of ESM-IF1 features over eight observed frames, subtract variation explained by the forecast pose, and learn regularized canonical directions for each domain. The training target is the frozen embedding at t for the control and t+10 for JEPA. Four groups of directions predict coordinate corrections, with separate weights for rigid motion and deformation. Each arm fits eight coefficients on validation. Neither needs future inputs at inference. This follow-up uses linear latent prediction and is separate from the original GRU experiment.

In [five development folds](bridge/axes.json), JEPA averaged 0.566639 Å against 0.566874 Å for matched current ESM and 0.566836 Å for the shared forecast. JEPA led both in every fold. The approximate overlap-corrected tests gave Holm-adjusted p = 0.022 and 0.056 respectively. The [validation weights](bridge/axes_weights.json) and [test comparison plan](bridge/axes_evaluation.json) were frozen before replaying this variant. Each path contributes equally across 32 origins. Neural baseline errors average three seeds. The [test results](bridge/axes_test.json) use two-sided exact paired sign flips under sign symmetry with Holm adjustment over seven controls. A separate Holm-adjusted sign test gave p = 0.00773 against matched current ESM. Neither correction covers prior development choices.

Run `./run.sh axes` in this prepared workspace after `./run.sh modes`. Run `.data/bin/python verify_axes.py` to check the saved results without refitting. The test coordinates are in `runs/bridge/axes_test.npz`. The original demo keeps its original paired predictions.

## State-dependent combinations of AdK forecasts

**The earlier stacked model reached 0.570202 Å.** This improves on the previous best JEPA forecast by 0.493% (17 of 20 paths). The same calibration improved both non-JEPA controls. The gap to the strongest one was only 0.000191 Å, with a 95% paired interval from −0.000011 to 0.000380 Å. These results support the combined forecast. They do not establish a substantial gain from predicting future ESM features.

![Whole-path scores and paired differences against the present ESM control](stacking/comparison.png)

| Model | Test RMSD (Å) | Reduction with stacked JEPA | Paths improved | Holm-adjusted p for mean difference |
| --- | ---: | ---: | ---: | ---: |
| Transformer | 0.658774 | 13.445% | 20/20 | 0.0000134 |
| GVP-GNN | 0.646302 | 11.775% | 20/20 | 0.0000134 |
| EGNN | 0.644231 | 11.491% | 20/20 | 0.0000134 |
| Earlier present ESM model | 0.573230 | 0.528% | 18/20 | 0.000126 |
| Regional present ESM | 0.573224 | 0.527% | 18/20 | 0.000092 |
| Stacked supervised | 0.570437 | 0.041% | 12/20 | 0.158 |
| Stacked present ESM | 0.570393 | 0.033% | 15/20 | 0.158 |
| **Stacked JEPA** | **0.570202** | — | — | — |

Each of five first-stage fits excluded a different group of training paths. We learned weights from forecasts for the 159 excluded paths, keeping the alignment reference in every fit. The weights vary by region and by the observed distance between NMP and LID. Each model uses the same past motion features and its own previous predictions. The predictive arm also has access to the heads trained to predict future ESM features. At inference all three models receive only the same eight observed frames. No future coordinates, progress indicators or path IDs enter the predictor.

Each arm selected from the same 73 calibration settings, including unchanged forecasts. Whole-path validation RMSD was 0.569095 Å for JEPA, 0.569293 Å for the present-feature control and 0.569509 Å for the supervised model. Omitting each fold in turn from the calibration fit preserved the ordering on validation. This [stability check](stacking/stability.json) reuses first-stage fits and is not an independent outer evaluation.

The [analysis plan](stacking/plan.json) covers seven comparisons on the same 20 previously examined DIMS paths, each with 32 forecast origins. Transformer, GVP-GNN and EGNN use mean per-path errors across three seeds. Two-sided paired sign-flip tests enumerate all assignments under sign symmetry. The table adjusts those p values with Holm's method. The separately adjusted sign test versus the strongest control gave p = 0.083. The intervals use 10,000 paired whole-path bootstrap draws. Repeated test use and development choices limit confirmation. All results concern a single protein and directed transition.

Run `./run.sh stacking` in this prepared workspace to validate cached first-stage predictions, replay the frozen model and independently check the [full table](stacking/comparison.csv) and [path scores](stacking/test.json). The [selected weights](stacking/model.json) and [validation grid](stacking/calibration_grid.json) are stored separately from local arrays in `runs/stacking/`. The original paired GRU experiment and offline demo remain unchanged.

### Five-fold development check

Run `./run.sh nested` to reproduce the [development scores](nested/results.json). For each outer fold, the inner calibration data came from four fits that excluded both the outer fold and the inner prediction fold. Ten pairwise refits covered all combinations. Earlier regional settings and blend weights stayed fixed, so this check does not independently validate the full model selection process.

The adaptive variant also conditions weights on CORE–LID distance, displacement over the eight frames and the change in NMP–LID distance. Its validation RMSD was 0.568912 Å. Across 159 development paths it averaged 0.567278 Å against 0.567431 Å for present ESM and 0.567700 Å for supervised prediction. It beat present ESM in all five fold means and on 103 paths. The average gain was 0.000153 Å (adjusted p = 0.249). The original stack had a similar gap of 0.000157 Å (adjusted p = 0.249). The [five comparisons](nested/plan.json) use approximate paired t tests with a correction for overlapping training sets and Holm adjustment. The adaptive variant has no test score.

### Predicting residual ESM features

We used each out-of-fold present-feature forecast to estimate how much of the latent representation the predicted pose already explains. We trained a ridge predictor on the remaining history features and decoded its predicted latent residual into a coordinate correction. The present and future targets use the same decoder procedure. A third arm predicts coordinate errors directly. Each arm selected temporal pooling, regularization and correction strength on validation, including a zero correction.

The [validation results](bridge/validation.json) favored the future target (0.568515 Å versus 0.568806 Å for present ESM). The [five development folds](bridge/results.json) reversed the order. Present ESM averaged 0.566836 Å, future ESM 0.566883 Å and direct correction 0.567172 Å. JEPA improved on its previous version on 130/159 paths, yet won only 72/159 against present ESM (Holm-adjusted p = 0.594). The non-JEPA correction improved more than the JEPA correction.

A [follow-up comparison](bridge/paired.json) applied exactly the same present-feature correction to both previous models. JEPA averaged 0.566715 Å against 0.566836 Å, winning 96/159 paths and four of five folds. The 0.021% reduction was small (exploratory corrected fold p = 0.145). This follow-up was motivated by the preceding results and reused the same development paths. Neither variant was evaluated on test. Run `./run.sh bridge` after `./run.sh nested` to replay both comparisons.

### Separating domain motion from deformation

For each forecast correction we projected the displacement in each domain onto translation and infinitesimal rotation. The remainder describes local deformation. We fitted two weights per correction on the 20 validation paths. The refitted control uses nine corrections. JEPA includes five additional corrections from future-feature prediction, so this comparison does not isolate the effect of model capacity.

| Development forecast | Mean RMSD (Å) on 159 paths |
| --- | ---: |
| Refitted non-JEPA | 0.566897 |
| Original present-feature control | 0.566836 |
| Previous paired JEPA | 0.566715 |
| JEPA with separate motion and deformation weights | 0.566677 |

The [planned comparisons](bridge/modes.json) favored JEPA over the refitted control (109 wins, adjusted p = 0.0067). Its improvement over previous JEPA was inconclusive (85 wins, adjusted p = 0.468). The original present-feature control was stronger than the refitted control. In a [post hoc comparison](bridge/strongest_check.json), JEPA beat that stronger control in all five fold means and on 96/159 paths, reducing RMSD by 0.028%. The approximate corrected fold test gave p = 0.044 before adjustment and p = 0.088 after Holm adjustment across these three contrasts. This adjustment does not account for earlier development experiments.

Even choosing one global multiplier after seeing all development errors reduced the previous paired JEPA score by only 0.000013 Å. Fitting separate multipliers for rigid motion and deformation on those same errors reduced it by 0.000024 Å. These are optimistic in-sample diagnostics. They indicate little room for improvement from rescaling the existing correction alone. Run `./run.sh modes` after `./run.sh bridge` to replay the development analysis. No new test evaluation was performed.

## Regional JEPA against the three neural baselines

**Regional JEPA reduced mean test RMSD by 11–13% versus EGNN, GVP-GNN and Transformer. The strongest current non-JEPA control was within 0.033% of JEPA.** The regional model improved validation and five-fold development scores relative to the previous JEPA model. Its test score was 0.000003 Å higher, with 9 wins out of 20 and a paired interval spanning zero. There is no demonstrated improvement over the previous JEPA model on these test paths.

![Regional forecasts and paired differences against the present-feature control](regional/comparison.png)

| Model | Test RMSD (Å) | Reduction with regional JEPA | Paths improved | Holm-adjusted p for the mean |
| --- | ---: | ---: | ---: | ---: |
| Transformer | 0.658774 | 13.015% | 20/20 | 0.0000114 |
| GVP-GNN | 0.646302 | 11.337% | 20/20 | 0.0000114 |
| EGNN | 0.644231 | 11.052% | 20/20 | 0.0000114 |
| Regional supervised | 0.573243 | 0.037% | 13/20 | 0.0393 |
| Previous non-JEPA | 0.573230 | 0.034% | 11/20 | 0.243 |
| Regional present ESM | 0.573224 | 0.033% | 16/20 | 0.00998 |
| **Regional JEPA** | **0.573033** | — | — | — |
| Previous JEPA | 0.573029 | −0.00056% | 9/20 | Outside the six contrasts |

The primary non-JEPA comparator, regional present ESM, had the lowest validation error among the controls. The test difference was 0.000191 Å (95% paired interval 0.000085 to 0.000296 Å). Its adjusted sign-test p was 0.0355. The previous non-JEPA comparison was inconclusive. The large differences against the neural baselines include the effects of the coordinate model and the regional regressions. The extra contribution of future ESM prediction remains small.

### What changed

The predictor takes eight aligned Cα frames and their frozen ESM-IF1 embeddings. The three regional regressions share an adaptive coordinate forecast. Each learns a subspace using local coordinate targets, optionally paired with current or future ESM features. Validation selected recent-frame weighting, a relative weight of 0.35 for features from other regions, a rank cap of 96 and a ridge penalty of 0.3 for both the supervised and future-target regressions. Only training needs future embeddings.

Each arm could retain the previous predictor, use the new regional estimates or combine their corrections. The final JEPA model adds the two predictive corrections to the set available to the present-feature model and retunes the combination weights on validation. This compares complete forecasting pipelines. The extra terms increase the model's capacity. In the [development check](regional/joint_cv.json), using predictive terms in place of the present-feature terms yielded 0.571052 Å, worse than keeping the present features (0.570984 Å). Combining both gave 0.570859 Å and improved 100 of 159 paths relative to the present-feature control. The reference path remained in every fit. The previous JEPA model scored 0.571190 Å.

The [comparison plan](regional/comparison_plan.json) specifies six comparisons against current supervised and present-feature controls, the previous strongest non-JEPA model, Transformer, GVP-GNN and EGNN. The neural scores average per-path RMSD across seeds 17, 42 and 73. All forecasts use the same 640 windows from 20 paths in the original CORE frame. Each path contributes once. The primary paired test enumerates all 1,048,576 sign assignments for the mean difference under sign symmetry. The secondary sign test considers wins only. Each test family uses Holm adjustment across its six contrasts. The intervals are pointwise descriptive 95% percentiles from 10,000 whole-path bootstrap draws. Test reuse across earlier experiments limits inference, and these comparisons cover a single directed transition of one protein.

Run `./run.sh regional` in the prepared workspace to check the cached development fits, refit the locked models, replay validation and verify the test outputs. See the [validation lock](regional/joint_lock.json), [full comparison](regional/comparison.csv) and [per-path results and diagnostics](regional/test.json). Coordinates are stored locally in `runs/regional/predictions.npz`.

## Earlier domain-specific residual forecasts

**In this earlier comparison the future ESM model had the lowest test RMSD, 0.573029 Å.** Its advantage over the strongest non-JEPA model was 0.000201 Å (0.035%). The difference is small, and the same 20 test paths were examined repeatedly. There is no independent confirmation of a substantial JEPA benefit.

![Test scores and paired changes across all 20 paths](readout/comparison.png)

| Model | Validation RMSD (Å) | Development folds (Å) | Test RMSD (Å) |
| --- | ---: | ---: | ---: |
| Previous supervised forecast | 0.573774 | 0.572294 | 0.574882 |
| Local coordinate correction | 0.572800 | 0.571659 | 0.573556 |
| Local future ESM correction | 0.572740 | 0.571488 | 0.573314 |
| Combined supervised corrections | 0.572690 | 0.571372 | 0.573245 |
| Combined with present ESM | 0.572688 | 0.571350 | 0.573230 |
| Combined with future ESM | **0.572518** | **0.571190** | **0.573029** |

The forecast starts from the supervised eight-frame model. It predicts corrections separately for CORE, NMP and LID. A linear map forecasts the residual frozen ESM-IF1 embedding from each region's observed history. A second map translates that prediction into a coordinate correction. Only training uses true future embeddings. Both combined ESM variants can use the same direct and coordinate corrections. The present-target control uses current ESM as its auxiliary target. Each model selected correction strengths on whole-protein validation RMSD. The held-out coordinates were never used for fitting. [Domain diagnostics](readout/domain_cv.json) and [selected weights](readout/blend_lock.json) document the procedure.

The present-target control was strongest on validation. The future model improved all five development fold means and 105 of 159 held-out training paths, then 15 of 20 reused test paths. The test reduction's descriptive 95% interval from 10,000 paired whole-path bootstrap draws was [0.000091, 0.000308] Å. The two-sided sign test gave p = 0.0414, or 0.207 after Holm adjustment across the [five exploratory primary comparisons](readout/rounds.json). A secondary exact sign-flip test of the mean gave p = 0.00264, or 0.0132 after the same adjustment. That test assumes symmetry of the paired differences under the null. The sign test counts wins, while the sign-flip test also uses their magnitude. Neither adjustment accounts for all adaptive development decisions or supplies fresh test data.

Against the previous JEPA model, RMSD fell by 0.34% on average, with all 20 paths improving. The reduction versus the local EGNN was 11.05%. Most of the overall improvement is also available to supervised models. The [full baseline comparison](readout/comparison.csv) aligns results by path. The [diagnostics](readout/diagnostics.json) report LID RMSD of 0.636755 Å and 0.690% of adjacent Cα distances outside 3.4–4.2 Å for the future model.

Run `./run.sh readout` in the prepared workspace. This checks cached development results, refits the locked forecasts, replays the combinations in coordinate space and independently recomputes the [paired scores](readout/test.json). Raw predictions are local in `runs/readout/predictions.npz`. The original paired GRU experiment and the offline demo retain their original models.

## Can predicted ESM features correct the remaining error?

**Development result.** The best future-embedding correction reduced five-fold RMSD by 0.000068 Å (0.012%) against the strongest coordinate correction. It improved 80 of 159 paths and four of five fold means. The whole-path 95% bootstrap interval for error reduction was [−0.000009, 0.000145] Å. The two-sided sign test gave p = 1.00. This small mean improvement was inconsistent across paths. No test predictions were generated for this experiment.

| Correction target | Validation RMSD (Å) | Five-fold RMSD (Å) |
| --- | ---: | ---: |
| No correction | 0.573774 | 0.572294 |
| Direct residual regression | 0.573773 | 0.572289 |
| Current ESM, path excluded from decoder | 0.573707 | 0.572292 |
| Future coordinates, path excluded from decoder | 0.573690 | 0.572231 |
| Future ESM, full decoder | 0.573515 | 0.572173 |
| Future ESM, path excluded from decoder | **0.573375** | **0.572164** |

The base predictor is the supervised temporal model below. After removing the fitted component of the observed features and the training targets, one ridge map predicts a target residual and another translates it into a coordinate correction. For the path-exclusion variant, the decoder omits all 32 windows of the path being corrected. The training fold still supplies the shared preprocessing. The entire held-out fold stays outside every fit. Each decoder deletion was checked against a direct refit for the first path in its training set. All 159 held-out baseline scores matched the prior supervised model within 10⁻⁹ Å.

Run `./run.sh readout` to check the stored development results. See the [initial comparison](readout/cv.json), [path-exclusion settings](readout/deletion_lock.json) and [paired results](readout/deletion_cv.json). Validation selected each correction independently. These are exploratory development comparisons, and the five training folds overlap.

## Temporal pooling and the effect of JEPA

**Giving more weight to recent frames improved both models. The supervised model had the lowest test error.** The two leading models selected identical inputs, rank (256) and ridge penalty. Adding future ESM prediction improved all five development fold means. On the 20 previously examined test paths, it improved 8 paths and increased mean error by 0.000102 Å. The paired 95% bootstrap interval for error reduction was [−0.000258, 0.000054] Å. The two-sided sign test gave p = 0.503.

| Training objective | Validation RMSD (Å) | Test RMSD (Å) |
| --- | ---: | ---: |
| Coordinate supervision | 0.573774 | **0.574882** |
| Coordinates + future ESM | **0.573717** | 0.574983 |
| Coordinates + current ESM | 0.574134 | 0.575036 |
| Coordinates + observed ESM change | 0.574045 | 0.574953 |
| Coordinates + future ESM change | 0.574070 | 0.575040 |

Each objective selected the same exponential weighting from seven alternatives. A frame one step earlier receives 0.65 times the weight of the next frame. The observed change spans the first three frames' mean to the latest frame. The future change spans the latest frame to the training target. Only the training objective uses target embeddings. The forecast still uses eight observed frames to predict t+10.

The [development rule](temporal/design.json) required lower RMSD on every fold and a positive lower bootstrap bound against the validation-selected control. JEPA met that rule, with a mean reduction of 0.000084 Å across 159 paths (94 wins). The development data informed model selection, and the test paths have been viewed repeatedly. Neither comparison establishes an independent benefit. The five validation means were reproduced by solving the full regression directly before test scoring.

Run `./run.sh temporal` to check the cached [validation search](temporal/validation.json) and [development folds](temporal/cv.json), refit the [locked models](temporal/lock.json) and verify the [paired test results](temporal/test.json) against the saved forecasts in `runs/temporal/predictions.npz`.

## Joint prediction of residual motion

**The new JEPA model improved on the previous JEPA model in 19 of 20 test paths. Its advantage over the validation-selected supervised baseline was inconclusive.** Tuned reconstruction had the lowest test error.

![Joint prediction results on the reused test paths](innovation/comparison.png)

| Objective | Validation RMSD (Å) | Five-fold development RMSD (Å) | Test RMSD (Å) |
| --- | ---: | ---: | ---: |
| Direct ESM | 0.575577 | 0.573784 | 0.576714 |
| Coordinate supervision, tuned | 0.573810 | 0.572379 | 0.575182 |
| Coordinate supervision, JEPA rank and penalty | 0.573818 | 0.572379 | 0.575010 |
| Present reconstruction, tuned | 0.573994 | 0.572719 | **0.574907** |
| Present reconstruction, JEPA settings | 0.575928 | 0.574385 | 0.576059 |
| Joint coordinates and future ESM | **0.573764** | **0.572312** | 0.575111 |

The primary comparison used the non-JEPA model with the lowest validation error. Joint JEPA improved 99 of 159 development paths and 12 of 20 test paths against tuned coordinate supervision. Its test reduction was 0.000071 Å (0.012%, 95% whole-path bootstrap interval −0.000070 to 0.000208 Å, two-sided exact sign p = 0.503). At the same rank and penalty, removing the auxiliary loss improved mean test error by 0.000101 Å. Tuned reconstruction beat JEPA on 15 of 20 paths. The test paths have been examined repeatedly. These exploratory results do not establish a reliable benefit from future embedding prediction.

All models use the same eight observed frames and predict t+10. Ridge regression removes the variation explained by the adaptive coordinate features before fitting the ESM projection. The joint model learns a shared subspace for coordinate and frozen ESM targets, normalizing each target's contribution by its total explained variance before weighting. The coordinate head uses a ridge penalty on the input coefficients. Validation selected 256 directions and equal target weights for JEPA, 192 directions for coordinate supervision and 128 directions with a reconstruction weight of 0.03 for the tuned present target. The matched controls hold JEPA settings fixed and either remove the auxiliary objective or switch its target to the present. Held-out forecasts receive only past coordinates and embeddings.

Run `./run.sh innovation` to refit the locked models, check cached folds and independently rescore the predictions. The [validation choices](innovation/selection.json), [lock](innovation/lock.json), [development check](innovation/cv.json) and [paired test results](innovation/test.json) record the comparison. The raw forecasts are in `runs/innovation/predictions.npz`. The [initial latent penalty screen](innovation/grid.json) is a negative development result. The [calibrated](innovation/calibrated.json), [expanded](innovation/wide.json) and [joint](innovation/joint.json) searches used the same grid for both embedding targets.

## Eight-frame linear JEPA

**Tuned reconstruction had the lowest test error.** Eight-frame JEPA improved on the previous JEPA model by 0.001627 Å (0.28%). The future target helped at fixed settings, but the advantage disappeared when the reconstruction model could choose its own settings.

![Paired test comparison](history/comparison.png)

| Forecast | Validation RMSD (Å) | Five-fold development RMSD (Å) | Test RMSD (Å) |
| --- | ---: | ---: | ---: |
| Adaptive coordinates | 0.576332 | 0.574720 | 0.578434 |
| Direct ESM | 0.575539 | 0.573749 | 0.576408 |
| Matched reconstruction | 0.576368 | 0.574309 | 0.577318 |
| Tuned reconstruction | 0.575421 | 0.573573 | **0.576207** |
| Eight-frame linear JEPA | **0.574868** | **0.573053** | 0.576353 |

The primary comparison uses the strongest non-JEPA model on validation. JEPA won 118 of 159 development paths and all five fold means. It won 9 of 20 reused test paths. The test reduction was −0.000146 Å (95% whole-path bootstrap interval −0.000565 to 0.000268 Å, two-sided sign p = 0.824). Against matched reconstruction alone, JEPA won 17 of 20 paths and reduced test RMSD by 0.000966 Å (p = 0.0026). These are exploratory comparisons on one protein. Repeated test use limits inference.

Both targets received the same [projection search](history/validation.json) and [search with direct ESM features](history/stack.json). The future model predicts frozen t+10 ESM-IF1 features from the eight-frame mean plus a quarter of the change from the first three frames' mean to the last frame. The matched control predicts the current embedding with identical rank (128), penalty (0.3) and scale (0.6). Tuned reconstruction used 256 dimensions, the history mean and centered latest frame, plus direct ESM features. All models share the adaptive coordinate forecast below. Each fold refits the entire pipeline on its training paths. The prediction function receives only observed inputs for held-out paths.

Run `./run.sh history` to refit the locked full-data estimators, check cached fold records, independently rescore all 640 forecasts and regenerate the figure. See the [lock](history/lock.json), [validation selection](history/selection.json), [development results](history/cv.json) and [test differences](history/test.json). Predictions are stored locally in `runs/history/predictions.npz`.

## Adaptive temporal forecast

Run `./run.sh advance` to refit the locked models, score the original test paths and verify the saved predictions with NumPy. The [validation grid](advance/validation.json), [configuration lock](advance/lock.json), [five-fold check](advance/cv.json) and [paired test scores](advance/test.json) record this exploratory follow-up. Forecast arrays are local in `runs/advance/predictions.npz`.

The coordinate model learns a different eight-frame filter for each of nine groups of principal directions. The last three observed structures determine the filter weights through their principal component scores. A ridge model then corrects the residual using the mean pose, the latest deviation from that mean, nonlinear functions of the observed state and the eight leading coordinate scores at each frame. Both embedding models add eight standardized ESM-IF1 scores averaged over the history and nonlinear functions of their leading score. They share the same coordinate model, ridge penalty (3,000) and embedding scale (1). Only the rank-eight projection target changes between present reconstruction and future prediction.

| Model | Validation RMSD (Å) | Test RMSD (Å) |
| --- | ---: | ---: |
| Previous Temporal Ridge + Linear JEPA | 0.611895 | 0.608692 |
| Adaptive coordinates | 0.576332 | 0.578434 |
| Adaptive + present reconstruction | 0.576249 | 0.578134 |
| Adaptive + Linear JEPA | 0.575913 | 0.577980 |

The adaptive JEPA model reduced mean test error by 5.05% versus the previous JEPA model, improving all 20 paths. The coordinate model alone explains most of that change. Against matched present reconstruction the gain was 0.000154 Å (0.027%), with 13 of 20 wins. The 95% whole-path bootstrap interval was [−0.000034, 0.000329] Å (10,000 draws, seed 42). The two-sided exact sign test gave p = 0.263. The test comparison does not establish a significant JEPA effect.

In development, the future target improved 130 of 159 held-out training paths and all five fold means, by 0.000345 Å overall. The alignment reference path stayed in every fit. All folds refit normalization, projections, filters and regression. The test paths were previously examined and all paths describe one directed AdK transition. Independent confirmation needs fresh trajectories.

## Benchmark · Temporal Ridge with Linear JEPA

**Run `CUDA_VISIBLE_DEVICES=3 ./run.sh benchmark`** on the shared node, choosing a GPU in your allocation. Cached runs verify the locked models, regenerate the forecasts and recompute the comparison. The main output is [benchmark/scores.csv](benchmark/scores.csv). [Download the vector figure](benchmark/comparison.svg).

![Benchmark results and paired path differences](benchmark/comparison.png)

The original test set was examined in earlier experiments. This exploratory follow-up compares local implementations on the same 20 DIMS paths and 640 windows. All models see eight frames and forecast t+10 in the original CORE reference frame. The scores establish a local ranking. No published leaderboard using exactly this protocol was identified.

| Method | Validation Cα RMSD (Å) | Test Cα RMSD (Å) | Test LID RMSD (Å) |
| --- | ---: | ---: | ---: |
| Transformer | 0.656343 | 0.658774 | 0.736672 |
| GVP-GNN | 0.646657 | 0.646302 | 0.715785 |
| EGNN | 0.644351 | 0.644231 | 0.706574 |
| Coordinate Ridge | 0.632260 | 0.630366 | 0.704273 |
| Temporal Ridge, coordinates only | 0.612249 | 0.609209 | 0.683712 |
| Temporal Ridge + present reconstruction | 0.612210 | 0.609141 | 0.683556 |
| Temporal Ridge + present reconstruction, fixed scale 1 | 0.612370 | 0.609047 | 0.682951 |
| **Temporal Ridge + Linear JEPA** | **0.611895** | **0.608692** | **0.682872** |

### What accounts for the gain?

The largest change came from learning eight shared time coefficients over centered training coordinates, then fitting ridge regression to the remaining error. That step alone reduced RMSD by 0.021157 Å relative to coordinate Ridge. Adding the eight-dimensional predictive codes from the frozen rank-8 map at each observed frame reduced it by another 0.000517 Å. The model never receives the true future embedding at inference.

The primary comparison isolates the embedding target. Both rank-8 maps use the same frozen ESM-IF1 histories and the same temporal predictor. One learns to reconstruct the present and the other predicts the future. Both used the same validation grid for ridge strength and code scale. Validation selected a penalty of 3,000 for both, with scales 0.25 and 1 respectively. Linear JEPA improved 17 of 20 paths by an average of **0.000449 Å** (0.074%). The 95% descriptive interval from resampling whole paths 2,000 times was [0.000250, 0.000683] Å. At identical scale 1 the mean advantage was 0.000355 Å over the strongest non-JEPA test score, with 13 of 20 paths improved. This small numerical effect has no established biological significance. The original joint JEPA loss still underperformed.

As a development check, [five-fold cross-validation](benchmark/cv.json) held out each of 159 training paths once. The reference path always stayed in the fit. Each fold recomputed normalization, both rank-8 maps, time coefficients and regression weights using only its fit paths. Hyperparameters were fixed at the validation choices. Future prediction reduced mean RMSD in each fold and on 128 of 159 paths, from 0.609422 to 0.609046 Å overall. These paths contributed to method development. Independent confirmation requires new trajectories.

### Training and audit

[Neural baselines](forecasters.py) use the aligned coordinate history. The two-layer, four-head Transformer attends over eight frames. The [EGNN](https://proceedings.mlr.press/v139/satorras21a.html) and [GVP-GNN](https://arxiv.org/abs/2009.01411) adaptations each use two message-passing layers, six nearest neighbors per residue in the reference and eight-frame motion vectors. Both graph models passed joint rotation, reflection and translation checks with their reference. The [trainer](train_bench.py) uses seeds 17, 42 and 73, the original batch files, 2,000 updates and minimum per-path validation RMSD. Several neural runs selected epoch 20. Longer training or different configurations could change their ranking. The geometric models and Transformer have different capacities and computational costs.

[Coordinate Ridge](ridge.py) and [Temporal Ridge](temporal_ridge.py) are deterministic. The selected model needs `runs/stats.npz`, `runs/linear_future.pt` and `runs/bench/temporal_future.pt`. Use `temporal_ridge.forecast` with the aligned coordinate and standardized embedding histories. The model consumes the compressed codes directly, replacing the GRU from the earlier experiment. All forecasts are in `runs/bench/predictions.npz`. The [evaluation](benchmark_eval.py) checks checkpoint hashes and validation scores before scoring. [Verification](verify_bench.py) independently solves the ridge systems and checks the targets, scores and intervals.

[Validation lock](benchmark/lock.json) · [All metrics](benchmark/metrics.json) · [Per-path RMSD](benchmark/paths.csv) · [Window scores](benchmark/windows.csv)

## Earlier experiment · Linear JEPA with a GRU

**Use `./run.sh revision` for the earlier GRU comparison.** It reuses the original data split, frozen ESM-IF1 cache, normalization, coordinate head and paired minibatches. It resumes interrupted training by epoch. The viewer preserves the first experiment. The [research story](blog.md) follows it through the matched comparison.

| Method | Validation RMSD (Å) | Reused test RMSD (Å) | Test LID RMSD (Å) |
| --- | ---: | ---: | ---: |
| Original coordinate training | 0.68065 | 0.68341 | 0.76794 |
| Original joint JEPA loss | 0.68256 | 0.68632 | 0.77220 |
| Rank-8 present reconstruction | 0.66791 | 0.67254 | 0.74199 |
| **Rank-8 future prediction** | **0.66573** | **0.67101** | **0.74079** |

### What changed

The original auxiliary task kept improving on its training batch as validation RMSD rose. At the selected checkpoints, its weighted gradient on shared parameters was 1.09–1.33 times the coordinate gradient in norm. Their mean cosine similarity was only 0.025–0.077 across 16 training batches per seed. This suggests weak alignment between the objectives. The measurements do not establish causality. [Diagnostic measurements](revision/diagnostics.json)

Reducing the auxiliary weight to 0.02 brought mean validation error back to 0.68062 Å. Masking half the standardized input features during training improved the coordinate control to 0.67737 Å. Adding a projected future loss gave 0.67744 Å. Four unmasked auxiliary variants were screened for six epochs using the original schedule. The masked and low-rank comparisons ran for all 20 epochs. We chose the predictive method with the lowest mean validation score across seeds, then locked the selected and final checkpoints before rescoring. [All validation scores and selection](revision/selection.json)

The selected method is a two-stage linear predictive embedding model. First, [linear_jepa.py](linear_jepa.py) fits a rank-8 ridge map from centered frozen features at t to centered frozen features at t+10 using 5,120 training windows. The regularizer is 10 times the squared Frobenius norm of the map, with squared error averaged over windows and summed over features. We freeze the map, apply it independently to each observed frame, and rescale its output by the training RMS. The 1,536-dimensional output has rank at most eight. Second, the original GRU learns the displacement with coordinate supervision alone. No future frames are needed at inference. The matched control uses the same algorithm to reconstruct the current features.

### How much came from predicting the future?

Changing to rank-8 reconstruction reduced error by 0.01087 Å relative to the original coordinate baseline. Predicting future embeddings added a smaller **0.00154 Å** improvement over reconstruction. The paired gains were 0.00223, 0.00107 and 0.00131 Å for seeds 17, 42 and 73. The revised model improved on 14 of 20 paths after seed averaging. The descriptive 95% whole-path interval was [0.00015, 0.00279] Å conditional on these runs. The original test results were known before this follow-up. Fresh paths would be required for independent confirmation. These results do not demonstrate a benefit for the original joint auxiliary loss.

[Revised metrics](revision/metrics.json) · [Per-window scores](revision/windows.csv) · [Checkpoint hashes](revision/locked.json) · [Verification](verify_revision.py)

The frozen map is `runs/linear_future.pt`. Use it with `runs/stats.npz` and `runs/revised_linear_future42.best.pt` for seed 42. The paired control uses `linear_control` in both filenames. All seeds and both original arms are in `runs/revised_predictions.npz`. [compare.py](compare.py) shows the inference path. Both low-rank arms used 636,258 trainable downstream parameters. Their three training runs took 151 seconds for future prediction and 157 seconds for reconstruction, excluding map fitting and feature extraction.

## Original experiment

Can a training-only future-feature objective improve a direct forecast of adenylate kinase opening? [Open the offline viewer](demo/index.html) or read the [research note](blog.md). The viewer needs the complete demo directory. Open index.html directly, drag the 3D trace, play the eight observed frames and reveal the simulation. Switching methods preserves the camera and origin. The view starts at path dims0176, frame 52, seed 42.

### Original measured result

Temporal tuning alone scored slightly better in all three pairs. The mean B − C difference was −0.00290 Å. The conditional 95% path interval was [−0.00368, −0.00210] Å.

| Forecast | Cα RMSD (Å) | LID RMSD (Å) | Adjacent distances outside range |
| --- | ---: | ---: | ---: |
| Persistence | 1.1324 | 1.7711 | 0.47% |
| Constant velocity | 1.2973 | 1.4892 | 14.39% |
| B, temporal tuning | 0.6834 | 0.7679 | 0.85% |
| C, temporal tuning + JEPA | 0.6863 | 0.7722 | 0.92% |

| Seed | B − C (Å) | Selected epoch B / C | Training seconds B / C |
| --- | ---: | ---: | ---: |
| 17 | −0.00251 | 4 / 5 | 29.87 / 36.50 |
| 42 | −0.00358 | 3 / 3 | 30.41 / 30.65 |
| 73 | −0.00262 | 3 / 3 | 28.88 / 35.08 |

B trained 636,258 parameters and C trained 1,080,418. All six runs together took 191.38 seconds including validation and checkpoint writes. Extraction took 11,557 seconds after model loading. The full comparison used 5,120 training, 640 validation and 640 test windows. No budget reduction was needed.

## Run locally

From the repository root on the shared node, run

```bash
./run.sh smoke
CUDA_VISIBLE_DEVICES=3 ./run.sh full
```

Choose one available GPU within the allocation. The full command resumes by trajectory and completed training run. Smoke uses the first training path and a disposable four-window fit. On a clean machine both commands need access to the public downloads, uv, curl and a CUDA-capable Linux host. The launcher creates separate Python environments from [data.txt](data.txt) and [model.txt](model.txt). Install Chromium system dependencies if absent or set CHROME to an installed Chromium binary. The checked-in protocol uses JSON syntax, a subset of YAML. Keep the source and protocol together. For a separate replication, use a clean directory without previous runs or caches. Fresh timings and floating-point results can differ.

This run used Python 3.11.13 for data, reporting and Playwright, and Python 3.10.5 with PyTorch 2.7.1+cu118 for extraction and training. The local model environment inherits the genome3 PyTorch installation. PyG 2.6.1 uses native PyTorch aggregation for this encoder. The optional torch-scatter wheel required a newer glibc and was removed. The official checkpoint hash is checked before legacy loading. The unused contact-regression weights are absent. The extraction allocator was capped at 16 GiB on one shared A100 80 GB. The first 64 timed frames took 46.40 seconds after warm-up, with 5.95 GB peak PyTorch allocation. Across three frames the maximum absolute difference between batched and official single-frame residue outputs was 0.00000804. CPU training uses two OpenMP threads. No molecular simulations are run.

## Data and design

[Oliver Beckstein, Sean L. Seyler and Avishek Kumar, AdK transition ensembles, Figshare v2](https://doi.org/10.6084/m9.figshare.7165306.v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DIMS creator Sean L. Seyler. See [Seyler, Kumar, Thorpe and Beckstein, PLOS Computational Biology (2015)](https://doi.org/10.1371/journal.pcbi.1004568) and [MDAnalysisData](https://www.mdanalysis.org/MDAnalysisData/adk_transitions.html). We use only the 200 directed closed-to-open DIMS paths for E. coli AdK. They span 91–107 saved frames. Frame indices have no calibrated physical duration. The common direction can favor simple forecasts. This study cannot establish spontaneous opening, equilibrium kinetics, a direction of time or transfer to other proteins.

1. prepare.py verifies the archive and member hashes, checks finite coordinates and all topology bonds, and audits the 4AKE segment with residues 1–214. All 200 paths were unique and eligible. The seeded whole-path split has 160 training, 20 validation and 20 test paths. Each frame is rigidly aligned on CORE Cα to frame zero of training path dims0153. The proper rotation and translation apply to all atoms before N, Cα and C selection. CORE covers 1–29, 60–121 and 160–214, NMP covers 30–59 and LID covers 122–159.
2. extract.py runs [frozen ESM-IF1](https://github.com/facebookresearch/esm/tree/main/examples/inverse_folding) in evaluation mode without gradients. It stores FP32 domain means for unique history frames and training targets only. The 18,332 cached frames support 32 distinct rounded, evenly spaced origins per path. Each input ends at t and starts at t−7. The only target is t+10. Training statistics use unique history frames, with a standard deviation floor of 1% of the positive median or 0.000001, whichever is larger.
3. fit.py projects features to 128 dimensions and centered Cα coordinates divided by 10 to 32. A 192-unit GRU and layer normalization feed a 256-hidden-unit displacement head. B minimizes coordinate MSE in Å² scaled by 1 Å². C adds 0.2 times MSE for the standardized future representation, predicted as a residual over the present with a separate 256-hidden-unit head. Shared initial tensors and 2,000 batches per seed match exactly. Each draw samples a path uniformly, then an origin uniformly. The additional head costs extra computation. Checkpoints are selected independently by validation mean path RMSD, earliest tie. Test forecasts require a verified lock of all selected and final checkpoints.
4. report.py scores unmodified traces in the saved frame with no further alignment. RMSD is the square root of mean squared Euclidean distance per residue. Origins are averaged within a path, then paths equally. The paired interval uses 2,000 whole-path bootstrap samples after seed averaging. The geometry diagnostic counts adjacent distances outside 3.4–4.2 Å. These are coarse traces without all-atom physical validation.

![Conceptual workflow](method.png)

The method illustration was generated with GPT Image to depict the two training objectives. Protein shapes there are schematic. The demo uses actual aligned traces and the result SVG uses measured values. Its original Canvas renderer rotates 3D coordinates and depth-sorts projected segments without third-party runtime dependencies. See the data license above.

## Evidence

- [Manifest](manifest.json), [protocol](protocol.yaml), [configuration](config.json), [profile](profile.json) and reference.npy capture the data, decisions and coordinate system.
- runs/ contains statistics, batch indices, epoch logs, training diagnostics, selected and final checkpoints, locked.json and predictions.npz. The prediction archive contains path, t, observed history, truth, both baselines and all six trained forecasts. Raw data, model weights and caches stay outside Git.
- [Metrics](metrics.json), [summary CSV](metrics.csv), [path scores](paths.csv), [window scores](windows.csv) and [result plot](demo/results.svg) share the same predictions.
- tests.py checks data and training invariants. verify_demo.py tests offline desktop and mobile Chromium against saved coordinates and errors and captures the [still](demo/still.png) and [silent walkthrough](demo/walkthrough.webm).
