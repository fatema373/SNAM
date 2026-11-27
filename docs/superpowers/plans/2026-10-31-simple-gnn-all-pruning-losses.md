# Full simple GNN pruning × loss comparison

User explicitly requested all84 settings:7 existing pruning policies ×3 fixed losses ×1/3/5/10-year graph histories. Continue inline using the existing approved model/protocol; no additional design approval needed.

- Preserve all earlier sources/checkpoints and outputs. New generic runner/report/notebook live separately.
- Original two-layer GCN + GRUCell + symmetric MLP; hidden16,20epochs,Adam lr.01/weight decay.0001,seed42,2threads per fit; no explicit pair features.
- Policies:none,section,division,class,jaccard_025,division_or_unknown,division_or_repeat. Losses:BCE,positive-weight5BCE,focal alpha.25/gamma1.
- Development1991–2019; validation2020–2022; frozen selection by pooled hits100,hits1000,smaller window,policy/loss name; final refit through2022; test2023–2025. All84 settings reported.
- Samples are uniform conditional on each policy, all retained positives plus up to20 negatives per positive; same samples and initial weights across losses. Graphs/profile inputs strictly[Y-W,Y). All known-endpoint positives stay in recall denominators.
- Reuse prior division_or_unknown checkpoints only after input/source, sample and initialization verification; report reuse explicitly. Other fits run in up to3 independent processes,2 CPU threads each; no threaded RNG sharing.
- Loss hyperparameter tuning was done previously on logistic regression, not this GNN. User approved the follow-up conditional validation-only tuning described below; the fixed84 comparison stays separate.

## Work
- [x] Test all-policy populations/sampling, losses and metadata, selection isolation, checkpoint roundtrips.
- [x] Implement new generic runner and full-population evaluation, provenance/reuse guards and frozen selection.
- [x] Run84 settings, audit saved labels/counts/models, report and execute notebook.

## Ledger
- Earlier12-setting experiment remains read-only, including its source hashes.

## Authorized follow-up: validation-only loss tuning

User answered yes to tuning. Hold the pruning/history chosen by the fixed84 validation comparison constant, search4 positive weights1/5/20/50 and9focal settings(alpha .25/.5/.75 × gamma1/2/5), with the same seed/samples/epochs/optimizer. Three grid candidates coincide with fixed controls and are reused only with verified artifacts. Choose the best setting in each loss family by validation hits100,hits1000,name; freeze before finalfit/test. Report plain BCE and fixed losses beside tuned losses. This is conditional tuning, not a joint grid over every pruning/history/hyperparameter. User was informed of this scope before execution.

- [x] Run13 development loss candidates at validation-selected pruning/history; freeze family choices; evaluate selected settings plus plain control.
- [x] Audit tuned outputs, execute notebook and report before/after tuning without selecting on test.

- Four new full-sweep tests and three new tuning tests failed first on missing implementation, then passed. Original58 tests remain intact.
- Independent full-sweep source review: no findings. Full84 validation is nearly complete; no test-dependent choice has been made.

- Full84 run completed859.7 seconds:144 new fits,24 exact reused checkpoints. Validation selected1yr/shared-section/focal (10/300); test selected5/300. Highest observed test count8/300 at1yr/shared-section/weighted5; not used to replace validation choice.
- Full-sweep audit writes the artifact hash sidecar including all reused checkpoint references before tuning starts; this prerequisite was checked during independent review.

- Full sweep audit passed504 metric rows,504000predictions,168checkpointloads/5040score replays, maxabsoluteerror1.43e-6; earlier12-setting metrics reproduced exactly.
- Loss tuning completed82.2 seconds:13development candidates (10new/3reused),3final settings (2new/1reused). Selected weight50 (validation10/300,test7/300) and focalalpha.75gamma1 (validation11/300,test6/300). Fixedweight5test8/300, fixedfocaltest5/300 at the same1yr/section setup.
- Tuning audit passed48 metric rows,48000predictions,16checkpointloads/480score replays, maxabsoluteerror7.15e-7. Only selected family settings and plain BCE were tested in the tuning stage.
- Both notebooks executed all four code cells; full65-test suite passed; charts visually checked; final independent review found no actionable issues.
- No commit/push; all earlier sources/results preserved. README has links to both new notebooks. Source/data hashes stayed unchanged during both runs.
