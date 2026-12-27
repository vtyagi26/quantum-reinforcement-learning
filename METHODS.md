# Methods and interpretation

## Computation shared by all modes

The source defaults to the initial 40% of complete rows. Target rows are divided into four blocks with floor rounding, remainder assigned to test. Source statistics standardize numeric features. Zero standard deviations use a divisor of 1. The screen block estimates drift. The feature-shift alert is descriptive and fires when a scale ratio exceeds 1.5 or falls below 0.67, or a standardized mean shift exceeds 0.6 in magnitude.

The simulator uses four qubits, zero padding, real and imaginary amplitude arrays and exact expectations. Reference amplitude normalizes [1,x] on indices 0,1,2,4,8. Angle uses pi*tanh(x). Scaled angle halves rotations. Permuted angle swaps wires 0 and 1, 2 and 3. Hybrid and re-uploading apply a CNOT ring and half rotations after amplitude or angle preparation. IQP uses single and neighboring pair phases. Controlled RY applies a feature-dependent rotation from wire 0 to 1. For fewer than four inputs some maps can coincide.

Two deterministic layers of RY rotations and sequential CNOT rings precede four Pauli-Z expectations. Ridge regression fits an intercept and linear readout with penalty 0.001 times training count, with a tiny intercept regularizer. Raw ridge uses the same learner on standardized inputs. One-hot labels and argmax implement classification. The RL readout imitates greedy actions obtained from 300 value-iteration sweeps on the source model. The browser uses fixed angles throughout. This differs from the original learned quantum circuit and softmax optimization.

For each finite RL block, state-action count frequencies give transitions. Rewards are empirical means. Unsupported actions receive the lowest observed reward and a self-loop. Policy scores are (1–gamma) times the mean solution to (I–gamma P)v=r, gamma=0.95. The initial distribution is uniform. A logged test-model value is an estimate with coverage and model bias. It differs from exact simulator evaluation and the optimal-over-random normalization of the paper.

For geometry, use up to 64 evenly spaced screening rows. Fidelity is squared complex overlap. Rank is inverse ensemble purity, N²/sum_ij Fij. Alignment is Pearson correlation of Euclidean distances and sqrt(1–F), with zero returned for undefined constant distances. Collision rate counts pairs above fidelity 0.99 with standardized input distance above 1. Geometry uses no label. No encoding is proven optimal by this ranking.

## Offline algorithm variants

| Choice | Implemented operation and limitation |
|---|---|
| Fixed / comparison | Source fit per map, select using validation, report the same untouched test block. The comparison explicitly benchmarks maps. |
| Random / periodic | Transfer the unchanged amplitude readout between angle and amplitude at 12-row boundaries. Random draws can repeat. Prediction tasks only, no policy recovery training. |
| PADE | Distill source amplitude scores by ridge fitting on other feature maps. Penalize screening loss of agreement with the original scores. No PPO recovery rollout or KL minimization. |
| DSVS + TIA | Compare raw, amplitude density features and measured features on screening data. A raw-over-state deficit triggers a transform proposal. No online change detector, environment attribution or critic. |
| V2 | Six gradual mean and scale changes, capped at 0.02 mean softmax KL between steps or normalized mean squared score change for regression. |
| V3-DCE | Shortlist based on scale ratios and absolute correlation above 0.55. Compare task skill of source-fitted probes. |
| V4 | Screen all eight source-fitted maps on the specified outcome. Validate the top two. No GPU physics or multitarget predictor. |
| V5 | Temporary readout squared-error gradient step on the screening block. Rank temporary models on validation and discard their updates. This is a trainability proxy, not Virtual PPO. |
| V5-B | Screen partial mean and scale corrections, including scale-only changes. Frozen readout, no subsequent PPO. |
| V5-C | Compare moment and Cholesky covariance alignment against the unmodified source. Assumes a healthy source. No sensor model or persistent context memory. |
| V5-D | Combine transformations with structural maps on the best two screening transforms. No live branch switching. |
| V5-E | Keep the source amplitude readout fixed. Screen scale, location, covariance, sign, pair swaps and products. Validate eight. Evaluate seven alternative maps per top-four transform. Validate top eight structural candidates. |

For gated variants, accept only if both validation and audit gains exceed 0.003 in score units. Structural preference in D/E requires validation gain above 0.005 over the best classical transformation. Regression margins scale with source outcome SD. A failed audit reverts to the frozen source. Comparisons, fixed and scheduled baselines do not have this gate. Prediction curves show successive test subsets, not learning curves. Positive gain always favors the selected method, including reduction in RMSE.

## JavaScript API

From the repository root in Node, with no dependencies:

```js
const lab = require('./engine.js');
const data = lab.parse(require('node:fs').readFileSync('examples/class.csv','utf8'));
const result = lab.run(data, {
  features:[0,1,2,3], roles:{target:4}, task:'class',
  method:'e', share:40, shuffle:false, seed:42
});
console.log(result.scores, result.logs);
```

Columns are zero-based. For rl.csv use task 'rl', features [4,5] and roles {state:0,target:1,reward:2,next:3}. The target role denotes the action. For geometry use task 'raw', roles {} and method 'geom'. Inspect lab.methods and lab.maps for IDs. For method 'fixed' set map to one of the map names.
