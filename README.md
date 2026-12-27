# QRL Lab | Adaptive encoding workbench

**Open QRL-Lab.html in a current desktop browser.** No installation, account, server or network connection is required. Extract the ZIP first. Data and settings are kept in the tab. Export before closing. Use a local browser rather than a document preview.

## Try the experiment

1. The opening example contains a simulated sensor shift. Its classical labels are known. Click **Compare algorithms** and inspect the change relative to frozen amplitude. With default settings the offline V5-E variant gets 143 of 180 test labels correct, versus 129 for frozen amplitude.
2. Choose **Stock control** to test a finite-state policy. Review the state–action coverage and selected actions. All examples are reproducible synthetic illustrations, separate from the paper.
3. Upload a headered CSV, semicolon-delimited file or TSV. Confirm the guessed task and column roles. Expand **Input features** and choose one to four numeric columns. Exclude IDs, labels, action, reward, next-state fields, dates and future information. Convert categorical predictors to numeric columns beforehand.
4. For a transfer experiment concatenate healthy source rows followed by target rows with the same headers. Set the source percentage in Experiment settings. Confirm the boundary after dropping incomplete rows. Leave shuffling off. Use a single random split only for independent, identically distributed prediction data.
5. Select a method and click **Run experiment**. Compare algorithms is an offline benchmark on identical splits. It does not select a winner from the test block. It can take time on large files. The selected method drives the headline and detailed results below the benchmark.
6. **Export results** saves JSON with the column mapping, split sizes, scores, input statistics and predictions or actions, or CSV with scores. Print to PDF uses your system print dialog. Exported JSON can contain sensitive labels and identifiers.

## Input contract

Use UTF-8, unique headers and a decimal point. Up to 10 MB, 100,000 rows, 300 columns. Missing selected fields and nonnumeric predictors are dropped. Invalid or unsupported mappings produce an error. Review the excluded count. A 1,200-row template for each mode is in examples/.

| File | Required columns | What can be concluded |
|---|---|---|
| raw.csv | Numeric observations only, 20+ rows | Representation geometry only. No reward inference. |
| class.csv | Observations and a class label, 100+ rows | Test accuracy. All 2–12 classes must appear in the source. |
| reg.csv | Observations and numeric target, 100+ rows | Test root mean squared error. Lower is better. |
| rl.csv | State ID, action, reward, next state ID and observations, 100+ rows | Offline estimate of continuing discounted policy value. |

The RL demo draws uniformly reset one-step transitions. Use 2–50 discrete states and 2–12 discrete actions. Within each split a state ID must have the same observation vector on each occurrence. Each block needs every state as a current state. A terminal-only ID, noisy measurements per ID, partially observed states and continuous actions need another model. No done flag is consumed. Prepare independent trajectories with block boundaries between trajectories. Do not use shuffled transition rows as evidence of independent deployment performance.

## Choosing an analysis

- Unlabeled telemetry such as raw GPU metrics supports geometry only. If predicting future temperature, define that numeric label and respect chronology. For control, supply actual actions, rewards and subsequent state IDs.
- For labeled tables begin with Encoding comparison or select Fixed encoding to test a single map. Raw ridge provides a classical control. Use classification with logged action labels alone only to study imitation.
- For scale drift, try V5-B or V5-C. For simultaneous changes compare V5-D and V5-E. DSVS + TIA reports separate raw, state and measured-feature probes. A large score gap is a diagnostic, not a causal finding.
- A repeated test set becomes development data. Confirm any preferred method on independent data. A single score provides no confidence interval, causal guarantee, hardware advantage or proof of policy safety.

## Repository

- QRL-Lab.html is the self-contained build. index.html, style.css, app.js and engine.js are the editable sources. Run python pack.py after editing. Alternatively run python -m http.server 8000 --bind 127.0.0.1 and visit http://127.0.0.1:8000/ while developing.
- Run node tests/smoke.cjs with Node 18+ for the dependency-free test suite. See METHODS.md for implementation differences and the API.
- research/bandit and research/v5e_sequential contain the original V5-E Python experiment code and archived CSV results. Their own README files specify the protocols. Run in separate copies since scripts overwrite result files. Install optional packages with python -m pip install -r requirements-research.txt first. From the relevant folder run python experiment.py (bandit) or python sequential.py (sequential), then python summarize.py. They generate their own synthetic environments and do not read your browser uploads. The optional Python dependencies are unpinned. Original checkpoints are not included.
- The website is an independent offline adaptation. Full earlier PPO implementations and environmental controllers were not recovered. Reconstructing online learning curves, physical repair models or genuine PPO updates requires a compatible environment and training code. Do not cite browser output as a reproduction of the original research.
