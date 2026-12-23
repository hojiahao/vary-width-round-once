# Time-calibrated selection of correctly rounded GPU matrix products

This experiment measures how much time a program saves when it can choose a different execution plan for each of its matrix products. The three physical plans use one global width or group rows and columns with bin widths of 8 or 32 bits. All three reconstruct each original binary64 dot product and round once. The two automatic selectors call these same plans. The first uses the frozen mixed-width score. The second predicts the time for packing, modular products, reconstruction and wide accumulation from 845 synthetic stage timings.

[Calibration and compile commands](SELECTOR-PROTOCOL.md) · [Primary study design](PROTOCOL.md) · [Rectangular SVD](svd/PROTOCOL.md) · [Semidefinite relaxation](sdp/PROTOCOL.md)

## Application runs

Use a study directory containing the checkout under `repo` and directories named `build`, `calibration`, and `results`. Compile the GPU library and freeze the synthetic model as described in the calibration protocol. The A100 run used NumPy 2.5.5, SciPy 1.18.1, PySCF 2.15.1, h5py 3.16.0, and threadpoolctl 3.8.0. Keep other timed processes off the GPU.

- For PPE354 and PPE3594, copy the eigen experiment, audit, input manifest, fetch script and outward certificate source into `results/eigen`. Compile the certificate as `outward.so` using `g++ -std=c++17 -O3 -shared -fPIC -frounding-math -fno-fast-math -ffp-contract=off`. The fetch script checks the four input hashes.
- Compile `../mixed-width/linear_certificate.cpp` with the same flags into `build/linear.so`. Place the NIST BCSSTK14 compressed Matrix Market file in `results/bcsstk14.mtx.gz`. Its frozen SHA-256 appears in the structural experiment driver.
- Run `bash repo/runbooks/selector-transfer/known-apps.sh "$PWD"` from the study directory for the two PPE inputs, BCSSTK14 and DF-MP2 water. This writes all timing rounds, including the warm-up, and the corresponding scientific outputs.
- For the SVD case, place the two compressed NIST inputs listed in the SVD protocol under `results/svd/inputs`. Compile `svd/certificate.cpp` with the outward-certificate flags above to `build/svd-certificate.so`. Run `bash repo/runbooks/selector-transfer/svd/run.sh "$PWD" 4`.
- For the SDP case, run `bash repo/runbooks/selector-transfer/sdp/prepare.sh "$PWD"` and `bash repo/runbooks/selector-transfer/sdp/run.sh "$PWD" python3`. Each measurement runs the CSDP solver and validates the objective bounds. The two timed correctly rounded products belong to the verification stage.

## Analysis of paired runs

Run `python3 repo/runbooks/selector-transfer/paired_analysis.py results analysis` from the study directory. For each actual call, a fixed reference plan is selected by its median time in the other six measured rounds. The comparison uses that fixed plan's measured time in the held-out round. The per-call and per-round CSVs include planning, packing, transfers, GPU arithmetic and reconstruction in the selector call time. Program savings also include the common scientific solver and its final verification. All savings in the paired table use reference time minus selector time. Historical and prospective data have separate summaries.

The eight primary inputs and the two additional inputs are archived with the same model and executable. Methane and BCSSTK13 were specified after the primary application families, before measuring those two inputs. The five families each contain two inputs. The [A100 data](results/a100) include every timing row needed to recalculate the paired results. The [primary comparisons](results/a100/analysis/paired-program-savings.csv) and [additional comparisons](results/a100/analysis-extension/paired-program-savings.csv) report the number of winning rounds for each baseline. Run the analysis again with `--extension BCSSTK13 --extension Methane-DFMP2` and a separate output directory for these two inputs.

## Manuscript displays

Run `python3 runbooks/selector-transfer/manuscript_display.py` from the checkout with pdfLaTeX and TikZ installed. It checks for all five policies and all seven paired rounds per input before regenerating the table and vector figure under `build/selector-transfer/`. Use `--paper DIR` to choose another output directory. The table lists all ten inputs. The figure shows every paired round on the two inputs whose products improved in all seven rounds. The small offset between points is for legibility.
