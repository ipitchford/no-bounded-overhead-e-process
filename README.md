# No single e-process serves every confidence level within a bounded number of observations of the optimal test

Anonymous · [Version 0.1.0-candidate](https://doi.org/10.5281/zenodo.24906384)

Can one running measure of evidence keep pace with tests designed separately for each error threshold? In a labeled-coin model with infinitely many positive-frequency groups, the excess mean stopping time of every fixed e-process valid for the full observation history tends to infinity. Under a power-law lower bound on frequencies, the optimal worst-level delay on [L, 2L] has order log L, where the error threshold is exp(−L). Finitely many groups admit bounded delay. The logarithmic rate need not hold at every level. The conclusions rest on written proofs and finite computational checks. This is an unrefereed research candidate.

Read the [paper](paper/paper.pdf) or its [LaTeX source](paper/paper.tex). See the [evidence index](AI_INDEX.md) and [licences](LICENSE.md).

In a fresh extraction, run `shasum -a 256 -c SHA256SUMS`, then `sh code/run_all.sh` and check the hashes again. Python 3 standard library only. The runner overwrites the four text outputs. The release check uses CPython 3.14.7 with optimization. CI compares exact outputs including the printed precision of the simulation. Build the PDF with `tectonic paper/paper.tex`. PDF build metadata may differ.
