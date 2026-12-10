# ArbEPI-python

Highly accelerated 3D-EPI fMRI from arbitrary 2D `(ky, kz)` sampling masks:
Pulseq sequences for GE scanners, and the preprocessing, reconstruction,
motion correction and analysis that turn the raw data into images and
activation maps. A simulator produces raw data with a known truth for all of it.

**Start with a notebook.** {doc}`notebooks` lists one per task, each with a
Settings cell to change to your own case; {doc}`_notebooks/quickstart` runs the
whole pipeline in minutes, without a scanner or a GPU. {doc}`start_here` has
the steps of a real scan in order.

| I want to... | Run | Read |
|---|---|---|
| find what the paper used, and cite it | | {doc}`paper` |
| see everything once | {doc}`_notebooks/quickstart` | {doc}`start_here` |
| design a protocol, check PNS | {doc}`_notebooks/sequence_demo` | {doc}`generate` |
| use my own sampling mask | {doc}`_notebooks/sequence_demo` | {doc}`custom_masks` |
| scan: export, copy, organize the files | | {doc}`session`, {doc}`ge_export`, {doc}`ge` |
| turn raw ScanArchives into reconstruction-ready files | {doc}`_notebooks/preprocess_demo` | {doc}`preprocess` |
| reconstruct images | {doc}`_notebooks/recon_demo` | {doc}`recon` |
| reconstruct my own k-space, add a regularizer | {doc}`_notebooks/recon_custom_demo` | {doc}`recon` |
| get activation maps from a reconstruction | {doc}`_notebooks/analyze_demo` | {doc}`postprocess`, {doc}`analyze` |
| simulate a session | {doc}`_notebooks/quickstart` | {doc}`simulate_fmri` |
| understand how echo trains are ordered | {doc}`_notebooks/sequence_demo` | {doc}`mask2epi` |
| know why a default is what it is | | {doc}`design_sequences` and the other design notes |
| look up a term, function or module | | {doc}`glossary`, {doc}`api/index` |

```{toctree}
:caption: Start
:maxdepth: 1

paper
notebooks
start_here
Overview <overview>
glossary
```

```{toctree}
:caption: Generate sequences
:maxdepth: 1

generate
custom_masks
mask2epi
session
ge_export
ge
```

```{toctree}
:caption: Process data
:maxdepth: 1

preprocess
recon
postprocess
analyze
simulate_fmri
```

```{toctree}
:caption: Design notes
:maxdepth: 1

design_sequences
design_preprocess
design_recon
design_postprocess
design_analysis
```

```{toctree}
:caption: Reference
:maxdepth: 1

background
api/index
```
