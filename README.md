# Non-destructive 3D doping imaging of silicon sensors: analysis code

The analysis chain that turns the archived capacitance-voltage measurements into
the doping maps, depletion-voltage maps and anomaly statistics reported in the
accompanying manuscript, *Non-destructive 3D doping imaging of silicon sensors*.

The measurements themselves are in the companion data deposit: [https://doi.org/10.5281/zenodo.22127229](https://doi.org/10.5281/zenodo.22127229)

## Requirements

Python 3.9 or newer with `numpy`, `h5py`, `scipy` and `matplotlib`
(`pip install -r requirements.txt`).

## Layout

    analysis/   the scripts below, run from this directory
    figure/     their output, including figure/anomalies/

## Scripts

| Script | Input | Output |
|---|---|---|
| `DopingAnalysis.py` | one `cv/*.h5` | one `derived/*_doping.npy` |
| `VdepFit.py` | `cv/` | Extended Data Fig. 1 |
| `AverageProfiles.py` | `cv/`, `derived/` | Methods C-V and doping profiles |
| `Reproducibility.py` | two `derived/*_doping.npy` | reproducibility of Sensor 5 |
| `AnomalyCensus.py` | `pulsed/*.npy` | anomaly census, cutout per anomaly |
| `FlatfieldAnalysis.py` | data repository root | Fig. 3 |

Run from `analysis/`, with `$DATA` the root of the data deposit:

    python DopingAnalysis.py $DATA/cv/sensor1_cv.h5 $DATA/derived/sensor1_doping.npy
    python VdepFit.py $DATA/cv
    python AverageProfiles.py $DATA/cv $DATA/derived
    python Reproducibility.py $DATA/derived/sensor5_doping_run{1,2}.npy
    python AnomalyCensus.py $DATA/pulsed/sensor{4,5}_pulsed_signal.npy
    python FlatfieldAnalysis.py $DATA

`DopingAnalysis.py` regenerates `derived/`, which the deposit already contains;
the other scripts read it.  Every script prints the numbers it produces, so the
values quoted in the paper can be checked without opening the figures.

## Licence

Released under the MIT licence (see `LICENSE`).
