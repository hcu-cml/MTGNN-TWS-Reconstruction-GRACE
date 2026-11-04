# Reconstructing GRACE Water Storage with Graph Neural Networks

Code, trained models and results for the SIGSPATIAL 2026 paper

**Reconstructing GRACE Terrestrial Water Storage with Spatio-Temporal Graph Neural Networks: An Application to South America**<br>
Lukas Arzoumanidis, Lara Johannsen, Klara Middendorf, Annette Eicker, Youness Dehbi<br>
*34th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, Riverside, CA, USA, 2026*

**[Paper (arXiv)](https://arxiv.org/abs/2606.23833)** · **[Data download (~2.9 GB)](https://cloud.hcu-hamburg.de/nextcloud/s/qFkXj3SaHsMq37R)** · **[Citation](#citation)**

---

## What is this about?

*Terrestrial water storage* (TWS) is all the water held on and below the land surface: in soil, rivers, lakes, snow and groundwater. It shows where droughts and floods build up and how climate change and human water use reshape the water cycle.

The twin-satellite missions **GRACE** and **GRACE-FO** measure changes in TWS directly by sensing tiny changes in Earth's gravity field. They are the only source of such data that is direct and globally consistent. Their record, however, only starts in **2002**, which is too short for many climate questions.

This project extends that record back in time. We train a graph neural network to learn how **daily weather** (precipitation, evaporation, runoff) relates to the **monthly water storage** that GRACE observes. The weather data come from the **ERA5** reanalysis, which goes back to **1940**. Once the model has learned the relationship, we apply it to the decades before GRACE and **reconstruct monthly water storage over South America from 1940 to 2023**.

<p align="center">
  <img src="docs/figures/gap-and-split.png" width="720" alt="Time axis from 1940 to 2023. GRACE observations exist only from 2002 onward and are split into training, validation and test periods. The years 1940 to 2002 are reconstructed.">
</p>
<p align="center"><sub>GRACE observations (teal) only exist from 2002 onward. The model is trained, validated and tested on that period and then used to reconstruct the decades before (grey).</sub></p>

### Key terms

| Term | What it means |
|---|---|
| **TWSA** | TWS *anomaly*: how much the storage differs from its 2004–2009 average. It is not the absolute amount of water. |
| **EWH** | *Equivalent water height*, in metres. A value of −0.2 m means a grid cell lost as much mass as a 20 cm layer of water spread over its area. |
| **GRACE / GRACE-FO** | Two pairs of satellites (2002–2017 and since 2018). Changes in the distance between the two satellites of a pair reveal changes in Earth's gravity, and therefore in water mass. |
| **ERA5** | A *reanalysis* from ECMWF: a weather model run over the past and corrected with historical observations, producing gap-free gridded weather data from 1940 to today. |
| **Teleconnection** | A climate link between regions far apart. El Niño, for example, brings drought to the Amazon and rain to south-eastern South America at the same time. |

---

## How it works

### Grid cells become a graph

South America is divided into 1° × 1° grid cells (about 100 km across). Each of the **1,120 land cells** is a node in a graph.

For every month, the model looks at the **last 30 days** of three ERA5 variables at every node, namely **precipitation (P)**, **evapotranspiration (E)** and **runoff (R)**. From these it predicts **one GRACE storage value per node**.

These three inputs were chosen on purpose. Together with storage, they form the terrestrial water balance:

$$P - E - R = \frac{dS}{dt}$$

In words: rain in, minus evaporation and runoff out, equals the change in stored water.

### A model borrowed from traffic forecasting

The network is **MTGNN** ([Wu et al., 2020](https://doi.org/10.1145/3394486.3403118)), which was originally built to forecast traffic on road-sensor networks. The two problems are more alike than they first seem:

| Traffic forecasting | Water storage reconstruction (this work) |
|---|---|
| Road sensors are the nodes | 1° grid cells are the nodes (1,120) |
| Speed and volume readings | Daily P, E, R values (3 features) |
| Congestion spreads along roads, with delay | Water moves along rivers, and weather links distant regions, with delay |
| Rush hours, weekly cycles | Rainy seasons, yearly cycles |

MTGNN combines two building blocks:

- **Temporal convolutions** find patterns inside the 30-day window at several time scales at once.
- **Graph convolutions** pass information between connected grid cells.

We adapted it in three ways:

1. **Regression instead of forecasting.** The model maps 30 days of weather to one monthly value of a *different* quantity (storage), measured by a different instrument.
2. **A fixed graph instead of a learned one** (see the next section).
3. **Small data.** There are only 183 training months, so the model uses strong regularisation (dropout 0.4, weight decay 0.005) and a moderate size.

### A graph you can read

The original MTGNN learns its graph during training. We replaced it with a **fixed, interpretable graph**, for two reasons. Learned graphs are hard to interpret, and learning the graph together with the model was unstable on this data.

Each connection between two grid cells mixes two kinds of similarity:

- **Climate similarity (60 %).** How strongly the P, E and R time series of two cells are correlated, allowing one to lag behind the other by up to 30 days. This term captures teleconnections.
- **Distance (40 %).** How close two cells are, fading with geodesic distance $d$ as $e^{-d / 3500\,\text{km}}$.

<p align="center">
  <img src="docs/figures/hybrid-graph.png" width="720" alt="World map coloured by connection strength to one node in central South America. Strength is highest near the node and remains notable in distant regions with similar climate.">
</p>
<p align="center"><sub>Connection strength of one node (white circle) to all other land cells. Nearby cells are connected most strongly, but distant regions with a similar climate also receive substantial weight.</sub></p>

---

## Results at a glance

**Agreement with GRACE** over the full record (April 2002 to December 2023), compared cell by cell on the 1° grid:

| Measure | Value |
|---|---|
| Correlation over all grid cells | **0.686** |
| Correlation of the South America average | **0.94** |
| RMSE | 0.133 m EWH |
| MAE | 0.096 m EWH |
| Bias | −0.003 m EWH (practically none) |

> These numbers include the training months. They describe how faithfully the reconstruction reproduces GRACE, not purely how it performs on unseen data.

**What works well**

- The seasonal cycle is followed closely. Agreement is best in the **humid Amazon**, where the seasonal signal is strongest.
- The model reproduces the spatial pattern of the **2015/16 El Niño** and the **2020/21 La Niña**, with the right location and extent but somewhat weaker strength.

<p align="center">
  <img src="docs/figures/enso-events.png" width="820" alt="Four maps of South America. For El Niño 2015/16 and La Niña 2020/21, GRACE observations and MTGNN predictions show similar patterns of dry (red) and wet (blue) anomalies.">
</p>
<p align="center"><sub>Water storage anomalies during El Niño 2015/16 and La Niña 2020/21. Red is drier than usual, blue is wetter. GRACE observations are compared with the MTGNN prediction.</sub></p>

**Comparison with other reconstructions** (South America average, common 1° grid, overlap period 2002–2020):

| Model | Approach | Input variables | Correlation | RMSE [m] |
|---|---|:---:|:---:|:---:|
| **MTGNN (this work)** | Spatio-temporal graph neural network | **3** | 0.941 | 0.029 |
| GRAiCE | (Bi)LSTM per grid cell | 6 | 0.959 | 0.024 |
| GTWS-MLrec | Machine-learning ensemble per pixel | 16 | 0.960 | 0.023 |
| RM-REC | Machine learning + mode decomposition | 25 | 0.958 | 0.024 |

The graph model gets within about 0.02 correlation of the best method while using only roughly half to a tenth of the input variables. Adding a fourth input (2 m air temperature) already raises the grid-cell correlation from 0.686 to **0.713** (experiment `exp201` below).

**Where it struggles:** arid and semi-arid regions with strong human influence, such as groundwater pumping (parts of Bolivia, Paraguay, Argentina and easternmost Brazil). There, correlation drops below 0.5. The other methods are weakest in the same regions, but less severely.

---

## What's in this repository

```
├── preprocess_data.py         Raw ERA5 + GRACE NetCDF  →  one compact .npz file for the region
├── generate_Amatrix.py        Builds the hybrid graph (adjacency matrix)
├── generate_training_data.py  Cuts 30-day input windows; writes train/val/test or inference inputs
├── train.py                   Trains the model
├── inference.py               Runs a trained model over 1940–2023 and writes a NetCDF file
├── evaluation.py              MSE / RMSE / MAE on validation and test data
├── train_logger.py            Training logs, loss plots and a summary table per experiment
├── net/                       The MTGNN model, adapted from Wu et al. (2020)
├── save/                      Trained models and their training logs
├── results/                   Ready-made reconstructions (NetCDF)
└── docs/figures/              Figures used in this README
```

The input data are not stored in the repository because of their size. They are in the [data download](#3-download-the-data).

**Trained experiments in `save/` and `results/`**

| Experiment | Inputs | Notes |
|---|---|---|
| `exp101` | P, E, R | **Main model of the paper** |
| `exp201` | P, E, R + 2 m temperature | Temperature pilot from the paper's "Input Parameter Expansion" section |
| `exp301` | P, E, R | Additional experiment; its numbers are not reported in the paper |

Each run folder (e.g. `save/exp101/run0/`) contains the model weights (`.pth`), the exact settings used (`args.json`), the training log, a loss plot and a training summary. `save/<experiment>/summary.csv` collects the final validation and test metrics of all runs.

---

## Getting started

### 1. Install

You need Python 3 and these packages:

```bash
pip install torch numpy pandas xarray netCDF4 scipy scikit-learn matplotlib tqdm geopy
```

A GPU is recommended for training. Inference also runs on a CPU.

### 2. Only need the reconstruction? It's already here

The reconstructed data are in `results/`, so you don't have to run anything:

| File | Model |
|---|---|
| `results/inference_output_model_exp101_0.nc` | Main model (P, E, R) |
| `results/inference_output_model_exp201_0.nc` | With temperature |
| `results/inference_output_model_exp301_0.nc` | Additional experiment |

Each file contains one variable, `twsa_pred`: water storage anomaly in **metres of equivalent water height**, **monthly from January 1940 to December 2023** (1,008 months), on a **1° grid** covering 8.5° N to 44.5° S and 78.5° W to 38.5° W. Cells outside the 1,120 land nodes are empty (NaN).

> From April 2002 onward the files still contain the model's prediction, not the GRACE observations.

```python
import xarray as xr

ds = xr.open_dataset("results/inference_output_model_exp101_0.nc")

ds.twsa_pred.sel(time="2015-12-01").plot()     # map for one month
ds.twsa_pred.mean(["lat", "lon"]).plot()       # simple South America average, 1940–2023
```

### 3. Download the data

To rerun the model or train it yourself, download the **[data archive (~2.9 GB)](https://cloud.hcu-hamburg.de/nextcloud/s/qFkXj3SaHsMq37R)** and unzip it in the repository's root folder. A `data/` folder will then sit next to `train.py`.

| File in `data/` | What it is |
|---|---|
| `data_1deg_southamerica_land_1940.npz` | Daily ERA5 P, E, R (1940–2023) and monthly GRACE (2002–2023) for the 1,120 land cells |
| `data_1deg_southamerica_land_1940_withTemperature.npz` | The same, plus 2 m temperature |
| `A(60-40-3500)_….pkl` | Ready-made graphs for both variants (60 % climate, 40 % distance, 3,500 km length scale) |
| `train.npz`, `val.npz`, `test.npz` | Prepared training, validation and test samples for the main model |
| `inference_input.npz` | Prepared 30-day input windows for every month from 1940 to 2023 |
| `scaler.pkl`, `target_scaler.pkl` | Normalisation settings that belong to the main model |
| `ITSG-Grace2018_monthly_….nc` | Processed GRACE/GRACE-FO data (target) |
| `leakage_mask.txt` | Mask that removes coastal cells affected by ocean signals |
| `land_ocean.txt` | Land–ocean mask (for reference; not read by the scripts) |

### 4. Run the trained model

```bash
python inference.py --save_path save/exp101/run0/ --run_num 0
```

This reads the model settings from `save/exp101/run0/args.json`, runs the model on every month from 1940 to 2023 and writes `results/inference_output_model_exp101_0.nc`. It overwrites the file that ships with the repository.

### 5. Train the model yourself

The prepared training samples are part of the download, so you can start training right away:

```bash
python train.py --expid 102          # use a new ID so the shipped exp101 is not overwritten
```

The default settings are the ones used in the paper: 40 epochs, Adam optimiser, learning rate 0.001, batch size 64, dropout 0.4, weight decay 0.005, graph convolution depth 4. Run `python train.py --help` to see all options. Add `--device cpu` if you have no GPU.

Training writes its output to `save/exp102/run0/` and also updates `data/scaler.pkl` and `data/target_scaler.pkl`, which `inference.py` needs afterwards. To reconstruct with your new model:

```bash
python inference.py --save_path save/exp102/run0/ --run_num 0
```

<details>
<summary><b>Training the temperature variant</b></summary>

<br>

> These steps overwrite the prepared files in `data/` (`train.npz`, `val.npz`, `test.npz`, `inference_input.npz` and the scaler files). Keep a copy of the original `data/` folder if you want to switch back to the main model later.

```bash
# 1. Prepare samples with four input variables
python generate_training_data.py --mode train \
    --df_filename data/data_1deg_southamerica_land_1940_withTemperature.npz

# 2. Train with four inputs and the matching graph
python train.py --expid 202 --in_dim 4 \
    --orig_data_file data/data_1deg_southamerica_land_1940_withTemperature.npz \
    --adj_data "data/A(60-40-3500)_data_1deg_southamerica_land_1940_withTemperature.pkl"

# 3. Prepare the 1940–2023 inputs and reconstruct
python generate_training_data.py --mode inference \
    --df_filename data/data_1deg_southamerica_land_1940_withTemperature.npz
python inference.py --save_path save/exp202/run0/ --run_num 0
```

The quotes around the graph file name are needed because of the parentheses.

</details>

### 6. Build everything from raw data (optional)

You only need this to change the region, the inputs or the graph. The full pipeline looks like this:

```mermaid
flowchart LR
    raw["Raw data<br/>ERA5 daily P, E, R<br/>GRACE monthly TWSA"] --> pre["preprocess_data.py"]
    pre --> adj["generate_Amatrix.py<br/>(graph)"]
    pre --> gen["generate_training_data.py<br/>(samples)"]
    adj --> train["train.py"]
    gen --> train
    train --> inf["inference.py"]
    inf --> out["NetCDF<br/>1940–2023"]
```

**Step 1: Combine the raw data**

```bash
python preprocess_data.py \
    --era5_P data/era5_P_daily_1940-01-01_2023-12-31.nc \
    --era5_E data/era5_E_daily_1940-01-01_2023-12-31.nc \
    --era5_R data/era5_R_daily_1940-01-01_2023-12-31.nc \
    --grace  data/ITSG-Grace2018_monthly_n96_replaced_C20_deg1_2002-04-01_2023-12-31_noGIA_DDK3_nomean_interpolatedCubic.nc \
    --leakage_mask data/leakage_mask.txt \
    --lat_range 15 -60 --lon_range -85 -30 --coarsen 1 \
    --output_file data/data_1deg_southamerica_land_1940.npz
```

The raw daily ERA5 files are **not** in the download. The script expects one daily NetCDF file per variable, with variables named `P`, `E` and `R` on `lat`/`lon` coordinates. The values must already be in equivalent water height on the same 1° grid as GRACE. For the paper, ERA5 was obtained from [ECMWF](https://www.ecmwf.int/), aggregated from hourly to daily values, regridded to 1° and converted to equivalent water height with a spherical-harmonic expansion up to degree 96. This script handles P, E and R only.

**Step 2: Build the graph**

```bash
python generate_Amatrix.py \
    --input_data data/data_1deg_southamerica_land_1940.npz \
    --output_path "data/A(60-40-3500)_data_1deg_southamerica_land_1940.pkl" \
    --num_features 3 --alpha 0.6 --spatial_sigma 3500 --max_lag 30
```

- `--alpha` is the share of climate similarity (0.6 means 60 % climate and 40 % distance).
- `--spatial_sigma` is the distance length scale in km.
- `--max_lag` is the largest time lag in days for the correlation.
- `--num_features` must match the number of input variables. Its default of 4 is for the temperature variant.

This is the slowest step, because it compares every pair of grid cells. The finished graphs are part of the download.

**Step 3: Create samples**

```bash
python generate_training_data.py --mode train       # train.npz, val.npz, test.npz
python generate_training_data.py --mode inference   # inference_input.npz (1940–2023)
```

Each sample pairs the last 30 days of ERA5 data with the GRACE value of that month. The data are split in time, never at random, so that no information leaks from the future:

| Split | Period |
|---|---|
| Training | April 2002 – June 2017 (183 months) |
| Validation | June 2018 – March 2021 (34 months) |
| Test | April 2021 – December 2022 |

The gap between the two missions (July 2017 – May 2018) is left out.

**Steps 4 and 5:** train and run inference as described [above](#5-train-the-model-yourself).

---

## Limitations

- **The past is assumed to behave like the present.** The reconstruction assumes that the link between weather and water storage learned from 2002–2023 also held back to 1940. ERA5 is also less well constrained by observations in its early decades, and there is no independent data to check the pre-2002 reconstruction directly.
- **Arid regions are harder.** Accuracy is lower where human influence such as groundwater pumping is strong.
- **One region, one split.** The evaluation covers South America and a single split in time.
- **Not yet physics-informed.** The paper proposes adding the water balance $P - E - R = dS/dt$ to the training loss. This is planned future work and is **not** part of this code yet.

---

## Citation

If you use this code or the reconstruction, please cite:

```bibtex
@inproceedings{arzoumanidis2026reconstructing,
  title     = {Reconstructing {GRACE} Terrestrial Water Storage with Spatio-Temporal Graph Neural Networks: An Application to {South America}},
  author    = {Arzoumanidis, Lukas and Johannsen, Lara and Middendorf, Klara and Eicker, Annette and Dehbi, Youness},
  booktitle = {Proceedings of the 34th ACM International Conference on Advances in Geographic Information Systems (SIGSPATIAL '26)},
  year      = {2026},
  location  = {Riverside, CA, USA},
  publisher = {ACM},
  address   = {New York, NY, USA},
  numpages  = {12},
  doi       = {10.1145/3841645.3843352}
}
```

<details>
<summary>arXiv preprint</summary>

```bibtex
@misc{arzoumanidis2026reconstructinggraceterrestrialwater,
  title         = {Reconstructing GRACE Terrestrial Water Storage with Spatio-Temporal Graph Neural Networks: An Application to South America},
  author        = {Lukas Arzoumanidis and Lara Johannsen and Klara Middendorf and Annette Eicker and Youness Dehbi},
  year          = {2026},
  eprint        = {2606.23833},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.23833}
}
```

</details>

---

## Acknowledgements

- The model in `net/` builds on the official [MTGNN implementation](https://github.com/nnzhan/MTGNN) by Wu et al. (KDD 2020): *Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks*.
- GRACE and GRACE-FO gravity field solutions (ITSG-Grace2018, ITSG-Grace_operational) are provided by Graz University of Technology and were processed with GROOPS.
- ERA5 reanalysis data are provided by the European Centre for Medium-Range Weather Forecasts (ECMWF).

**Authors:** [Computational Methods Lab](https://github.com/hcu-cml) and Geodesy and Adjustment Theory, HafenCity University Hamburg, and GFZ Helmholtz Centre for Geosciences, Potsdam.

Questions or problems? Please [open an issue](https://github.com/hcu-cml/MTGNN-TWS-Reconstruction-GRACE/issues) or contact Lukas Arzoumanidis (lukas.arzoumanidis@hcu-hamburg.de).
