# Leveraging Heterogeneous Estuarine Monitoring Networks for Salinity Prediction: Potential and Limitations for Transfer Learning

## Overview

This repository contains the code, datasets, and supporting materials used in the study:

**Leveraging Heterogeneous Estuarine Monitoring Networks for Salinity Prediction: Potential and Limitations for Transfer Learning**

The objective of this work is to investigate the potential and limitations of deep learning models for predicting salinity across estuarine monitoring networks. The study evaluates whether information learned from one monitoring station can be transferred to another station, and whether combining observations from multiple stations can improve forecasting performance.

The research focuses on two estuarine systems: Delaware Bay and the Hudson River. Long Short-Term Memory (LSTM) neural networks are used to develop daily salinity forecasting models and evaluate four modeling strategies:

* **Local training:** Models are independently trained using observations from each individual monitoring station.
* **Transfer learning:** A model is initially trained using observations from a source station and subsequently fine-tuned using observations from a target station.
* **Pooled training without station identity:** Observations from multiple stations are combined to train a single model without explicitly identifying the monitoring station.
* **Pooled training with station identity:** Observations from multiple stations are combined, with station identity incorporated as an additional model input using one-hot encoding.

The repository includes data preprocessing workflows, LSTM model implementations, transfer-learning experiments, pooled-model experiments, hyperparameter sensitivity analyses, evaluation scripts, and visualization tools.

---

## Repository Structure

The following shows the general organization of the repository and its main components. 

```text
estuarine-salinity-transfer-learning/

├── preprocessing_scripts/ # Data preparation and feature engineering
│   ├── conductance_to_salinity.py
│   ├── preprocess_uni_bi_multi.py
│   ├── preprocess_multisite.py
│   └── preprocess_multisite_one_hot_encoding.py
│
├── evaluation_scripts/ # Independent station-specific LSTM models
│   ├── run_auto_tuner_multisite.py
│   └── run_auto_tuner_model_variants.py
│
├── transfer_learning/ # Source-to-target transfer learning experiments
│   ├── fine_tune_model.py
│
├── tuner_scripts/ # Pooled models across multiple monitoring stations
│   ├── auto_tuner.py
│   ├── auto_tuner_multisite.py
│   
│
│
├── evaluation_and_visualization/ # Model comparisons and publication figures
│   ├── create_fig2.py
│   ├── create_fig4.py
│   └── create_subplot_transfer_model.py
│
├── data/ # Raw and processed environmental datasets
│   ├── delaware_bay/
│   └── hudson_river/
│
├── requirements.txt
|
├── preprocess_hudson/ # Data preparation and feature engineering
│   ├── hudson_usgs_salinity/
│   ├── preprocess_uni_bi_multi.py
│   ├── query_salinity_data.py
│   └── download_tidal_covariates.py
|
├── finetuning_hudson/ # Data preparation and feature engineering
│   ├── fine_tune_model.py
│
├── tuner_scripts_hudson/ # Data preparation and feature engineering
│   ├── auto_tuner.py
│
│
└── README.md
```

---

## Data Sources

This study uses environmental observations collected from multiple estuarine monitoring networks. The datasets include salinity, meteorological conditions, tidal characteristics, and river discharge measurements.

The research incorporates observations from monitoring stations in Delaware Bay and the Hudson River to investigate the ability of deep learning models to learn relationships across spatially distributed estuarine environments.

### Delaware Bay

The Delaware Bay analysis incorporates observations from the following monitoring stations:

* Penns Landing
* Chester
* Reedy Island
* Murderkill River
* Schuylkill River
* Pennypack
* Fort Mifflin


The environmental variables used in the multivariate modeling framework include:

* Salinity
* Air temperature
* Atmospheric pressure
* Wind speed
* Wind direction
* Water-level range
* Tidal residual
* River discharge

Meteorological observations were obtained from the National Estuarine Research Reserve System (NERRS). Tidal observations were obtained from NOAA tide-gauge data, and river discharge observations were obtained from USGS streamflow records.

Salinity observations were obtained from the relevant monitoring datasets used to construct the station-specific daily time series.

### Hudson River

The Hudson River analysis incorporates observations from the following monitoring stations:

* Poughkeepsie
* Schodack Landing
* Port of Albany
* Pier 84
* Pier 25
* South Dock at West Point
* Water Grant at Yonkers

The Hudson River monitoring network is used to evaluate whether models trained at one location can be transferred to other locations within the same estuarine system.

The environmental variables and preprocessing procedures are selected to support consistent model inputs across the monitoring stations.

### Data Providers

The original datasets used in this research were obtained from the following organizations and monitoring programs:

**United States Geological Survey (USGS)**

USGS observations were used for salinity and river discharge data where applicable.


Meteorological observations were obtained from NERRS monitoring stations.



Tidal and water-level observations were obtained from NOAA tide-gauge records.


---

## Data Availability

The data and model source codes are openly available at The original observational data were obtained from the US Geological Survey, National Oceanic and Atmospheric Administration(NOAA) Tides & Current and NOAA NERRS.

Discharge and Salinity data was obtained from:

https://waterdata.usgs.gov/monitoring-location/USGS-01474500

https://waterdata.usgs.gov/monitoring-location/USGS-01463500

https://waterdata.usgs.gov/monitoring-location/USGS-01484085

https://waterdata.usgs.gov/monitoring-location/USGS-01482800

https://waterdata.usgs.gov/monitoring-location/USGS-01467200

https://waterdata.usgs.gov/monitoring-location/USGS-01477050

https://waterdata.usgs.gov/monitoring-location/USGS-01474703




Users should acknowledge and cite these institutions when reusing these datasets.



---

## Software Requirements

The code was developed using Python and PyTorch.

Install the required packages using:

```bash
pip install -r requirements.txt
```

Major dependencies include:

* Python
* PyTorch
* NumPy
* Pandas
* Scikit-learn
* Matplotlib
* SciPy

The specific package versions used for the final experiments are provided in `requirements.txt`.

---

## Reproducing the Workflow

The following steps describe the general workflow used to prepare the environmental datasets, train the forecasting models, and evaluate their performance.

### Step 1: Prepare Environmental Data

Run the preprocessing scripts to prepare and standardize the environmental observations from the different monitoring networks.

The preprocessing workflow includes:

* Preparing daily salinity observations for each monitoring station.
* Processing meteorological observations.
* Preparing tidal and water-level variables.
* Processing river discharge observations.
* Combining the environmental variables into station-specific datasets.

### Step 2: Generate Model Inputs

Prepare the time-series datasets used for LSTM model development.

The forecasting framework uses:

* **Lookback window:** 30 days
* **Forecast horizon:** 14 days
* **Temporal resolution:** Daily

The multivariate modeling framework incorporates salinity and environmental predictors, including meteorological, tidal, and river discharge variables.

The datasets are separated into training, validation, and testing periods using station-specific temporal splits.

### Step 3: Train Local Models

Train independent LSTM models using observations from each monitoring station.

These models provide the baseline performance against which transfer-learning and pooled-model approaches are evaluated.

### Step 4: Perform Transfer Learning

Transfer-learning experiments evaluate the ability to use a model trained at one monitoring station to improve predictions at another station.

The general workflow consists of:

1. Train an LSTM model using observations from a source station.
2. Transfer the trained model parameters to a target station.
3. Fine-tune the model using the target station's training observations.
4. Evaluate the fine-tuned model using the target station's validation and testing datasets.

The study evaluates source-to-target transfer between monitoring stations in Delaware Bay and the Hudson River.

### Step 5: Train Pooled Models

Pooled-model experiments combine observations from multiple monitoring stations to train a shared forecasting model.

Two approaches are evaluated:

**Pooled Model Without Station Identity**

Observations from multiple stations are combined without providing the model with an explicit station identifier.

**Pooled Model With Station Identity**

A one-hot encoded station identifier is incorporated into the model inputs to allow the model to distinguish between monitoring locations.

These experiments evaluate whether combining observations across a monitoring network can improve forecasting performance.


These experiments help assess model sensitivity and identify configurations suitable for the different modeling strategies.

### Step 6: Evaluation and Visualization

Model performance is evaluated using Root Mean Square Error (RMSE)

Evaluation is conducted across the training, validation, and testing datasets and across the individual forecast horizons.

The evaluation scripts generate performance summaries and figures used to compare:

* Local and transfer-learning models.
* Different source-to-target transfer combinations.
* Pooled models with and without station identity.
* Forecasting performance across individual monitoring stations.
* Transfer-learning degradation relative to local model performance.

Transfer-learning degradation is calculated as:

((Finetuned RMSE) - (Local model RMSE))/ (Local RMSE)    * 100

Negative values indicate that transfer learning improves performance relative to the local model, whereas positive values indicate a degradation in performance.

---

## Repository Outputs

Running the modeling and evaluation workflows produces:

* Preprocessed environmental datasets.
* Station-specific forecasting datasets.
* Trained LSTM model files.
* Fine-tuned transfer-learning model files.
* Pooled-model outputs.
* Salinity forecast predictions.
* RMSE evaluation metrics.
* Transfer-learning performance comparisons.
* Publication figures and visualizations.

---

## Citation

If you use the code or datasets provided in this repository, please cite the associated research manuscript:



---

## Acknowledgements

The authors acknowledge the organizations and monitoring programs that provided the environmental observations used in this research, including the United States Geological Survey (USGS), the National Estuarine Research Reserve System (NERRS), and the National Oceanic and Atmospheric Administration (NOAA).

---


