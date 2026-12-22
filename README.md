# Predicting EMI shielding of MXene films with machine learning

MXene films only a few micrometres thick can block electromagnetic interference (EMI), but finding a good composition by trial and error is slow. This project predicts the total shielding effectiveness (SET, in dB) of an MXene-based film from its composition, thickness and electrical conductivity.

- **Data:** 369 films from 53 published papers, collected by hand, all measured in the X-band (8.2–12.4 GHz)
- **Method:** 13 regression algorithms compared, with a physics-based feature calculated from electromagnetic theory
- **Final model:** average of tuned XGBoost, Extra Trees and Gradient Boosting models
- **Interpretation:** SHAP analysis, prediction intervals and a percolation study

![Measured against predicted shielding, and residuals on the test set](figures/parity_and_residuals.png)

## Results

| How the model was tested | R² | Mean absolute error |
|---|---|---|
| Random 20% test set (74 films) | 0.87 | 4.8 dB |
| Repeated random cross-validation, 10 × 5 folds* | 0.85 ± 0.04 | 5.1 ± 0.7 dB |
| **Unseen papers**, 10 × 5 folds* | 0.68 ± 0.03 | 8.3 ± 0.5 dB |

\* Mean ± standard deviation: over the 50 folds for random cross-validation, and over the 10 repeats for unseen papers.

Films from the same paper are often near-copies of each other, so a random split makes prediction look easier than it is. The last row keeps every film of a paper together, which shows how the model performs on a **new study**. Use that row to judge the model on films made in a different lab.

![Random folds compared with unseen papers](figures/unseen_papers.png)

### What drives the prediction

Conductivity and thickness account for about two thirds of the model's decisions, directly and through the physics-based feature. This matches shielding theory. The gain from higher conductivity levels off above roughly 10⁴ S/m, and the polymer matrix and MXene content explain most of the rest.

![Share of each input in the model's predictions](figures/shap_importance.png)

## The physics-based feature

For each film, the shielding of a uniform conductive slab at 10 GHz is calculated from its conductivity and thickness. For thin films this reduces to the textbook formula

$$SE = 20\,\log_{10}\left(1 + \frac{Z_0\,\sigma\,t}{2}\right)$$

where $Z_0$ is the impedance of free space, $\sigma$ the conductivity and $t$ the thickness. Used alone in a linear fit, this feature reaches an R² of 0.63 in repeated random cross-validation. The full model improves on it by learning the effects of the matrix, the MXene type and the loading.

## Use the model

```bash
git clone https://github.com/JunaidHabibKhan/mxene-emi-shielding-ml.git
cd mxene-emi-shielding-ml
pip install -r requirements.txt

python predict.py --matrix ANF --mxene-content 60 --thickness 15 --conductivity 2e4
```

```text
 Predicted SET (dB)  90% low (dB)  90% high (dB)
               29.2          16.1           42.3
```

Thickness is in µm and conductivity in S/m. Conductivity is required. To predict many films at once, pass a CSV file with the dataset's column names: `python predict.py --csv my_films.csv`.

The package versions in `requirements.txt` are the ones used to train the saved model, on Python 3.13.

## Repository contents

| Path | Contents |
|---|---|
| [`notebooks/mxene_emi_shielding.ipynb`](notebooks/mxene_emi_shielding.ipynb) | Full analysis, from data exploration to the saved model |
| [`data/mxene_films.xlsx`](data/mxene_films.xlsx) | Dataset, with the source DOI of every film |
| [`data/dataset_sources.csv`](data/dataset_sources.csv) | Number of films and value ranges for each source paper |
| [`predict.py`](predict.py) | Predict shielding from the command line or from Python |
| [`models/`](models) | Trained model and its settings |
| [`figures/`](figures) | Key figures from the notebook |

To repeat the analysis, run the notebook from start to finish. It rewrites the figures, the source table and the model.

## Limitations

- **New studies are harder.** On unseen papers the typical error (8.3 dB) is the same as that of the physics formula alone, although the model makes fewer large errors (R² 0.68 against 0.62). The 90% prediction interval of ±13 dB covers 96% of the random test set but only 79% of films from unseen papers.
- **Mostly Ti₃C₂Tₓ.** 311 of the 369 films use this MXene, so predictions for other types are less certain.
- **X-band only.** The model does not cover other frequency ranges.
- **Conductivity must be measured first.** Without it, accuracy falls clearly (section 9.5 of the notebook).

The model is best used to rank and screen film designs before making them, not to replace measurement.

## Citation

The related manuscript is under review:

> Habib, J., et al. "Data-Driven Prediction and Inverse Design of MXene–Polymer Composites for Electromagnetic Interference Shielding." Submitted to *Materials Letters*.

## Author

**Junaid Habib**, materials engineer, Pakistan Institute of Engineering and Applied Sciences (PIEAS) · [GitHub profile](https://github.com/JunaidHabibKhan)
