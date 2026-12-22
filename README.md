# Depths of dated new lunar craters: data and code

This repository goes with the paper

> F. R. Pearce, *How deep is a new lunar crater? A check of the zero-age depth of craters down to 10 m*

It holds the image cut-outs of the eleven craters, the scripts that measure their depths, the results, and every figure. You can download the crater images on their own, redraw the figures from the saved fits, or repeat all the calculations from the images.

## The crater images

`images/<crater>/<NAC product>.tif` has all 56 images used in the paper. Each is a GeoTIFF of about 500 × 500 m, north up, with 0.5 m pixels. The values are calibrated reflectance (I/F) as 32-bit floats, and missing pixels are NaN. Most GIS and image software opens them; some viewers need the contrast stretched.

| Folder | Crater | Latitude, longitude (°) | Images |
|---|---|---|---|
| `213` | Speyerer et al. (2016) catalogue, row 213 | −28.05721, −67.56820 | 5 |
| `012` | row 12 | −27.75676, −15.46128 | 2 |
| `068` | row 68 | 27.85004, −69.11005 | 2 |
| `063` | row 63 | 33.84984, 34.27875 | 5 |
| `058` | row 58 | 36.53503, 12.37914 | 1 |
| `066` | row 66 | −50.15592, 101.99222 | 12 |
| `015` | row 15 | −28.86741, −118.82821 | 4 |
| `067` | row 67 | 42.59823, −102.21715 | 10 |
| `march17` | flash of 2013 March 17 | 20.7135, −24.3302 | 4 |
| `sept11` | flash of 2013 September 11 | −17.16639, −20.40180 | 8 |
| `fujii` | attributed to the flash of 2023 February 23 | −48.61783, 22.65019 | 3 |

Rows are counted from 0 in `data/speyerer2016_catalogue.csv`.

**Finding the crater in an image.** Use the pixel position in `data/views.csv` (`x_px` = column, `y_px` = row, both from 0 at the centre of the top-left pixel). Do not rely on the map coordinates in the file for this: spacecraft pointing errors shift the images by up to several tens of metres from one another. The flash-crater images have already been shifted so that the crater is at the centre.

`data/views.csv` also gives the date, Sun and spacecraft angles and native pixel scale of each image. All images were taken after the crater formed.

## Reproducing the figures and numbers

You need Python 3.13 (the version used) and the packages in `requirements.txt`. ISIS and the Ames Stereo Pipeline are not needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Figures only.** This redraws every figure and Table 1 from the saved fits, and compares the numbers in the text with the results:

```bash
make figures
```

**Everything.** This repeats every measurement from the images. The original fits took about 20 minutes and the synthetic craters about 30 minutes on 10 cores:

```bash
make all
```

Add `JOBS=4` to limit the number of processes. The scripts write over the files in `results/`, `figures/` and `supplementary/`, which hold the published versions, so `git diff results` shows any change. Small differences in the last digits are expected with other library versions or processors.

### Which script makes what

Run the scripts from `code/`, in this order if you do not use `make`.

| Script | Makes | In the paper |
|---|---|---|
| `slopes.py` | `results/slopes.csv` | Ground slope outside each crater (§2.3) |
| `shadows.py` | `results/shadows_066.csv` | Shadow depths of site 066 (§3.4, Fig. 3) |
| `stereo_066.py` | `results/stereo_066.json`, `stereo_066_measurements.csv` | Stereo depth of site 066 and its calibration (§2.6, §3.4, Fig. 3) |
| `run_fits.py` | `results/fits/<crater>.json` | All fits and their variants (§2.2–2.3) |
| `inject.py` | `results/injection.csv` | Tests with synthetic craters (§2.4, §3.1) |
| `summarise.py` | `results/depths.csv`, `fit_variants.csv`, `sample_statistics.json`, `table1.tex` | Table 1, errors, fit quality and sample statistics (§2.5, §3.2–3.3) |
| `figures.py` | `figures/fig1_injection.png` | Fig. 1 |
| | `figures/fig2_depth_diameter.png` | Fig. 2 |
| | `figures/fig3_site066.png` | Fig. 3 |
| `residuals.py` | `supplementary/residuals_<crater>.png` | Appendix A, Figs A1–A3 |
| `check_numbers.py` | printed list | Compares numbers quoted in the text with the results |

`sites.py` reads the images, `model.py` is the image model, `fastrender.py` a faster compiled copy of it (`make test` compares the two), `fit_setup.py` and `fitlib.py` do the fitting, and `dem_measure.py` measures craters on a terrain model.

### Supplementary plots

`supplementary/` has the Appendix plots, one per crater: the image (top), the model (middle) and the residual divided by the background texture (bottom, colour range ±5) for every view.

| Paper | Files (`residuals_…png`) |
|---|---|
| Fig. A1 | `213`, `012`, `063`, `068`, `015`, `058` |
| Fig. A2 | `066`, `067` |
| Fig. A3 | `sept11`, `march17`, `fujii` |

## Main columns in the results

`results/depths.csv` has one row per crater. Lengths are in metres and errors are 1σ.

| Column | Meaning |
|---|---|
| `D_rim`, `D_rim_err` | Rim-crest diameter |
| `depth`, `depth_err` | Depth from rim crest to floor |
| `d_over_D`, `d_over_D_err` | `depth / D_rim` |
| `e_injection`, `e_photometry`, `e_psf`, `e_views` | The four parts of the error on d/D |
| `dD_lambert`, `dD_lommel` | d/D with the two limiting reflectance laws |
| `start_shallow`, `start_generic`, `start_deep` | d/D reached from each starting shape |
| `free_dD` | d/D when the ground slope is left free (comparison only) |
| `tilt_E`, `tilt_N` | Ground gradient used, rise per metre towards east and north |
| `chi2`, `quality` | Median χ² per pixel and the fit flag |

Five of the ten usable fits are flagged *poor*, and the 2013 March 17 fit is *unusable*. Please keep the flags with the values if you use them.

## What starts from supplied data

The scripts begin with the image cut-outs. These earlier steps are not repeated here:

- **Processing the images.** [docs/processing.md](docs/processing.md) gives the ISIS commands, so the cut-outs can be remade from the public archive.
- **Crater positions and finder diameters** (`data/views.csv`, `data/positions.csv`) come from the crater finder of Pearce et al. (submitted) and matching of the craters common to each pair of images.
- **Stereo matching for site 066.** `data/stereo_066/` has the finished terrain models. The commands are in [docs/processing.md](docs/processing.md).
- **Centres for the shadow measurement** (`data/shadow_centres_066.csv`) and the deeper of the two synthetic craters in the stereo test come from an earlier fit to site 066 with the slope left free. The staged commands of that fit were not kept, so its results are supplied as data. They do not enter the depths in Table 1.

One number in the text does not follow from these files. Section 3.4 says that the free-slope fit to site 066 chose a slope about 75° from the direction in the terrain model. That is the direction from the same earlier fit. The free-slope fit supplied here differs by 68°. `check_numbers.py` marks this line `DIFF`.

## Data sources

- **Images:** Lunar Reconnaissance Orbiter Camera (LROC) Narrow Angle Camera, NASA/GSFC/Arizona State University, from the NASA Planetary Data System, [doi:10.17189/4xr6-4b89](https://doi.org/10.17189/4xr6-4b89). File names are the archive product names. The cut-outs are modified versions (calibrated, map-projected and cropped). Please credit NASA/GSFC/Arizona State University if you use them, and cite Robinson et al. (2010).
- **`data/speyerer2016_catalogue.csv`:** the LROC `GLOBAL_NEW_CRATERS` product of Speyerer et al. (2016), [doi:10.1038/nature19829](https://doi.org/10.1038/nature19829), with coordinates and diameters rounded. `data/positions.csv` gives the corrected positions of the eight craters used here.
- **`data/lola_ldem_3x3.csv`:** heights around each crater from the global Lunar Orbiter Laser Altimeter model (128 pixels per degree).
- **Fig. 2** also plots published values from Hoover et al. (2024) and Fassett et al. (2022), typed into `figures.py`.

If you use the measurements or code, please cite the paper.

## Licence

- **Code** (`code/`, `tools/`, `Makefile`): MIT, see [LICENSE](LICENSE).
- **Results, figures, supplementary plots and documentation** (`results/`, `figures/`, `supplementary/`, `docs/`, this README): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0).
- **Image cut-outs, terrain models and tables made for the paper** (`images/`, `data/`): CC BY 4.0 for our processing and measurements. The source data belong to their providers: please also credit NASA/GSFC/Arizona State University for the LROC images. This licence does not cover the Speyerer et al. (2016) catalogue or the LOLA heights, which are included with attribution only.
