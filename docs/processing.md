# From the public archive to the files in this repository

These are the commands behind the supplied images and terrain models, taken from the processing logs. They need USGS ISIS (8.3.0 was used) with the `base` and `lro` data, and for the stereo part the NASA Ames Stereo Pipeline (3.7.0, with ISIS 10.0.0). `ID` is a NAC product name from `data/views.csv`. The raw files are in the LROC archive, [doi:10.17189/4xr6-4b89](https://doi.org/10.17189/4xr6-4b89).

## Image cut-outs

```
lronac2isis from=ID.IMG to=ID.raw.cub
spiceinit   from=ID.raw.cub shape=user model=$ISISDATA/base/dems/LRO_LOLA_LDEM_global_128ppd_20100915_0002.cub spksmithed=true web=true
lronaccal   from=ID.raw.cub to=ID.cal.cub
lronacecho  from=ID.cal.cub to=ID.echo.cub
cam2map     from=ID.echo.cub to=ID.map.cub map=site.map pixres=map defaultrange=map
gdal_translate -of GTiff -ot Float32 ID.map.cub ID.tif
```

`site.map` is an equirectangular projection on a sphere of radius 1737400 m at 0.5 m per pixel, centred on the crater (for the Speyerer et al. craters, on the catalogued position). The projection of each cut-out is stored in its file.

- **Speyerer et al. craters:** 1000 × 1000 pixels cut on the position of the crater, without resampling.
- **Flash craters:** each image was registered to a reference image of the same site using the craters in common, and a 1001 × 1001 pixel cut-out with the crater at its centre was resampled bilinearly. Only the shift at the crater was applied, not the small distortions across the image.
- The Sun and spacecraft angles come from the ISIS program `campt`.

## Terrain models of site 066

Images: M1161808188LE, M1161822430RE and M1192424941RE. They were prepared as above up to `lronacecho`, then cropped to 10000 lines around the crater (`ID.l1.cub`).

The starting surface (`seed.tif`, 20 m per pixel) was gridded from 14544 individual LOLA shots between 101.786329° and 102.198101° E and between 50.287833° and 50.024009° S, taken from the PDS Geosciences Node. The steps were linear interpolation, nearest-neighbour filling at the edges and Gaussian smoothing by 1 pixel.

```
SRS='+proj=stere +lat_0=-50.155921 +lon_0=101.992215 +k=1 +x_0=0 +y_0=0 +R=1737400 +units=m +no_defs'

bundle_adjust M1161808188LE.l1.cub M1161822430RE.l1.cub M1192424941RE.l1.cub --datum D_MOON --ip-per-tile 300 \
  --num-iterations 200 --camera-weight 0 --tri-weight 0.1 --max-pairwise-matches 20000 \
  --heights-from-dem seed.tif --heights-from-dem-uncertainty 20 -o ba/run

# each image
mapproject --tr 0.5 --t_srs "$SRS" --t_projwin -1000 -1000 1000 1000 --bundle-adjust-prefix ba/run seed.tif ID.l1.cub ID_map.tif

# each pair: A = M1161808188LE + M1161822430RE, B = M1161808188LE + M1192424941RE
parallel_stereo --stereo-algorithm asp_mgm --subpixel-mode 9 --corr-kernel 7 7 --alignment-method none --corr-seed-mode 1 \
  --bundle-adjust-prefix ba/run LEFT_map.tif RIGHT_map.tif LEFT.l1.cub RIGHT.l1.cub PAIR/run seed.tif

# each posting: 1.0 m (dem1) and 0.5 m (dem05)
point2dem PAIR/run-PC.tif --t_srs "$SRS" --tr POSTING --t_projwin -1000 -1000 1000 1000 --errorimage --nodata-value -32768 -o PAIR/POST/run
```

The third pair (M1161822430RE + M1192424941RE) was made in the same way but has too few valid points inside the crater to measure.

**Synthetic craters.** Two craters were rendered with the same image model (`code/model.py`) for the Sun and viewing angles of each image: one with the zero-age profile of Fassett et al. (2022) (`tmpl010`) and one with the profile of the earlier, deeper fit to 066 (`pc029`). Each was multiplied into the three `ID_map.tif` images at the four places listed in `data/stereo_066/inputs.json`. Random noise of 1 per cent of the local mean was added where the crater darkened the image by more than half. `parallel_stereo` and `point2dem` were then repeated without other changes.

The files in `data/stereo_066/` are named `<real, tmpl010 or pc029>_<pair>_<posting>.tif`. Heights are in metres.
