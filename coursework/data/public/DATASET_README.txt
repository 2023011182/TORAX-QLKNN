# Description
This dataset contain a large-scale run of 100 million flux calculations of the quasilinear gyrokinetic transport model QuaLiKiz. QuaLiKiz is used in many Fusion integrated modelling suites within Europe, and is openly available at qualikiz.com. This dataset was generated with v2.4.0 'Big dataset edition' of QuaLiKiz, see https://gitlab.com/qualikiz-group/QuaLiKiz/-/tags/v2.4.0. Note that GyroBohm fluxes were rescaled to match the normalizations of fluxes with a instead of R0, as is the case for v2.4.1 and later. The dataset was used to train neural network versions of QuaLiKiz, which when integrated in modelling suites allow for near-real time tokamak core transport simulations. Please check our [proof-of-principle](https://doi.org/10.1088/0029-5515/55/9/092001) and [application in RAPTOR](https://doi.org/10.1088/0029-5515/55/9/092001), [short paper](http://ocs.ciemat.es/EPS2019PAP/pdf/P1.1089.pdf) for [the EPS 2019 conference](http://ocs.ciemat.es/EPS2019PAP/html/contrib.html), and upcoming publication in the Physics of Plasmas ICDDPS Special Issue.

Related repositories:

- Training, plotting, filtering, and auxiliary tools https://gitlab.com/Karel-van-de-Plassche/QLKNN-develop
- QuaLiKiz related tools https://gitlab.com/qualikiz-group/QuaLiKiz-pythontools
- FORTRAN QLKNN implementation with wrapper for Python and MATLAB https://gitlab.com/qualikiz-group/QLKNN-fortran
- Weights and biases of 'hyperrectangle style' QLKNN https://gitlab.com/qualikiz-group/qlknn-hyper

# Usage
This guide assumes some familiarity with QuaLiKiz and its inputs, outputs and terminology (https://gitlab.com/qualikiz-group/QuaLiKiz/wikis/Input-and-output-variables)

There are three datasets. One dataset with a 'prepared' QuaLiKiz netCDF. First, the QuaLiKiz output ASCII was converted to netCDF using the [QuaLiKiz-pythontools](https://gitlab.com/qualikiz-group/QuaLiKiz-pythontools). Then, the dataset was augmented with extra convenience variables using the [QLKNN-develop](https://gitlab.com/Karel-van-de-Plassche/QLKNN-develop) tools and [scripts](https://gitlab.com/Karel-van-de-Plassche/QLKNN-develop/blob/master/qlknn/dataset/filter_archive/megarun_one_to_pandas.py). The variables that depend on dimx are saved in a [xarray](http://xarray.pydata.org) netCDF file `Zeffcombo_prepared.nc.1`. The growth-rate related variables are stored in `Zeffcombo_prepared_grow.nc.1`. Finally, as most NN training is table-like, the dataset was converted to [pandas](https://pandas.pydata.org/) HDF5. The md5 sum can be checked with the sums in `derived_sets.md5`, but not that both file formats save metadata. Thus, a dataset can be identical even when the md5 sums are different. Even worse, if one does not close the datasets cleanly, some metadata is left behind changing the md5 sum. This can be remedied by opening and closing the datasets in Python. The base sets with raw QuaLiKiz data were ad40cf2f71887984d34bb0f588325d59 Zeffcombo.nc.1 and 155467ca36cbb5257473e8b436113b21 Zeffcombo.sep.nc.1.

## Xarray examples
Show all contained dataset variables

``` python
import xarray as xr

ds = xr.open_dataset('Zeffcombo_prepared.nc.1')
print(ds)
```

Plot a slice of energy flux dependent on normalized ion temperature gradient (Ati):

``` python
import xarray as xr
import matplotlib.pyplot as plt

ds = xr.open_dataset('Zeffcombo_prepared.nc.1')
sub = ds.sel(Zeff=1, Ate=9, An=3, q=2, smag=1, x=0.45, Ti_Te=1, Nustar=1e-3, method='nearest') # Grab a slice of the dataset
sub['efeETG_GB'].plot(linestyle='', marker='o')
sub['efeITG_GB'].plot(linestyle='', marker='o')
sub['efeTEM_GB'].plot(linestyle='', marker='o')
plt.legend()
plt.show()
```

## Pandas examples
Show all contained dataset variables

``` python
import pandas as pd

store = pd.HDFStore('gen5_9D_nions0_flat_filter10.h5.1')
print(store.keys())
```

Note that as soon as you access a variable, it will be loaded into RAM. So, if you want to access the full input set, this will cost 12GiB, or around 3.2 GiB per output variable.

Plot the distribution of the unstable electron ETG heat flux in the dataset

``` python
import pandas as pd
import matplotlib.pyplot as plt

store = pd.HDFStore('gen5_9D_nions0_flat_filter10.h5.1')
var = store['/output/efeETG_GB']
var[var != 0].hist()
plt.show()
```

# Disclaimer
This work has been carried out within the framework of the EUROfusion Consortium and has received funding from the Euratom research and training programme 2014-2018 and 2019-2020 under grant agreement No 633053. The views and opinions expressed herein do not necessarily reflect those of the European Commission.
