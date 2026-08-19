# Third-party notices

The MIT License in `LICENSE` applies to the original source code and supporting
scripts authored by Zhenyu Yang. It does not relicense the third-party items
described below.

## Transportation network data

The Braess and Sioux Falls input files under
`Input/TransportationNetworks-master/` are taken from the Transportation
Networks for Research repository:

> Transportation Networks for Research Core Team. *Transportation Networks
> for Research*. https://github.com/bstabler/TransportationNetworks.

The source repository states that its donated data sets are for academic
research purposes, requires users to indicate the source in publications, and
makes users responsible for results and conclusions obtained from the data.
The original dataset descriptions and terms are retained with the input files.

## Gurobi

Gurobi and `gurobipy` are not distributed as part of this repository. The
minimal-revenue and relaxed-toll experiments require users to obtain and comply
with their own Gurobi software license. Listing `gurobipy` in
`requirements.txt` does not grant a Gurobi license.

## Python dependencies

NumPy, SciPy, pandas, Cython, setuptools, and their transitive dependencies are
installed separately by users. They remain subject to their respective
licenses and are not covered by this repository's MIT License.
