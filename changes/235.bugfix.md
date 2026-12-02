fp32 solves return float64 solutions, unscaled in fp64: fluxes below the fp32
range (above about 1e10 GeV) were returned as subnormals or zeros. The initial
state is scaled in fp64, so states below about 1e-15 no longer turn into NaN.
