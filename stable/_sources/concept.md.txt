# Why neighbayes

Apart from the general need for current Bayesian spatial models in Python, the package is motivated by a handful of specific gaps.

## Gibbs beats NUTS for spatial autoregressive models

Python has a flourishing Bayesian ecosystem, but it's organized around NUTS, which struggles relative to Gibbs for spatial models {cite:p}`wolf2018StochasticEfficiency`.

## The Jacobian term needs special care

Computing the spatial log-determinant has huge performance implications, especially for MCMC, and there's no solid open implementation for fast and accurate log-determinant estimation (`bsreg` in R, from 2023, is the most recent, and it's not performant). This dramatically limits scalability.

## Spatial non-linear models

Probit and Tobit are old hat. Pólya–Gamma augmentation has been introduced in the spatial econometric literature {cite:p}`krisztin2022SpatialMultinomial`, but only for the logit model, and with no open implementation. These models have performance and scalability concerns even beyond the log-determinant.

## Spatial flow models

Similarly, flow models are well known in the spatial econometrics literature {cite:p}`lesage2008SpatialEconometric`, but the only implementations we know of are in MATLAB. Performance is again the obstacle.

## Bayesian diagnostics

The Bayesian workflow needs diagnostics for spatial contamination. {cite:t}`dogan2021BayesianRobust` started this work
without carrying it through the array of spatial models or implementing it; {cite:t}`knaap2026BayesianLagrangemultiplier`
carries it through cross-sections, panels and flows, and `neighbayes` implements it.
