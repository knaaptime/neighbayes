# Predictive evaluation

## Leave-one-out

`fit(idata_kwargs={"log_likelihood": True})` stores $\log p(y_i \mid y_{-i}, \theta)$ for each
draw and observation, the term that `az.loo` and `az.compare` need. A spatial likelihood does not
factorize over observations, so for the Gaussian models this is the conditional density of one
observation given the rest, computed from the precision $Q$ of $y$ (Bürkner, Gabry and Vehtari
2021). With $g = Q(y - \mu)$,

$$\log p(y_i \mid y_{-i}, \theta) = -\tfrac12\log 2\pi + \tfrac12\log Q_{ii} - \frac{g_i^2}{2Q_{ii}}.$$

The binary, censored and count models of units score each observation given the latent values of the
others. Flow counts are independent given their parameters, so their likelihood already factorizes.
A Student-t model with fixed effects or a lagged outcome has no such form; its stored
values are not leave-one-out terms, and `fit()` warns.

Leave-one-out predicts a unit whose neighbors are observed. It compares specifications on that
task, and does not measure how a model extrapolates to a part of the map with no data.

## Spatial block cross-validation

`spatial_kfold` holds out whole blocks of units from a Gaussian cross-section. Each fold refits the model on the training units and
scores the held-out block $t$ under the joint density of the full data,

$$\log p(y_t \mid y_{-t}, \theta) = \tfrac12\log|\Lambda_{tt}| - \tfrac{n_t}{2}\log 2\pi - \tfrac12 z_t^\top\Lambda_{tt}^{-1}z_t, \qquad z = \Lambda(y - \mu),$$

where $\Lambda$ is the $n \times n$ precision matrix at the draw $\theta$ and $\mu$ the marginal
mean: $(I - \rho W)^{-1}Z\beta$ for a SAR or SDM and $Z\beta$ for the others, with $Z = X$, or
$[X, WX]$ in an SLX, SDM or SDEM. A fold's score is the log of the mean of this density over the posterior draws.

[Compare models by cross-validation](../how-to/spatial_cv_demo.ipynb) applies both to one data set.
