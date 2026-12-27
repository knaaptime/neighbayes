# Reference

## Models

[Models](../models/index.md) lists every class and the designs it takes. Each family has a page with
its equations, impacts and sampler: [Gaussian](../models/gaussian.md),
[multilevel](../models/multilevel.md), [binary](../models/binary.md),
[censored](../models/censored.md), [counts](../models/counts.md) and [flows](../models/flows.md).

```{toctree}
:hidden:
:maxdepth: 1

Overview <../models/index>
Gaussian <../models/gaussian>
Multilevel <../models/multilevel>
Binary <../models/binary>
Censored <../models/censored>
Counts <../models/counts>
Flows <../models/flows>
```

## Methods

- [Specification tests](specification_tests.md): the Lagrange-multiplier tests and the
  decision tree that applies them.
- [Predictive evaluation](cross_validation.md): what leave-one-out and block cross-validation
  measure.
- [Samplers and backends](samplers.md): which sampler and backend each model runs on.
- [Log-determinants](log_determinants.md): the methods for $\log|I - \rho W|$ and how one is chosen.

```{toctree}
:hidden:
:maxdepth: 1

Specification tests <specification_tests>
Predictive evaluation <cross_validation>
Samplers and backends <samplers>
Log-determinants <log_determinants>
```

## API and sources

- [API](../api.rst)
- [Bibliography](../references.md)
- [Release notes](https://github.com/knaaptime/neighbayes/releases)

```{toctree}
:hidden:
:maxdepth: 1

API <../api>
Bibliography <../references>
Release notes <https://github.com/knaaptime/neighbayes/releases>
```
