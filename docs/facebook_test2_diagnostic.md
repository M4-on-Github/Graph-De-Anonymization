# `facebook_test2` algorithm diagnostic

Date: 2026-12-08

## Summary

The apparent advantage of G2TA on `facebook_test2` is not an apples-to-apples
algorithm comparison. The current G2TA demo receives known calibration pairs,
uses a different graph-noise model, and the frontend counts calibration pairs
as correct inferred matches. Its held-out result is substantially weaker than
the headline number shown in the UI.

## Reproduction

Inputs used:

- graph: `facebook_test2`
- existing-method noise: `beta=0.1`, `pair_seed=1`
- GAE seed: `0`
- G2TA: undirected, individual noise, `edge_noise=0.1`, `seed=1`
- G2TA calibration: `20%`
- G2TA minimum score gap: `0.0`

The existing beta-pair generator produced:

| value | result |
|---|---:|
| parent nodes | 761 |
| parent edges | 1,100 |
| `Ga` nodes / edges | 699 / 980 |
| `Gu` nodes / edges | 705 / 1,002 |
| shared edges | 895 |
| matchable nodes | 649 |
| edge overlap | 0.814 |

Results from the current backend:

| method | anchors found/correct | mapped/correct | chi | gamma |
|---|---:|---:|---:|---:|
| Centrality | 90 / 32 | 128 / 50 | 0.077 | 0.391 |
| Centrality + refine | 204 / 16 | 227 / 26 | 0.040 | 0.115 |
| Adv-GD | 133 / 0 | 136 / 0 | 0.000 | 0.000 |

## Why G2TA looks mostly correct

G2TA constructs one full 761-node source graph and a relabeled target graph
with 110 edge replacements. That leaves approximately 990 of 1,100 source
edges shared. The other methods receive two independently edge-deleted copies,
which is a harder and different task.

G2TA also samples 152 exact truth pairs for calibration. Its held-out result
was:

| metric | result |
|---|---:|
| calibration pairs | 152 |
| held-out nodes | 609 |
| predicted links | 60 |
| correct predicted links | 23 |
| held-out precision | 0.383 |
| held-out recall | 0.038 |
| held-out F1 | 0.069 |

The frontend currently combines calibration and inferred links for its main
total:

```text
(152 calibration correct + 23 inferred correct)
------------------------------------------------ = 82.5%
(152 calibration links + 60 inferred links)
```

Therefore the displayed result is mostly measuring the supplied calibration
truth, not G2TA's held-out linkage quality.

As a further check, running the same G2TA scoring pipeline on the harder
independently damaged beta pair produced only 3 correct links out of 45
predictions at a 20% calibration fraction (precision 0.067).

## Additional implementation issue

The backend currently shortens Adv-GD's training schedule for interactive use:

```python
ADV_CFG = {
    "n_restarts": 1,
    "disc_hidden": 256,
    "adv_epochs": 1,
    "adv_steps": 200,
}
```

The source implementation defaults are 4 restarts, 2,048 discriminator width,
5 epochs, and 2,000 steps. The shortened schedule is a likely contributor to
the zero Adv-GD anchors and should be exposed as a speed/quality tradeoff or
revisited before judging Adv-GD.

The backend parameter calculation also uses the smaller-copy node count for
`n_anch`, `n_adv`, and `m` directly. The interface plan describes a capped
anchor pool (`min(400, n // 4)`) for large graphs. A sweep on this case did not
make Centrality good, so this is parameter drift to correct and validate, not
the primary explanation for G2TA's apparent advantage.

## Recommended follow-ups

1. Display G2TA calibration pairs separately and exclude them from the main
   inferred-match total.
2. Compare all methods on the same graph pair and noise model.
3. Label calibration-assisted G2TA runs clearly, or add a seed-free mode when
   the method permits it.
4. Revisit the Adv-GD interactive training schedule.
5. Align `_params()` with the documented anchor sizing and rerun the benchmark.

