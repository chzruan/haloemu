"""Design-only regularization of covariance estimated from shared seeds.

The shrinkage family preserves each cosmology's full target covariance.
It multiplies cross-cosmology covariance by (1-alpha). Alpha is selected
using only an outer fit's training cosmologies: two seeds are held out,
their difference removes unknown cosmology means, and the remaining seeds
set every covariance estimate and ratio Jacobian. No emulator, held-out
cosmology response, or anchor is used by this module.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .data import N_MASS, N_REQUIRED_TARGETS, N_TARGETS


DEFAULT_ALPHAS = (.05, .1, .25, .5, .75, 1.)
QUADRATIC_ALPHAS = (0., .05, .1, .25, .5, .75, 1.)


def _alpha(value):
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("shrinkage alpha must be finite and in [0, 1]")
    return value


def _complete_factors(factors, *, what):
    factors = np.asarray(factors)
    if factors.ndim != 3 or min(factors.shape) < 1:
        raise ValueError(f"{what} must have three nonempty axes")
    finite = np.isfinite(factors)
    complete = finite.all(axis=1)
    if np.isinf(factors).any() or np.any(finite.any(axis=1) != complete):
        raise ValueError(f"missing {what} targets must be NaN across their whole factor axis")
    return factors, complete


def expand_noise_factors(factors, alpha):
    """Preserve marginal covariance while shrinking cross-cosmology noise.

    Input F has shape (N,B,T), with F_i.T@F_i the covariance of model i's
    measured mean. At alpha>0, the factor axis has B*(N+1) slots: B common
    slots followed by one B-slot private block for each original fit row.
    Expand before splitting into mass groups, so all groups share the same
    private-slot identities even when their retained row sets differ.
    Alpha=0 returns the original array and factor layout unchanged.
    """
    alpha = _alpha(alpha)
    factors, complete = _complete_factors(factors, what="noise factor")
    if alpha == 0:
        return factors
    n, n_box, n_target = factors.shape
    expanded = np.zeros((n, n_box * (n + 1), n_target), dtype=np.result_type(factors, float))
    expanded[:, :n_box] = np.sqrt(1 - alpha) * factors
    for row in range(n):
        expanded[row, n_box * (row + 1):n_box * (row + 2)] = np.sqrt(alpha) * factors[row]
    return np.where(complete[:, None, :], expanded, np.nan)


def align_held_factors(predicted_factors, raw_held, alpha, n_train=None):
    """Give a held measurement its own independent private factor block.

    Prediction factors are (Q,L,T), or (L,T) for one query; raw held factors
    are (Q,B,T), or (B,T) for one query. The output has the same batch rank
    as the prediction input. At alpha>0, append B slots that are zero in the
    prediction and sqrt(alpha)*raw_held in the measurement. Its common block
    is sqrt(1-alpha)*raw_held, and every training-private block is zero.
    The held variance remains raw_held.T@raw_held. For fixed prediction
    weights, its training–held cross covariance is multiplied by (1-alpha).

    ``n_train`` identifies the original full fit, not a particular mass
    group's retained rows. It can be inferred from L/B-1. No IC identities
    can be inferred here; inputs must already follow the verified seed order.
    """
    alpha = _alpha(alpha)
    predicted = np.asarray(predicted_factors)
    single = predicted.ndim == 2
    if single:
        predicted = predicted[None]
    held = np.asarray(raw_held)
    if held.ndim == 2 and predicted.ndim == 3 and len(predicted) == 1:
        held = held[None]
    predicted, prediction_complete = _complete_factors(predicted, what="prediction factor")
    held, held_complete = _complete_factors(held, what="held factor")
    if not prediction_complete.all():
        raise ValueError("prediction noise factors must be finite for every target")
    if predicted.shape[::2] != held.shape[::2]:
        raise ValueError("prediction and held factors must match query and target axes")
    n_box = held.shape[1]
    if alpha == 0:
        if predicted.shape != held.shape:
            raise ValueError("alpha=0 requires the unchanged shared factor layout")
        return (predicted[0], held[0]) if single else (predicted, held)
    if predicted.shape[1] % n_box:
        raise ValueError("expanded prediction factor axis is not a multiple of held box count")
    inferred_n = predicted.shape[1] // n_box - 1
    if inferred_n < 1 or (n_train is not None and n_train != inferred_n):
        raise ValueError("expanded factor layout does not match n_train")
    prediction = np.concatenate([predicted, np.zeros((len(predicted), n_box, predicted.shape[2]))], axis=1)
    measurement = np.zeros_like(prediction)
    measurement[:, :n_box] = np.sqrt(1 - alpha) * held
    measurement[:, -n_box:] = np.sqrt(alpha) * held
    measurement = np.where(held_complete[:, None, :], measurement, np.nan)
    return (prediction[0], measurement[0]) if single else (prediction, measurement)


def _pair_target_statistics(samples, training_seeds, held_seeds, target):
    """Single-box covariance factors and a mean-free independent test contrast.

    ``samples`` already contains only the valid outer-training cosmologies
    for this target. Jacobian means are computed exclusively from the inner
    training seeds. Factors have denominator sqrt(n_training_seeds-1), not
    sqrt(n_training_seeds*(n_training_seeds-1)): the score is in single-box
    units, while the final emulator still uses the exported mean covariance.
    """
    mass, quartile = divmod(int(target), 4)
    numerator = samples[:, :, mass, quartile]
    denominator = samples[:, :, mass, 4]
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all():
        raise ValueError("valid required targets need finite bias samples in every seed")
    train_num, train_den = numerator[:, training_seeds], denominator[:, training_seeds]
    mean_num, mean_den = train_num.mean(axis=1), train_den.mean(axis=1)
    if np.any(mean_den == 0):
        raise ValueError("inner training-seed mean b_allenv must be nonzero")
    jac_num, jac_den = 1 / mean_den, -mean_num / mean_den ** 2
    linear = ((train_num - mean_num[:, None]) * jac_num[:, None]
              + (train_den - mean_den[:, None]) * jac_den[:, None])
    linear -= linear.mean(axis=1, keepdims=True)
    factors = linear / np.sqrt(len(training_seeds) - 1.)
    first, second = held_seeds
    contrast = ((numerator[:, first] - numerator[:, second]) * jac_num
                + (denominator[:, first] - denominator[:, second]) * jac_den) / np.sqrt(2.)
    if not np.isfinite(factors).all() or not np.isfinite(contrast).all():
        raise ValueError("ratio linearization produced non-finite covariance-score inputs")
    return factors, contrast


def _gaussian_covariance_scores(factors, contrast, alphas):
    """Proper covariance score using only a small diagonal-plus-Gram solve."""
    n = len(contrast)
    marginal = np.sum(factors ** 2, axis=1)
    if not np.isfinite(marginal).all() or np.any(marginal <= 0):
        raise ValueError("inner seed covariance needs finite positive marginal variance")
    root = np.sqrt(marginal)
    standardized_factors = factors / root[:, None]
    standardized_contrast = contrast / root
    gram = standardized_factors.T @ standardized_factors
    projected = standardized_factors.T @ standardized_contrast
    constant = n * np.log(2 * np.pi) + np.log(marginal).sum()
    scores = []
    for alpha in alphas:
        ratio = (1 - alpha) / alpha
        small = np.eye(factors.shape[1]) + ratio * gram
        sign, logdet = np.linalg.slogdet(small)
        if sign <= 0:
            raise ValueError("regularized inner covariance lost positive definiteness")
        solved = np.linalg.solve(small, projected)
        # Equivalent to the Woodbury quadratic form, expressed as two
        # nonnegative norms to avoid subtracting nearly equal large values.
        remainder = standardized_contrast - ratio * standardized_factors @ solved
        quadratic = (remainder @ remainder + ratio * (solved @ solved)) / alpha
        scores.append(.5 * (constant + n * np.log(alpha) + logdet + quadratic) / n)
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("inner covariance scores are not finite")
    return scores


def _winner(alphas, scores):
    best = float(np.min(scores))
    tied = abs(scores - best) <= 1e-12 * max(1., abs(best))
    return float(np.max(alphas[tied]))


def choose_shrinkage(bias_samples, valid_mask, alphas=DEFAULT_ALPHAS):
    """Choose alpha from paired-seed covariance CV on training cosmologies.

    ``bias_samples`` is (N,B,N_MASS,5), ordered b_q0..b_q3,b_allenv, and must
    contain only an outer fit's training cosmologies. ``valid_mask`` is
    (N,N_TARGETS); only its first N_REQUIRED_TARGETS columns (log10M<14) are scored. Each scalar target
    contributes its across-cosmology Gaussian covariance score, normalized
    by that vector's dimension; scores are averaged equally across targets
    and seed pairs. The full N_TARGETS*N likelihood would remain singular because
    the shrinkage intentionally preserves low-rank within-model covariance.

    At least four seeds are required. With four/five seeds the covariance
    score has only one/two training degrees of freedom per held pair. Pair
    scores overlap and are not independent validation trials. Alpha=0 is an
    external control, excluded from this likelihood grid because its sample
    covariance has no full-dimensional density across cosmologies.
    """
    samples = np.asarray(bias_samples, dtype=float)
    valid = np.asarray(valid_mask, dtype=bool)
    if samples.ndim != 4 or samples.shape[2:] != (N_MASS, 5) or samples.shape[0] < 2:
        raise ValueError(f"bias_samples must have shape (N>=2, B, {N_MASS}, 5)")
    if valid.shape != (len(samples), N_TARGETS):
        raise ValueError(f"valid_mask must have shape (N, {N_TARGETS})")
    n_box = samples.shape[1]
    if n_box < 4:
        raise ValueError("paired-seed covariance CV requires at least four seeds")
    grid = np.asarray([_alpha(value) for value in alphas], dtype=float)
    if grid.ndim != 1 or not len(grid) or np.any(grid == 0) or len(np.unique(grid)) != len(grid):
        raise ValueError("covariance-score alpha grid must contain distinct values in (0, 1]")
    grid.sort()
    targets = np.flatnonzero(valid[:, :N_REQUIRED_TARGETS].sum(axis=0) >= 2)
    if not len(targets):
        raise ValueError("covariance CV needs two valid training cosmologies in a required target")
    pair_scores, pairs = [], []
    for held in combinations(range(n_box), 2):
        training = [seed for seed in range(n_box) if seed not in held]
        target_scores = []
        for target in targets:
            selected = samples[valid[:, target]]
            factors, contrast = _pair_target_statistics(selected, training, held, target)
            target_scores.append(_gaussian_covariance_scores(factors, contrast, grid))
        pair_scores.append(np.mean(target_scores, axis=0))
        pairs.append({"held_seed_indices": list(held), "training_seed_indices": training})
    pair_scores = np.asarray(pair_scores)
    mean_scores = pair_scores.mean(axis=0)
    alpha = _winner(grid, mean_scores)
    return alpha, {
        "method": "leave-two-seeds-out, mean-free covariance-score selection",
        "alpha_grid": grid, "mean_scores": mean_scores, "pair_scores": pair_scores,
        "selected_alpha": alpha, "pairs": pairs,
        "pair_selected_alphas": np.asarray([_winner(grid, score) for score in pair_scores]),
        "n_training_cosmologies": len(samples), "n_seeds": n_box,
        "covariance_training_degrees_of_freedom": n_box - 3,
        "target_indices": targets, "n_valid_cosmologies_per_target": valid[:, targets].sum(axis=0),
        "score": "0.5*(d.T C_alpha^-1 d + logdet(C_alpha) + dimension*log(2*pi))/dimension; equal mean across required targets and seed pairs",
        "contrast": "J_from_training_seeds (bias_seed_a - bias_seed_b)/sqrt(2)",
        "covariance_units": "single-box covariance, sample ddof=1; no division by ensemble box count",
        "tie_policy": "largest alpha within 1e-12*max(1,abs(best_score)) of the minimum",
        "limitations": [
            "Only outer-training cosmologies may be supplied; this pure array API cannot establish model identities or IC provenance.",
            "Held seed pairs overlap; their scores are not independent trials, and no naive standard error or one-standard-error rule is used.",
            "Four/five seeds give only one/two inner covariance degrees of freedom; alpha and covariance uncertainty remain substantial.",
            "The objective is a composite proper Gaussian covariance score over scalar targets; cross-target covariance is preserved by the shrinkage family rather than scored jointly.",
            "Private factor slots regularize uncertain cross-cosmology covariance; they do not represent additional simulated independent seeds.",
        ],
    }


def _quadratic_covariance_scores(factors, contrast, alphas):
    """Full covariance losses and stable differences from alpha=1.

    Factors estimate SINGLE-BOX covariance C=G G.T. The held mean-free
    contrast supplies the covariance prediction target d d.T. With
    O=offdiag(C), the alpha-dependent loss is
    ((1-alpha)**2 * ||O||_F**2 - 2*(1-alpha)*d.T@O@d)/N**2.
    Full losses are formed as sums of squares, retaining the d d.T term.
    Zero marginal variances and alpha=0 are both admissible; no inverse or
    estimated-variance normalization enters either calculation.
    """
    factors = np.asarray(factors, dtype=float)
    contrast = np.asarray(contrast, dtype=float)
    grid = np.asarray(alphas, dtype=float)
    if (factors.ndim != 2 or min(factors.shape) < 1
            or contrast.shape != (len(factors),)
            or not np.isfinite(factors).all() or not np.isfinite(contrast).all()):
        raise ValueError("quadratic covariance scores need finite (N,B) factors and an (N,) contrast")
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
        raise ValueError("quadratic covariance-score alphas must be in [0,1]")
    n_squared = float(len(contrast) ** 2)
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = factors @ factors.T
        test_covariance = np.outer(contrast, contrast)
        diagonal_loss = np.sum((np.diag(covariance) - contrast ** 2) ** 2)
        np.fill_diagonal(covariance, 0.)
        np.fill_diagonal(test_covariance, 0.)
        coefficients = np.asarray([
            np.sum(covariance ** 2), np.sum(covariance * test_covariance)
        ]) / n_squared
        shared = 1. - grid
        deltas = shared ** 2 * coefficients[0] - 2. * shared * coefficients[1]
        scores = np.asarray([
            (diagonal_loss + np.sum((fraction * covariance - test_covariance) ** 2)) / n_squared
            for fraction in shared
        ])
    if not all(np.isfinite(values).all() for values in (scores, deltas, coefficients)):
        raise ValueError("quadratic covariance scores are not finite")
    return scores, deltas, coefficients


def _quadratic_winner(alphas, score_deltas, coefficients):
    """Choose on stable loss differences, with a scale-relative tie rule."""
    alphas = np.asarray(alphas, dtype=float)
    score_deltas = np.asarray(score_deltas, dtype=float)
    scale = max(abs(float(coefficients[0])), 2. * abs(float(coefficients[1])))
    tolerance = 64. * np.finfo(float).eps * scale
    tied = abs(score_deltas - np.min(score_deltas)) <= tolerance
    return float(np.max(alphas[tied])), float(tolerance)


def choose_quadratic_shrinkage(bias_samples, valid_mask, alphas=QUADRATIC_ALPHAS):
    """Select shrinkage with mean-free covariance prediction loss.

    Inputs contain only an outer fold's training cosmologies, with shapes
    (N,B,N_MASS,5) and (N,N_TARGETS). Each inner split holds two seeds; the remaining
    seeds set the ratio Jacobian and covariance. Required scalar targets
    0..N_REQUIRED_TARGETS-1 contribute ||C_alpha-d d.T||_F**2/N_valid**2, averaged equally over
    targets and pairs. Ratios use their absolute dimensionless units: there
    is no noisy trace or marginal-variance normalization. Larger absolute
    covariance targets can therefore contribute more to the objective.

    Conditional on the inner training data/Jacobian and independent seed
    realizations, E[d d.T]=C_true. With finite fourth moments, the expected
    loss equals ||C_alpha-C_true||_F**2/N_valid**2 plus a candidate-independent
    term. This selects a working covariance; it does not integrate its
    estimation uncertainty or demonstrate calibrated emulator coverage.

    Both full nonnegative scores and their alpha-dependent differences
    relative to alpha=1 are retained. Selection uses the latter to avoid
    cancellation against the potentially much larger d d.T constant.
    """
    samples = np.asarray(bias_samples, dtype=float)
    valid = np.asarray(valid_mask, dtype=bool)
    if samples.ndim != 4 or samples.shape[2:] != (N_MASS, 5) or samples.shape[0] < 2:
        raise ValueError(f"bias_samples must have shape (N>=2, B, {N_MASS}, 5)")
    if valid.shape != (len(samples), N_TARGETS):
        raise ValueError(f"valid_mask must have shape (N, {N_TARGETS})")
    n_box = samples.shape[1]
    if n_box < 4:
        raise ValueError("paired-seed covariance CV requires at least four seeds")
    grid = np.asarray([_alpha(value) for value in alphas], dtype=float)
    if grid.ndim != 1 or not len(grid) or len(np.unique(grid)) != len(grid):
        raise ValueError("quadratic covariance-score alpha grid must contain distinct values in [0,1]")
    grid.sort()
    targets = np.flatnonzero(valid[:, :N_REQUIRED_TARGETS].sum(axis=0) >= 2)
    if not len(targets):
        raise ValueError("covariance CV needs two valid training cosmologies in a required target")
    pair_scores, pair_deltas, pair_coefficients, pairs = [], [], [], []
    for held in combinations(range(n_box), 2):
        training = [seed for seed in range(n_box) if seed not in held]
        target_scores, target_deltas, target_coefficients = [], [], []
        for target in targets:
            selected = samples[valid[:, target]]
            factors, contrast = _pair_target_statistics(selected, training, held, target)
            scores, deltas, coefficients = _quadratic_covariance_scores(factors, contrast, grid)
            target_scores.append(scores)
            target_deltas.append(deltas)
            target_coefficients.append(coefficients)
        pair_scores.append(np.mean(target_scores, axis=0))
        pair_deltas.append(np.mean(target_deltas, axis=0))
        pair_coefficients.append(np.mean(target_coefficients, axis=0))
        pairs.append({"held_seed_indices": list(held), "training_seed_indices": training})
    pair_scores, pair_deltas, pair_coefficients = (
        np.asarray(values) for values in (pair_scores, pair_deltas, pair_coefficients))
    mean_scores = pair_scores.mean(axis=0)
    mean_deltas = pair_deltas.mean(axis=0)
    mean_coefficients = pair_coefficients.mean(axis=0)
    alpha, tolerance = _quadratic_winner(grid, mean_deltas, mean_coefficients)
    pair_winners = [_quadratic_winner(grid, delta, coefficients)
                    for delta, coefficients in zip(pair_deltas, pair_coefficients)]
    return alpha, {
        "method": "leave-two-seeds-out, mean-free quadratic covariance prediction loss",
        "alpha_grid": grid, "mean_scores": mean_scores, "pair_scores": pair_scores,
        "mean_score_deltas": mean_deltas, "pair_score_deltas": pair_deltas,
        "mean_quadratic_coefficients": mean_coefficients,
        "pair_quadratic_coefficients": pair_coefficients,
        "quadratic_coefficient_order": ["offdiag_covariance_norm_squared / N_valid**2",
                                        "d.T @ offdiag_covariance @ d / N_valid**2"],
        "selected_alpha": alpha, "pairs": pairs,
        "pair_selected_alphas": np.asarray([winner[0] for winner in pair_winners]),
        "tie_tolerance": tolerance,
        "pair_tie_tolerances": np.asarray([winner[1] for winner in pair_winners]),
        "n_training_cosmologies": len(samples), "n_seeds": n_box,
        "covariance_training_degrees_of_freedom": n_box - 3,
        "target_indices": targets, "n_valid_cosmologies_per_target": valid[:, targets].sum(axis=0),
        "score": "||C_alpha - d d.T||_F**2 / N_valid**2; equal mean across required targets and seed pairs; full d d.T constant retained",
        "score_delta": "L(alpha)-L(1) = (1-alpha)**2*A - 2*(1-alpha)*B; A=||offdiag(C)||_F**2/N_valid**2, B=d.T@offdiag(C)@d/N_valid**2",
        "contrast": "J_from_training_seeds (bias_seed_a - bias_seed_b)/sqrt(2)",
        "covariance_units": "single-box covariance, sample ddof=1; no division by ensemble box count",
        "normalization": "N_valid**2 only; absolute dimensionless ratio units; no variance-dependent weights",
        "tie_policy": "largest alpha within 64*machine_epsilon*max(abs(mean A),2*abs(mean B)) of the minimum score delta",
        "limitations": [
            "Only outer-training cosmologies may be supplied; this pure array API cannot establish model identities or IC provenance.",
            "The covariance prediction-loss identity is conditional on the estimated inner training Jacobian, independent seed realizations and finite fourth moments of their contrasts.",
            "Held seed pairs overlap; their scores are not independent trials and do not supply independent confidence intervals.",
            "Four/five seeds give only one/two inner covariance degrees of freedom; no covariance-estimation uncertainty is marginalized.",
            "Equal weights are in absolute ratio units; targets with larger absolute noise can contribute more, without variance normalization or added scale parameters.",
            "Marginal target covariance is preserved, so alpha selection tests cross-cosmology off-diagonal covariance; cross-target covariance is not scored jointly.",
            "Private factor slots are an algebraic covariance representation, not new simulated realizations; alpha=1 does not establish physical seed independence.",
            "This score changes covariance selection only; it provides no uncertainty multiplier or replacement for the original emulator acceptance gates.",
        ],
    }
