"""Offline evaluation on paired rollouts. Training never imports this module."""
import numpy as np

from .dynamics import ACTIONS, OBS, context, episode, plan, step


def bank(trainer, count=256, stream=41):
    rng = np.random.default_rng(np.random.SeedSequence([trainer.config.seed, stream]))
    states = np.empty((count, 64))
    lengths = np.empty(count, dtype=int)
    schedules = []
    for index in range(count):
        states[index] = rng.normal(0, 0.01, 64)
        lengths[index] = rng.integers(64, 129)
        schedules.append(rng.integers(ACTIONS, size=lengths[index]))
    observations = np.empty((count, 4, 8))
    for index in range(lengths.max()):
        active = np.flatnonzero(lengths > index)
        x = states[active]
        actions = np.array([schedules[item][index] for item in active])
        for action in np.unique(actions):
            mask = actions == action
            x[mask] = step(x[mask], action, trainer.weights, trainer.config)
        for tick in range(2, 9):
            x = step(x, 0, trainer.weights, trainer.config)
            if tick >= 5:
                observations[active, tick - 5] = x[:, OBS]
        states[active] = x
    return states, np.stack([context(obs, np.zeros(3, dtype=int)) for obs in observations])


def branches(trainer, states):
    values = []
    for action in range(ACTIONS):
        x = states
        for tick in range(1, 9):
            x = step(x, action if tick == 1 else 0, trainer.weights, trainer.config)
            if tick == 2:
                early = x[:, OBS] - states[:, OBS]
        values.append(np.stack((early, x[:, OBS] - states[:, OBS]), axis=1))
    return np.stack(values, axis=1)


def measurements(trainer, states, contexts, actual=None, predicted=None):
    rng = np.random.default_rng(np.random.SeedSequence([trainer.config.seed, 42]))
    if actual is None:
        actual = branches(trainer, states)
    if predicted is None:
        predicted = trainer.predict(contexts)
    normalized = actual / trainer.scale
    effects = normalized[:, 1:] - normalized[:, :1]
    estimates = (predicted[:, 1:] - predicted[:, :1]) / trainer.scale
    denominator = (effects**2).sum(axis=(0, 1, 3))
    error = ((effects - estimates)**2).sum(axis=(0, 1, 3))
    q = [float(1 - e / d) if d > 1e-12 else None for e, d in zip(error, denominator)]
    errors, random_errors = [], []
    for outcomes, guesses in zip(normalized[:, :, 1], predicted[:, :, 1] / trainer.scale[1]):
        choices = rng.choice(ACTIONS, 12, replace=False)
        goal = outcomes[choices[0]]
        rng.shuffle(choices)
        selected = choices[np.argmin(np.linalg.norm(guesses[choices] - goal, axis=1))]
        errors.append(np.linalg.norm(outcomes[selected] - goal))
        random_errors.append(np.linalg.norm(outcomes[choices] - goal, axis=1).mean())
    amplitudes = np.sqrt(np.mean((actual[:, 1:] - actual[:, :1])**2, axis=(0, 1, 3)))
    covariance = np.linalg.eigvalsh(np.cov(states, rowvar=False)).clip(0)
    top_action = np.linalg.norm(effects[:, :, 1], axis=2).argmax(axis=1)
    scalar = plan(states[0], (top_action[0] + 1,), trainer.weights, trainer.config)
    np.testing.assert_allclose(scalar[OBS] - states[0, OBS], actual[0, top_action[0] + 1, 1], atol=1e-13)
    return dict(q=q, q_denominator=denominator.tolist(), q_squared_error=error.tolist(),
                effect_rms=amplitudes.tolist(), goal_error=float(np.mean(errors)),
                random_error=float(np.mean(random_errors)), saturation=float(np.mean(np.abs(states) > 0.95)),
                effective_rank=float(covariance.sum()**2 / (covariance @ covariance)) if covariance @ covariance else None)


def visited(trainer, count=256):
    """Generate fresh policy continuations on an isolated checkpoint, with fixed weights."""
    import copy

    clone = copy.deepcopy(trainer)
    tape = clone.phase_tied_actions
    if tape is not None:
        clone.phase_tied_actions = np.resize(tape, clone.n + 5 * count + 8)
    states, contexts = [], []
    for index in range(5 * count + 8):
        c = context(*clone.memory)
        guesses = clone.predictor.predict(clone.candidate_inputs(c)[0])
        action, _, _ = clone.select(c, guesses)
        if index >= 8 and (index - 8) % 5 == 0:
            states.append(clone.x.copy())
            contexts.append(c)
        clone.x, clone.memory, _ = episode(clone.x, action, clone.weights, clone.config)
        clone.n += 1
    return np.array(states), np.array(contexts)
