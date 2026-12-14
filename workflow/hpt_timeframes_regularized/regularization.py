"""Quadratic regularization on the phase log-amplitude standard deviations."""

from functools import partial


def penalized_objective(theta, spec, counts, proposal, *, objective, decode, strength):
    loss, gradient = objective(theta, spec, counts, proposal)
    parameters = decode(theta, spec)
    free = spec.free_tau()
    tau = parameters["tau"][free]
    gradient[4 * spec.K:4 * spec.K + spec.n_tau] += strength * tau * parameters["dtau"][free]
    return loss + 0.5 * strength * (tau @ tau), gradient


def install_objective(namespace, strength):
    namespace["objective"] = partial(
        penalized_objective, objective=namespace["objective"],
        decode=namespace["decode"], strength=strength,
    )
