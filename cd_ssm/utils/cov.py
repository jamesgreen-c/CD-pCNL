import jax.numpy as jnp


def wiener_covariance(dt, mesh):
    """
    Discretised Wiener covariance matrix on [0, dt].

    C[i, j] = min(t_i, t_j)
    C = dt / (mesh - 1) * [[ 0 0 0 0 ... ]]
             [[ 0 1 1 1 ... ]]
             [[ 0 1 2 2 ... ]]
             [[ ...     ... ]]

    Shape: (mesh, mesh)
    """
    ts = jnp.linspace(0.0, dt, mesh)
    return jnp.minimum(ts[:, None], ts[None, :])


def covariance_product(grad, dt):
    """
    Apply the Wiener covariance without constructing a (mesh, mesh) matrix.

    C = h L L.T on the non-zero time points, where L is lower triangular
    with unit entries on and below the diagonal.
    """
    h = dt / (grad.shape[-2] - 1)
    tail = jnp.cumsum(grad[..., :0:-1, :], axis=-2)[..., ::-1, :]
    product = h * jnp.cumsum(tail, axis=-2)
    return jnp.concatenate((jnp.zeros_like(grad[..., :1, :]), product), axis=-2)
