from jax import jit, grad, vmap, value_and_grad
import jax.numpy as jnp
import jax.random as jrandom
from jax.scipy.special import erf

from jax.experimental.ode import odeint
import chex
from functools import partial
from collections import defaultdict

# need to differentiate with respect to inputs later
def neural_network(x : chex.Array , parameters : dict) -> chex.Array:

    for i, (weights, bias) in enumerate(zip(parameters["weights"], parameters["bias"])):
        x = jnp.dot(weights, x) + bias
        x = relu(x)

    return x

def init_parameters(key : chex.Array, dimensions : list, scale : float = 10**-2) -> dict:
    
    parameters = defaultdict(list)
    keys = jrandom.split(key, len(dimensions))
    
    for m, n, k in zip(dimensions[:-1], dimensions[1:], keys):
        weight_key, bias_key = jrandom.split(k, 2)
        parameters["weights"].append(scale * jrandom.normal(weight_key, shape = (n, m)))
        parameters["bias"].append(scale * jrandom.normal(bias_key, shape = (n,)))

    return parameters

# need to differentiate with respect to parameters
@jit
@partial(value_and_grad, argnums = (1))
def neural_network_loss(x : chex.Array, parameters : dict, y_expt : chex.Array) -> chex.Array:

    y_pred = vmap(neural_network, (0, None))(x, parameters)
    return jnp.mean((y_pred - y_expt)**2)

# relu activation function
def relu(x : chex.Array) -> chex.Array:
    return jnp.maximum(x, 0)

def gelu(x : chex.Array) -> chex.Array:
    # Gaussian Error Linear Units activation function
    return x*(1 + erf(x/jnp.sqrt(2)))/2

# creates time series datasets
def create_dataset(key : chex.Array, time_span : chex.Array, n_expt : int) -> tuple:
    
    def dynamic(x, t):
        return jnp.array([-15.693*x[0] + 5.743*x[2] + 1.534*x[3],
                8.566*x[0],
                1.191*x[0] - 5.743*x[2],
                10.219*x[0] - 1.535*x[3]])

    key_initial = jrandom.split(key, n_expt)
    initial_conditions = vmap(lambda key : jrandom.uniform(key, minval = 1., maxval = 20., shape = (4,)))(key_initial)
    y = jnp.vstack(vmap(lambda x_init : odeint(dynamic, x_init, time_span))(initial_conditions))
    X = jnp.vstack(vmap(lambda x: jnp.column_stack((jnp.repeat(x.reshape(1, -1), len(time_span), axis = 0), time_span)))(initial_conditions))
    y_der = vmap(dynamic, (0, None))(y, time_span)
    return (X, y, y_der)

# generator of dataset
def dataloader(key : chex.Array, arrays : tuple, batch_size : int, shuffle : bool = True) -> tuple:

    dataset_size = arrays[0].shape[0]
    indices = jnp.arange(dataset_size)
    while True:
        permutation = jrandom.permutation(key, indices)
        (key, ) = jrandom.split(key, 1)
        start, end = 0, batch_size
        while end <= dataset_size:
            yield tuple(array[permutation[start:end]] for array in arrays)
            start, end = end, end + batch_size



if __name__ == "__main__":

    # concentrations and time as input and only  concentrations as output
    dimensions = [5, 10, 10, 10, 4] 
    epochs = 100
    batch_size = 32
    learning_rate = 0.001

    # initialize parameters
    key = jrandom.PRNGKey(10)
    key_params, key_dataset, key_dataloader = jrandom.split(key, 3)
    parameters = init_parameters(key_params, dimensions)

    # create time series dataset
    time_span = jnp.arange(0, 5, 0.01)
    n_expt = 2
    X, y, y_der = create_dataset(key_dataset, time_span, n_expt)

    for epoch, (X_train, y_train) in zip(range(epochs), dataloader(key_dataloader, (X, y), batch_size)):
        
        loss, grad = neural_network_loss(X_train, parameters, y_train)
        print(f"Epoch : {epoch}, Loss : {loss}")
        for key in parameters:
            parameters[key] = [param - param_grad*learning_rate for param, param_grad in zip(parameters[key], grad[key])]
    


