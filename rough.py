import jax
import jax.numpy as jnp

def loss(x):
    return jnp.mean(jnp.where(x < 2., 0., x))

jax.jit(loss)
x = jnp.arange(6.).reshape(2, -1)
print(jax.make_jaxpr(jax.jit(loss))(x[0]))
# print(jax.vmap(loss)(x))

def loss_cond(x):
    for i in range(len(x)):
        print(i)
        if x[i] < 2. :
            x = x.at[i].set(0.)
        
    return jnp.mean(x)

def amax(x):
    return jnp.mean(jnp.maximum())

jax.jit(loss_cond)
# print(jax.make_jaxpr(jax.jit(loss_cond))(x[0]))