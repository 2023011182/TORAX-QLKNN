"""Differentiable finite-volume student for the standalone transport experiment."""
import numpy as np
import jax
import jax.numpy as jnp
import standalone_transport as physical

jax.config.update('jax_enable_x64', True)
DT = 0.005
INTERVAL_STEPS = round(2 / DT)
VOLUMES = jnp.asarray(physical.VOLUMES)
AREAS = jnp.asarray(physical.AREAS[1:])
DISTANCE = jnp.asarray(physical.DISTANCE)
HEATING_PER_MW = jnp.asarray(physical.HEATING / (20*physical.ENERGY_UNIT))
FUELING = jnp.asarray(physical.FUELING)


def edge(time):
    density = 10*(0.3+0.4*time/80)*(3+7.5*time/80)/(np.pi*physical.MINOR_RADIUS**2)
    return jnp.array([1.0,1.0,density])


def features(state, time):
    right = jnp.concatenate((state[1:],edge(time)[None]),axis=0)
    face = (state+right)/2
    drive = -physical.MAJOR_RADIUS*(right[:,:2]-state[:,:2])/(DISTANCE[:,None]*face[:,:2])
    return drive,face


def analytic(drive):
    excess = jnp.maximum(drive-jnp.array([3.,4.]),0)
    chi = jnp.array([.30,.45])+.16*excess**2/(1+excess)
    return jnp.concatenate((chi,(.12+.2*chi.mean(axis=-1))[...,None]),axis=-1)


def mlp(params, drive):
    x = jnp.arcsinh(drive/5)
    for weight, bias in params[:-1]:
        x = jax.nn.silu(x@weight+bias)
    weight,bias = params[-1]
    return jax.nn.softplus(x@weight+bias)*jnp.array([1.,1.,.3])+.01


def implicit(rhs, mass, outgoing, incoming, right_bc, dt):
    dt_per_volume = dt/VOLUMES
    incoming_left = jnp.concatenate((jnp.zeros(1),incoming[:-1]))
    outgoing_left = jnp.concatenate((jnp.zeros(1),outgoing[:-1]))
    lower = -dt_per_volume*outgoing_left
    upper = (-dt_per_volume*incoming).at[-1].set(0)
    diagonal = mass+dt_per_volume*(outgoing+incoming_left)
    numerator = rhs.at[-1].add(dt_per_volume[-1]*incoming[-1]*right_bc)
    return jax.lax.linalg.tridiagonal_solve(lower,diagonal,upper,numerator[:,None])[:,0]


def step(params, state, t, power, dt, closure=mlp):
    drive,face = features(state,t+dt)
    coefficients = closure(params,drive)
    target = edge(t+dt)
    density = state[:,2]
    conductance = AREAS*coefficients[:,2]/DISTANCE
    next_density = implicit(density+dt*FUELING,jnp.ones_like(density),conductance,conductance,target[2],dt)
    right_density = jnp.concatenate((next_density[1:],target[2:]))
    particle_flow = conductance*(next_density-right_density)
    diffusion = AREAS[:,None]*face[:,2,None]*coefficients[:,:2]/DISTANCE[:,None]
    outgoing = diffusion+particle_flow[:,None]/2
    incoming = diffusion-particle_flow[:,None]/2
    exchange = .16*density*(state[:,1]-state[:,0])
    sources = jnp.stack((exchange,HEATING_PER_MW*power-exchange),axis=1)+FUELING[:,None]*.1
    rhs = density[:,None]*state[:,:2]+dt*sources
    next_temperature = jax.vmap(implicit,in_axes=(1,None,1,1,0,None),out_axes=1)(rhs,next_density,outgoing,incoming,target[:2],dt)
    return jnp.concatenate((next_temperature,next_density[:,None]),axis=1)


def interval(params, state, time, power, closure=mlp, dt=DT, count=INTERVAL_STEPS):
    def evolve(x,index):
        return step(params,x,time+index*dt,power,dt,closure),None
    return jax.lax.scan(evolve,state,jnp.arange(count))[0]


def rollout(params, initial, power, closure=mlp, dt=DT, count=INTERVAL_STEPS):
    def evolve(state,time):
        new=interval(params,state,time,power,closure,dt,count)
        return new,new
    return jax.lax.scan(evolve,initial,2*jnp.arange(40,dtype=float))[1]
