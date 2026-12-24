"""Conservative one-dimensional, three-field transport reference in SI units."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

OUT = Path(__file__).resolve().parents[1] / 'standalone20'
CELLS = 25
MAJOR_RADIUS = 6.2
MINOR_RADIUS = 2.0
OUTER_RADIUS = 0.9 * MINOR_RADIUS
POWER_W = 20e6
EV_J = 1.602176634e-19
ENERGY_UNIT = 1.5 * 1e19 * 1e3 * EV_J
FACES = np.linspace(0, OUTER_RADIUS, CELLS + 1)
CENTERS = (FACES[:-1] + FACES[1:]) / 2
WIDTH = FACES[1] - FACES[0]
VOLUMES = 2*np.pi**2 * MAJOR_RADIUS * np.diff(FACES**2)
AREAS = 4*np.pi**2 * MAJOR_RADIUS * FACES
DISTANCE = np.r_[np.full(CELLS-1, WIDTH), WIDTH/2]
HEATING = np.exp(-(CENTERS/0.55)**2)
HEATING *= POWER_W / np.dot(VOLUMES, HEATING)
FUELING = np.exp(-((CENTERS-1.4)/0.28)**2)
FUELING *= 5e20 / (1e19*np.dot(VOLUMES, FUELING))
SPARSITY = lil_matrix((3*CELLS, 3*CELLS), dtype=bool)
for i in range(CELLS):
    SPARSITY[3*i:3*i+3, 3*max(0,i-1):3*min(CELLS,i+2)] = True
SPARSITY = SPARSITY.tocsr()


def edge(time):
    current_ma = 3.0 + (10.5-3.0)*time/80
    greenwald_fraction = 0.30 + (0.70-0.30)*time/80
    density = 10 * greenwald_fraction * current_ma / (np.pi*MINOR_RADIUS**2)
    return np.array([density, 1.0, 1.0])


def initial_state():
    shape = 1 - (CENTERS/OUTER_RADIUS)**2
    density, ion, electron = edge(0)[:,None] + np.array([1.4, 5.0, 5.0])[:,None]*shape
    return np.column_stack((density,density*ion,density*electron)).ravel()


def rhs(time, state):
    u = state.reshape(CELLS,3)
    interior = np.column_stack((u[:,0], u[:,1:]/u[:,0,None]))
    right = np.vstack((interior[1:],edge(time)))
    face = (interior+right)/2
    gradient = (right-interior)/DISTANCE[:,None]
    drive = -MAJOR_RADIUS*gradient[:,1:]/face[:,1:]
    excess = np.maximum(drive-np.array([3.0,4.0]),0)
    chi = np.array([0.30,0.45])+0.16*excess**2/(1+excess)
    diffusivity = 0.12+0.2*chi.mean(axis=1)
    particle = -diffusivity*gradient[:,0]
    heat = -face[:,0,None]*chi*gradient[:,1:]+particle[:,None]*face[:,1:]
    outflow = np.vstack((np.zeros((1,3)), AREAS[1:,None]*np.column_stack((particle,heat))))
    flux_divergence = np.diff(outflow,axis=0)/VOLUMES[:,None]
    exchange = 0.16*u[:,0]*(interior[:,2]-interior[:,1])
    sources = np.column_stack((FUELING,exchange+FUELING*0.1,
                               HEATING/ENERGY_UNIT-exchange+FUELING*0.1))
    return (sources-flux_divergence).ravel()


def solve(max_step):
    result = solve_ivp(rhs,(0,80),initial_state(),method='Radau',max_step=max_step,
                       rtol=2e-7,atol=2e-9,jac_sparsity=SPARSITY,dense_output=True)
    if not result.success or result.t[-1] != 80:
        raise RuntimeError(result.message)
    times = np.linspace(0,80,321)
    states = result.sol(times).T.reshape(len(times),CELLS,3)
    profiles = np.concatenate((states[:,:,1:]/states[:,:,0,None],states[:,:,0,None]),axis=2)
    if not np.all(np.isfinite(profiles)&(profiles>0)):
        raise RuntimeError('Non-finite or non-positive evaluated profiles')
    return times,profiles,dict(steps=len(result.t)-1,max_accepted_step=float(np.max(np.diff(result.t))),rhs_calls=result.nfev)


def compare(approx, reference):
    weights = VOLUMES / VOLUMES.sum()
    rms = np.sqrt(np.mean(np.einsum('trv,r->tv',(approx-reference)**2,weights),axis=0))
    scale = np.sqrt(np.mean(np.einsum('trv,r->tv',reference**2,weights),axis=0))
    return dict(zip(('T_i','T_e','n_e'),(rms/scale).tolist()))


def main():
    OUT.mkdir(exist_ok=True)
    caps = (0.5,0.25,0.125)
    results = [solve(cap) for cap in caps]
    first = compare(results[0][1],results[1][1])
    second = compare(results[1][1],results[2][1])
    final = compare(results[1][1][-1:],results[2][1][-1:])
    accepted = max(*first.values(),*second.values(),*final.values()) < 0.01
    report = dict(verified=accepted, reference_kind='independent_reduced_finite_volume_model',
                  solver='scipy Radau', assumption='circular fixed torus, fuelling and pedestal prescribed, phenomenological critical-gradient closure',
                  power_MW=20, duration_s=80, radial_cells=CELLS,
                  heating_integral_W=float(VOLUMES@HEATING), step_cap_s=caps,
                  step_statistics=[row[2] for row in results],
                  metric='shell-volume weighted space-time relative RMSE',
                  relative_tolerance=0.01, coarse_medium=first, medium_fine=second, terminal_medium_fine=final)
    (OUT/'convergence.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    if not accepted:
        raise RuntimeError('Time refinement failed')
    times, profiles, _ = results[-1]
    indices = np.arange(0,len(times),8)
    output = OUT/'reference_20MW_80s.npz'
    np.savez_compressed(output,t_s=times[indices],rho=CENTERS/MINOR_RADIUS,
                        T_i_keV=profiles[indices,:,0],T_e_keV=profiles[indices,:,1],
                        n_e_m3=profiles[indices,:,2]*1e19,volume_m3=VOLUMES)
    with np.load(output) as data:
        assert data['T_i_keV'].shape==(41,CELLS) and data['t_s'][-1]==80
    print('REFERENCE_READY',output,flush=True)


if __name__ == '__main__':
    main()
