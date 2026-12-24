"""Generate and audit independent radial transport teacher trajectories."""
import json
from pathlib import Path
import numpy as np
import standalone_transport as physical

OUT = Path(__file__).resolve().parents[1]/'coursework2'
POWERS = (17,18,19,20,21,22,23)


def main():
    base_heating = physical.HEATING.copy()/20
    audits = {}
    for power in POWERS:
        physical.HEATING[:] = base_heating*power
        results = [physical.solve(cap) for cap in (0.5,0.25,0.125)]
        coarse_mid = physical.compare(results[0][1],results[1][1])
        mid_fine = physical.compare(results[1][1],results[2][1])
        final = physical.compare(results[1][1][-1:],results[2][1][-1:])
        if max(*coarse_mid.values(),*mid_fine.values(),*final.values()) >= 0.01:
            raise RuntimeError(f'Time refinement failed at {power} MW')
        t, profiles, _ = results[-1]
        source = OUT/f'teacher_{power}MW.npz'
        np.savez_compressed(source,t_s=t,profiles=profiles,rho=physical.CENTERS/physical.MINOR_RADIUS)
        audits[power] = dict(power_MW=power, complete=True, verified=True, coarse_medium=coarse_mid,
                             medium_fine=mid_fine, terminal_medium_fine=final,
                             statistics=[row[2] for row in results], artifact=source.name)
        print('TEACHER_READY',power,max(mid_fine.values()),flush=True)
    (OUT/'teacher_audits.json').write_text(json.dumps(audits,indent=2))


if __name__=='__main__':
    main()
