"""Continue a run that stopped, with save_restart and load_restart.

Run it, stop it with Ctrl+C at any time, and run it again: it carries on from
the last yield. Delete channel.restart to start again from the beginning.
"""

import os

import anuga

NAME = 'channel'
RESTART = NAME + '.restart'


def build_domain():
    domain = anuga.rectangular_cross_domain(200, 100, len1=100.0, len2=50.0)
    domain.set_name(NAME)
    domain.set_quantity('elevation', lambda x, y: -0.01 * x)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('stage', expression='elevation')
    wall = anuga.Reflective_boundary(domain)
    outlet = anuga.Transmissive_boundary(domain)
    domain.set_boundary({'left': wall, 'right': outlet,
                         'top': wall, 'bottom': wall})
    anuga.Inlet_operator(domain, [[5.0, 10.0], [5.0, 40.0]], Q=10.0)
    return domain


domain = build_domain()

if os.path.exists(RESTART):
    # Each part of the run has its own .sww file.
    part = 2
    while os.path.exists('%s_part_%d.sww' % (NAME, part)):
        part += 1
    domain.set_name('%s_part_%d' % (NAME, part))
    print('Continuing from t = %.1f s' % domain.load_restart(RESTART))

for t in domain.evolve(yieldstep=10.0, finaltime=600.0):
    domain.print_timestepping_statistics()
    domain.save_restart(RESTART)
