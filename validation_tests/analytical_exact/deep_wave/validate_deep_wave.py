"""Validate deep wave propagation simulation."""

import sys
import unittest
import os
import numpy as np
import anuga
from anuga.file.netcdf import NetCDFFile

args = anuga.get_args()
indent = anuga.indent
verbose = args.verbose


class Test_results(unittest.TestCase):
    def setUp(self):
        for f in os.listdir('.'):
            if f.endswith(('.sww', '.msh', '.stdout', '.png')):
                os.remove(f)

    def test_deep_wave(self):
        if verbose:
            print()
            print(indent + 'Running simulation script')

        res = anuga.run_anuga_script('run_wave.py', args=args)
        assert res == 0, 'run_wave.py failed with return code %d' % res

        # The forced wave has an amplitude of 1 m and should cross the domain
        # unchanged, with no flow across the channel.
        fid = NetCDFFile('data_wave.sww')
        time = np.array(fid.variables['time'][:])
        stage = np.array(fid.variables['stage_c'][:], dtype=float)
        ymom = np.array(fid.variables['ymomentum_c'][:], dtype=float)
        x = np.array(fid.variables['x'][:])[fid.variables['volumes'][:]].mean(axis=1)
        fid.close()

        late = time >= 0.5 * time[-1]
        peak = np.abs(stage).max()
        far = np.abs(stage[late][:, x > 0.9 * x.max()]).max()
        cross = np.sqrt((ymom[late] ** 2).mean())

        print(indent + 'Largest stage %.3f, near the far end %.3f, '
              'rms cross-channel momentum %.3f' % (peak, far, cross))

        assert np.isfinite(ymom).all() and np.isfinite(stage).all()
        assert peak < 1.25, 'Spurious waves: largest stage %.3f' % peak
        assert cross < 0.2, 'Spurious cross-channel flow: rms %.3f' % cross
        # DE0 is known to damp this wave to about two thirds
        if args.alg != 'DE0':
            assert far > 0.9, 'Wave damped to %.3f at the far end' % far


if __name__ == '__main__':
    suite = unittest.TestLoader().loadTestsFromTestCase(Test_results)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
