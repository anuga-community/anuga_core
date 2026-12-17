"""Automatic verification of ANUGA flows.
See functions exercised by this wrapper for more details
"""

import sys
import unittest
import os
import numpy
import anuga

args = anuga.get_args()


indent = anuga.indent

verbose = args.verbose

class Test_results(unittest.TestCase):
    def setUp(self):
        for file in os.listdir('.'):    
            if file.endswith('.stdout') or\
                    file.endswith('.sww') or\
                    file.endswith('.msh') or\
                    file.endswith('.png'):
                os.remove(file)
                
        
    def tearDown(self):
        pass

    def test_dam_break_dry(self):
    

        if verbose:
            print()
            print(indent+'Running simulation script')

        s = 'numerical_dam_break_dry.py'
        res = anuga.run_anuga_script(s,args=args)

        # Test that script runs ok
        assert res == 0


        if verbose:
            print(indent+'Testing accuracy')
            
        import anuga.utilities.plot_utils as util
        import analytical_dam_break_dry as analytic

        p_st = util.get_output('dam_break.sww')
        p2_st=util.get_centroids(p_st)

        v = p2_st.y[10]
        v2=(p2_st.y==v)


        # numerical_dam_break_dry.py: 10 m upstream, a dry bed downstream.
        # The exact solver needs a positive downstream depth; 1e-9 m is dry.
        h0 = 1.0e-9
        h1 = 10.0

        # calculate analytic values at various time slices
        h10,u10 = analytic.vec_dam_break(p2_st.x[v2], p2_st.time[10], h0=h0, h1=h1)
        h50,u50 = analytic.vec_dam_break(p2_st.x[v2], p2_st.time[50], h0=h0, h1=h1)
        h100,u100 = analytic.vec_dam_break(p2_st.x[v2], p2_st.time[100], h0=h0, h1=h1)


        #Test stages
        # Calculate L^1 error at times corrsponding to slices 10, 50 and 100
        eh10 = numpy.sum(numpy.abs(p2_st.stage[10,v2]-h10))/numpy.sum(numpy.abs(h10))
        eh50 = numpy.sum(numpy.abs(p2_st.stage[50,v2]-h50))/numpy.sum(numpy.abs(h50))
        eh100 = numpy.sum(numpy.abs(p2_st.stage[100,v2]-h100))/numpy.sum(numpy.abs(h100))

        print() 
        print(indent+'Errors in stage: ', eh10, eh50, eh100)


        #Test xmomenta
        # Calculate L^1 error at times corrsponding to slices 10, 50 and 100
        euh10 = numpy.sum(numpy.abs(p2_st.xmom[10,v2]-u10*h10))/numpy.sum(numpy.abs(u10*h10))
        euh50 = numpy.sum(numpy.abs(p2_st.xmom[50,v2]-u50*h50))/numpy.sum(numpy.abs(u50*h50))
        euh100 = numpy.sum(numpy.abs(p2_st.xmom[100,v2]-u100*h100))/numpy.sum(numpy.abs(u100*h100))

        print(indent+'Errors in xmomentum: ', euh10, euh50, euh100)

        #Test xvelocity
        # Calculate L^1 error at times corrsponding to slices 10, 50 and 100
        eu10 = numpy.sum(numpy.abs(p2_st.xvel[10,v2]-u10))/numpy.sum(numpy.abs(u10))
        eu50 = numpy.sum(numpy.abs(p2_st.xvel[50,v2]-u50))/numpy.sum(numpy.abs(u50))
        eu100 = numpy.sum(numpy.abs(p2_st.xvel[100,v2]-u100))/numpy.sum(numpy.abs(u100))

        print(indent+'Errors in xvelocity: ', eu10, eu50, eu100)


        # Tolerances about 3x the worst of DE0, DE1, DE2 and DE_ader2
        # (stage ~0.1%; the velocity error at early times is at the dry front).
        for name, err, tol in [('stage t10', eh10, 0.005), ('stage t50', eh50, 0.005),
                               ('stage t100', eh100, 0.005),
                               ('xmom t10', euh10, 0.05), ('xmom t50', euh50, 0.02),
                               ('xmom t100', euh100, 0.01),
                               ('xvel t10', eu10, 0.4), ('xvel t50', eu50, 0.15),
                               ('xvel t100', eu100, 0.01)]:
            assert err < tol, 'Relative L^1 error in %s %g greater than %g' % (name, err, tol)
 



#-------------------------------------------------------------
if __name__ == '__main__':
    suite = unittest.TestLoader().loadTestsFromTestCase(Test_results)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
