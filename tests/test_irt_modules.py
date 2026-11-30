import unittest
import numpy as np
from scipy.special import expit
from irt_modules import (MATRIX, BETA, rasch_loglik, person_ml, item_ml,
                         eap, icc, joint_fit, cml_fit, simulate_cat)


class TestIRT(unittest.TestCase):
    def test_rasch_probabilities_and_information(self):
        p,i=icc(0.,0.)
        self.assertAlmostEqual(float(p),.5)
        self.assertAlmostEqual(float(i),.25)
        p,i=icc(0.,0.,2.,0.)
        self.assertAlmostEqual(float(i),1.)
        self.assertAlmostEqual(float(icc(0.,0.,1.,.2)[0]),.6)

    def test_ml_and_sufficiency(self):
        x=np.array([1,1,0,1,0])
        y=np.array([0,1,1,0,1])
        eta=person_ml(x,BETA)
        self.assertAlmostEqual(eta,person_ml(y,BETA))
        self.assertAlmostEqual(np.sum(expit(eta-BETA)),3.)
        beta=item_ml(x,BETA)
        self.assertAlmostEqual(np.sum(expit(BETA-beta)),3.)
        self.assertEqual(person_ml(np.ones(5),BETA),np.inf)
        self.assertEqual(item_ml(np.ones(5),BETA),-np.inf)
        self.assertTrue(np.isfinite(eap(np.ones(5),BETA)).all())

    def test_joint_likelihood(self):
        eta,beta,ll=joint_fit(MATRIX)
        self.assertAlmostEqual(beta.sum(),0.)
        self.assertGreater(ll,rasch_loglik(MATRIX,0.,0.).sum())
        self.assertAlmostEqual(ll,rasch_loglik(MATRIX,(eta+2)[:,None],(beta+2)[None,:]).sum())

    def test_conditional_likelihood(self):
        rng=np.random.default_rng(2026)
        n=500
        ea=rng.normal(0.,1.,n)
        eb=rng.normal(1.,1.,n)
        ua=rng.random((n,5)); ub=rng.random((n,5))
        a=(ua<expit(ea[:,None]-BETA)).astype(int)
        invariant=(ub<expit(eb[:,None]-BETA)).astype(int)
        shifted=BETA.copy(); shifted[2]+=2.
        dif=(ub<expit(eb[:,None]-shifted)).astype(int)
        def statistic(b):
            ba,la,_=cml_fit(a); bb,lb,_=cml_fit(b)
            _,l0,_=cml_fit(np.vstack([a,b]))
            self.assertAlmostEqual(ba.sum(),0.)
            self.assertAlmostEqual(bb.sum(),0.)
            return 2*(la+lb-l0)
        self.assertGreater(statistic(dif),statistic(invariant))

    def test_cat(self):
        betas=np.linspace(-4.,4.,41)
        u=np.random.default_rng(42).random(41)
        a=simulate_cat(1.5,betas,u,12,True)
        b=simulate_cat(1.5,betas,u,12,False)
        self.assertEqual(len(set(a[0])),12)
        self.assertEqual(len(a[2]),13)
        self.assertEqual(len(set(b[0])),12)
        self.assertTrue(np.isfinite(a[3]).all())
        aa=dict(zip(a[0],a[1])); bb=dict(zip(b[0],b[1]))
        self.assertTrue(all(aa[i]==bb[i] for i in aa.keys()&bb.keys()))


if __name__=="__main__":
    unittest.main()
