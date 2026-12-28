"""Technical tests only. No participant data or study outputs are used or written."""
import unittest
from core import verify_archive,schema,CFG,CANDIDATE,official,read,rotation,ontology,tables,build_donor_robust_facility_order
import numpy as np
from scipy import sparse
import outcomes as ev

class ContractTests(unittest.TestCase):
    def test_unchanged(self):
        self.assertGreater(verify_archive(),10)
        self.assertAlmostEqual(ev.BUDGET[-1],.80)
    def test_donors(self):
        donors=[f'd{i%40}' for i in range(2000)]
        sched,_=schema.donor_schedule(CANDIDATE,tuple(donors),4,CFG['donor_order_seed'])
        q=[d['donor_id'] for d in sched if d['role']=='query']
        self.assertEqual(sorted(q),sorted(set(donors)))
    def test_rare_eligibility(self):
        y=np.array(['R']*30+['U']*30+['C']*1440)
        donors=np.array(['a','b','c']*10+['a']*30+['b']*1440)
        self.assertEqual(ev.targets(y,donors),(['R'],['C']))
    def test_distinct(self):
        m=np.array([[1,0],[1,0],[1,0],[0,0]],dtype=bool)
        a,b=ev.first_second(m,np.array(['x','x','y','z']),np.arange(4))
        self.assertEqual(a.tolist(),[1,5])
        self.assertEqual(b.tolist(),[3,5])
    def test_fair_cap_and_hit(self):
        size=np.array([3,5,12,10,10,10,10,10,10,10,10])
        y=np.repeat(np.array(['R','R','R']+['C']*8),size)
        y[8:15]='C'
        g=np.repeat(np.arange(len(size)),size)
        m=ev.hits(y,g,size,['R','C'])
        self.assertFalse(m[0,0])
        self.assertTrue(m[1,0])
        self.assertFalse(m[2,0])
        v,_=ev.stats(np.arange(len(size)),np.repeat('x',len(size)),size,m,['R','C'],1)
        self.assertEqual(v['slots'],3)
        self.assertEqual(v['within_cap_cells'],20)
        self.assertEqual(v['two_donor20'],0)
    def test_auc(self):
        self.assertAlmostEqual(ev.auc(np.array([1,2,3,15,30,58,59,88,118,294,294]),293),.69602272727,places=4)
    def test_stop(self):
        def entry(x,y):return dict(rare_auc=x,common_auc=y,two_donor_auc=.1,rare_cell_cap20=.2,rare_skip_small20=.2)
        f={m:entry(.25,.7) for m in (*ev.ALT,'FacilityLocation')}
        f['scRIVE']=entry(.35,.7)
        self.assertTrue(ev.decision([f]*4)['allow_protein'])
        f[ev.ALT[0]]=entry(.4,.71)
        self.assertFalse(ev.decision([f]*4)['allow_protein'])
        f[ev.ALT[0]]=entry(.4,.61)
        self.assertTrue(ev.decision([f]*4)['allow_protein'])
    def test_selector(self):
        # Check the unchanged wrappers with anonymous artificial integer matrices.
        official.configure_state_gate()
        ob=ontology()
        cfg=read(official.EXECUTION_CONFIG)
        rng=np.random.default_rng(53)
        size=8000
        x=sparse.random(3*size,2100,density=.035,format='csr',random_state=rng)
        x.data=np.ceil(x.data*4)
        refs=sorted(set(v['node'] for v in tables().values() if v['node']))[:15]
        donors=[f'd{i//800}' for i in range(size*3)]
        state=official.state_builder.build_outcome_blind_selector_state_v3(
            x,[f'g{i}' for i in range(x.shape[1])],['reference']*size+['calibration']*size+['query']*size,
            donors,{i:refs[i%15] for i in range(size)},ob,representation_config=cfg['representation'],
            method_config=read(official.METHOD_CONFIG),execution_config=cfg)
        g=sorted(state.review_inputs.groups,key=lambda z:z.group_id)
        self.assertEqual(set(a.group_id for a in g),set(a.group_id for a in state.semantic_plan.groups))
        _,cert,_,plans=official.build_comparator_plans(g,sorted(state.review_inputs.eligible_group_ids),read(official.SELECTOR_CONFIG))
        self.assertTrue(cert['all_groups_emitted_once'])
        self.assertEqual(len(plans),106)
        p=np.square(np.asarray([a.representation for a in g]))
        ids=tuple(a.group_id for a in g);owners=tuple(a.donor_id for a in g)
        sizes=np.array([a.group_size for a in g])
        for method in ev.ALT[:2]:
            self.assertEqual(set(rotation(method,p,sizes,ids,owners)),set(ids))
        plan=build_donor_robust_facility_order(p,sizes,ids,owners,neighbor_count=32,rarity_exponent=0.,
            global_class_weight=.375,donor_class_weight=0.)
        self.assertEqual(len(plan.order_indices),len(g))
if __name__=='__main__':unittest.main(verbosity=2)
