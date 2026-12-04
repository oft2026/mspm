from pathlib import Path
import tempfile
import unittest

from mspm.artifacts import ArtifactStore


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = ArtifactStore(self.root/'artifacts')
        self.payload = self.root/'value'
        self.payload.write_bytes(b'weights-v1')

    def publish(self, kind, name, signature='one', parents=()):
        result = self.store.register(kind,name,{'payload':self.payload},
                                     {'inference_signature':signature},parents)
        self.store.promote(result)
        return result

    def test_idempotency_immutable_integrity_and_candidate_registration(self):
        first = self.publish('eam','A')
        again = self.store.register('eam','A',{'payload':self.payload},{'inference_signature':'one'})
        self.assertEqual(first,again)
        self.payload.write_bytes(b'weights-v2')
        candidate = self.store.register('eam','A',{'payload':self.payload},{'inference_signature':'two'})
        self.assertEqual(self.store.active('eam','A'),first)
        self.assertNotEqual(first,candidate)
        self.store.path(candidate,'payload').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'integrity'):
            self.store.promote(candidate)
        self.assertEqual(self.store.active('eam','A'),first)

    def test_impact_ignores_transfer_parent_and_preserves_historical_graph(self):
        a = self.publish('eam','A')
        d = self.publish('eam','D',parents=[(a,'transfer_from')])
        sa = self.publish('signal','A',parents=[(a,'generated_with')])
        sd = self.publish('signal','D',parents=[(d,'generated_with')])
        da = self.publish('dataset','portfolio_a',parents=[(sa,'constructed_from'),(sd,'constructed_from')])
        db = self.publish('dataset','portfolio_b',parents=[(sa,'constructed_from')])
        ma = self.publish('sam','portfolio_a',parents=[(da,'trained_on')])
        mb = self.publish('sam','portfolio_b',parents=[(db,'trained_on')])
        baseline_impact = self.store.impact('D')
        self.assertEqual({x['name'] for x in baseline_impact['dependents']},{'D','portfolio_a'})
        self.assertEqual(baseline_impact['affected'],[])
        self.payload.write_bytes(b'd-new')
        d2 = self.store.register('eam','D',{'payload':self.payload},{'inference_signature':'two'},[(d,'resumed_from')])
        impact = self.store.impact('D',d2)
        self.assertEqual({x['name'] for x in impact['affected']},{'D','portfolio_a'})
        self.store.promote(d2)
        self.assertTrue(self.store.stale_reasons(ma))
        self.assertFalse(self.store.stale_reasons(mb))
        self.assertEqual(self.store.get(da)['dependencies'][0]['id'] in {sa,sd},True)
        self.payload.write_bytes(b'a-new')
        a2 = self.store.register('eam','A',{'payload':self.payload},{'inference_signature':'two'})
        impacted = self.store.impact('A',a2)
        self.assertEqual({x['name'] for x in impacted['affected']},{'A','portfolio_a','portfolio_b'})
        self.store.promote(a2)
        # D's own weights remain valid despite a superseded transfer foundation.
        self.assertFalse(self.store.stale_reasons(d2))

    def test_optimizer_only_versions_do_not_invalidate_inference(self):
        a = self.publish('eam','A')
        signal = self.publish('signal','A',parents=[(a,'generated_with')])
        self.payload.write_bytes(b'different-training-state-same-inference')
        equivalent = self.store.register('eam','A',{'payload':self.payload},{'inference_signature':'one'})
        self.store.promote(equivalent)
        self.assertEqual(self.store.impact('A')['affected'],[])
        self.assertEqual(self.store.stale_reasons(signal),[])
