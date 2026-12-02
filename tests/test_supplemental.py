import unittest
from utils.supplemental import matrix_metrics, advanced_metrics, raw_metrics, training_values, training_history, token_audit, csv_file, IMP, AUDIT
from utils.common import catalog


class SupplementalTests(unittest.TestCase):
    def test_matrix_metrics(self):
        values = matrix_metrics([[10, 0], [0, 10]])
        for key in ['micro_f1', 'macro_specificity', 'matthews_corrcoef', 'cohen_kappa']:
            self.assertAlmostEqual(values[key], 1.0)
        self.assertEqual(matrix_metrics(None), {})

    def test_rejected_catalog_entry_stays_rejected(self):
        self.assertEqual(raw_metrics({'metrics': {}}), {})
        self.assertEqual(advanced_metrics({'metrics': {}}), ({}, []))

    def test_saved_project_resources(self):
        rows = catalog()['models']
        if not rows:
            self.skipTest('No prepared project catalog')
        self.assertEqual(len(rows), 42)
        for row in rows:
            self.assertTrue(raw_metrics(row), row['id'])
            values, _ = advanced_metrics(row)
            self.assertIsNotNone(values['weighted_f1'], row['id'])
            self.assertIsNotNone(values['macro_average_precision_ovr'], row['id'])
            self.assertTrue(training_values(row), row['id'])
            if row['method'] != 'baseline':
                self.assertFalse(training_history(row).empty, row['id'])
        self.assertEqual(len(token_audit(rows)), 6)
        counts = csv_file(IMP/'tables/training_sample_counts.csv')
        self.assertEqual(counts[['original','oversample','augment']].sum().tolist(), [9817,16335,13125])
        self.assertEqual(len(csv_file(AUDIT/'experiment_inventory.csv')),36)
        self.assertEqual(len(csv_file(AUDIT/'shared_output_inventory.csv')),27)


if __name__ == '__main__':
    unittest.main()
