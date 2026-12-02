import unittest
from utils.common import catalog
from utils.supplemental import (baseline_recovery, training_history, training_values,
                                advanced_metrics, training_missing_label, TRAINING)


class BaselineRecoveryTests(unittest.TestCase):
    def test_recovered_summaries(self):
        rows = catalog()['models']
        if not rows:
            self.skipTest('No catalog')
        self.assertEqual(len(rows), 42)
        for row in rows:
            self.assertFalse(training_history(row).empty, row['id'])
            self.assertIsNotNone(advanced_metrics(row)[0]['validation_accuracy'], row['id'])
            self.assertIsNotNone(training_values(row)['epochs_completed'], row['id'])
            self.assertIsNotNone(training_values(row)['model_files_mb'], row['id'])
            if row['method'] == 'baseline':
                for key in ('peak_gpu_memory_mb','elapsed_minutes_this_session'):
                    self.assertEqual(training_missing_label(row,key), 'Not recorded')
                self.assertEqual(training_missing_label(row,'total_parameters'), 'Unavailable')
                if row['architecture'] != 'BioMedBERT-LoRA':
                    recovery = baseline_recovery(row)
                    self.assertEqual(len(recovery['history']),3)
                    self.assertAlmostEqual(recovery['baseline_validation_macro_f1'], row['metrics']['validation_macro_f1'])
                    self.assertEqual(recovery['best_epoch'], 2 if row['architecture']=='MobileBERT' else 3)

if __name__ == '__main__':
    unittest.main()
