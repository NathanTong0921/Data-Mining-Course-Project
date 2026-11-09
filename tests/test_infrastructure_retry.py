import unittest
from project.retry_robustness_infrastructure import eligible_error


class InfrastructureRetryTests(unittest.TestCase):
    def test_only_explicit_handshake_permissions_are_eligible(self):
        diag={'status':'fallback_original','fallback_reason':'tree_worker_error',
              'error':"PermissionError: Permission denied: 'worker/ready.json'"}
        self.assertIsNotNone(eligible_error(diag))
        diag['error']="PermissionError: Permission denied: 'secret.txt'"
        self.assertIsNone(eligible_error(diag))

    def test_algorithm_timeout_and_partial_never_retry(self):
        for status in ['partial_target_realization','repaired']:
            self.assertIsNone(eligible_error({'status':status,'error':'PermissionError ready.json'}))
        self.assertIsNone(eligible_error({'status':'fallback_original','fallback_reason':'tree_worker_repair_timeout'}))

    def test_worker_go_file_permission_error_is_recognized(self):
        diag={'status':'fallback_original','fallback_reason':'tree_worker_worker_failed'}
        self.assertIsNotNone(eligible_error(diag,'PermissionError: denied worker/go.json'))
        self.assertIsNone(eligible_error(diag,'RuntimeError: algorithm exception'))


if __name__=='__main__':
    unittest.main()
