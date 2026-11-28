"""Use the established resumable API runner with separate partial-contract files."""
import fcntl
import json
from pathlib import Path
import run_gemma_followup as runner

OUT = Path(__file__).resolve().parents[1] / 'evidence/gemma_partial_contract_followup'


if __name__ == '__main__':
    with (OUT / 'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert json.loads((OUT / 'contract_validation.json').read_text())['passed']
        assert json.loads((OUT / 'harness_calibration.json').read_text())['passed']
        runner.OUT = OUT
        runner.main()
