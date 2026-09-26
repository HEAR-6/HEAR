"""Recompute the paper's SpeakBench results using shared preference statistics."""
from pathlib import Path
import importlib.util
import sys

SHARED = Path(__file__).resolve().parents[1] / 'common/response_preference'
sys.path.insert(0, str(SHARED))
spec = importlib.util.spec_from_file_location('hear_response_preference_statistics', SHARED / 'recompute.py')
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)
main = shared.main


if __name__ == '__main__':
    main(default_dataset='speakbench')
