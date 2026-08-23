import unittest
from unittest import mock

import torch

from loco.memory import finish_peak_memory_measurement


class MemoryHelperTest(unittest.TestCase):
    @mock.patch("torch.cuda.get_device_properties")
    @mock.patch("torch.cuda.max_memory_reserved")
    @mock.patch("torch.cuda.max_memory_allocated")
    @mock.patch("torch.cuda.synchronize")
    def test_exact_peaks_and_aggregates(
        self, synchronize, max_allocated, max_reserved, get_properties
    ):
        max_allocated.side_effect = [2**30, 2 * 2**30]
        max_reserved.side_effect = [3 * 2**30, 4 * 2**30]
        get_properties.return_value.name = "test device"
        report = finish_peak_memory_measurement([0, 1])
        self.assertEqual(report["max_per_device_peak_reserved_bytes"], 4 * 2**30)
        self.assertEqual(report["sum_of_device_peak_reserved_bytes"], 7 * 2**30)
        self.assertEqual(report["per_device"][0]["peak_allocated_gib"], 1.0)
        self.assertEqual(synchronize.call_count, 2)


if __name__ == "__main__":
    unittest.main()
