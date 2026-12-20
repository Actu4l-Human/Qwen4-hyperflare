"""CPU coverage for the HiDraft benchmark (tensor tests use managed Ignition)."""

import unittest

from bench_hidraft import advance, dense_mass, qsa_mass, select_positions, stage

try:
    import torch
except ImportError:
    torch = None


class VerifyTests(unittest.TestCase):
    def test_first_rejection_ends_block_and_keeps_target_replacement(self):
        output = []
        result = advance([7, 9, 10], iter([7, 8, 10]).__next__, output, 8)
        self.assertEqual(result, (1, 2))
        self.assertEqual(output, [7, 8])

    def test_all_accepted_get_bonus_unless_censored(self):
        output = []
        target = iter([1, 2, 3, 4, 5]).__next__
        self.assertEqual(advance([1, 2], target, output, 5), (2, 2))
        self.assertEqual(output, [1, 2, 3])
        self.assertEqual(advance([4, 5, 6], target, output, 5), (2, 2))
        self.assertEqual(output, [1, 2, 3, 4, 5])


@unittest.skipIf(torch is None, 'requires managed torch')
class RetrievalTests(unittest.TestCase):
    def test_dense_retrieves_old_mass_and_ignores_uncommitted_keys(self):
        keys = torch.zeros(4, 64, 2, 1)
        keys[0, 0, 0] = 12
        keys[3, 60] = 100
        query = torch.ones(4, 1)
        mass = dense_mass(torch, query, keys, torch.ones(1), 200)
        self.assertAlmostEqual(mass.sum().item(), 1.0, places=5)
        positions = select_positions(torch, mass, 200, 128, 64)
        self.assertEqual(positions.tolist(), [*range(64), *range(136, 200)])

    def test_qsa_group_and_position_modes_exclude_padding_and_recent_pages(self):
        groups = torch.tensor([0, 18, 19, 20, 32, 33, -1, 1000])
        tokens = (groups[:, None] * 4 + torch.arange(4)).flatten()
        mass = qsa_mass(torch, groups, True, 200)
        self.assertEqual(mass.tolist(), [4, 12, 8, 0])
        self.assertEqual(mass.tolist(), qsa_mass(torch, tokens, False, 200).tolist())
        positions = select_positions(torch, mass, 200, 128, 64)
        self.assertEqual(positions.tolist(), [*range(64, 128), *range(136, 200)])

    def test_tied_page_scores_retain_newest_complete_pages_before_suffix(self):
        mass = torch.zeros(7)
        positions = select_positions(torch, mass, 385, 192, 64)
        self.assertEqual(positions.tolist(), [*range(192, 320), *range(321, 385)])

    def test_qsa_padding_cannot_turn_into_votes_for_first_page(self):
        selected = torch.tensor([-1, -1, 5000, 5001, 65, 130])
        votes = qsa_mass(torch, selected, False, 129)
        self.assertEqual(votes.tolist(), [0, 1, 0])

    def test_staging_wraps_without_touching_archive_or_other_request(self):
        archive = torch.arange(40, dtype=torch.uint8).view(2, 20, 1)
        original = archive.clone()
        ring = torch.full((2, 8, 1), 255, dtype=torch.uint8)
        positions = torch.tensor([0, 1, 2, 3, 9, 10, 11, 12])
        stage(torch, ring, archive, positions, 13)
        self.assertEqual(ring[:, [5, 6, 7, 0, 1, 2, 3, 4]].tolist(), archive[:, positions].tolist())
        self.assertTrue(torch.equal(archive, original))
        other = torch.zeros_like(archive)
        stage(torch, ring, other, positions, 13)
        self.assertFalse(ring.any().item())


if __name__ == '__main__':
    unittest.main()
