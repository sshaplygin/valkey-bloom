//! ChaCha8 eviction RNG that computes one 64-byte block at a time.
//!
//! `rand_chacha::ChaCha8Rng` buffers four blocks (256 bytes), so seeking with
//! `set_word_pos` computes four ChaCha8 blocks even if an insertion then draws
//! only a few words. Cuckoo subfilters store only the word position and seek a
//! new RNG for each insertion that evicts, so this RNG buffers one block.
//!
//! For the same seed it produces the same `u32` stream as rand_chacha 0.3.1
//! `ChaCha8Rng` with stream id 0, word for word: same key expansion, same state
//! layout (constants, key, 64-bit block counter, 64-bit stream id) and 8
//! rounds. It uses `rand_core::block::BlockRng`, as `ChaCha8Rng` does, so
//! `next_u32`, `next_u64` and `fill_bytes` consume words the same way at block
//! boundaries, and `get_word_pos`/`set_word_pos` use the same 68-bit word
//! positions. Snapshots store that position, so a change in the stream changes
//! eviction results after a restore; the tests below compare both RNGs.

use rand_core::block::{BlockRng, BlockRngCore};
use rand_core::{Error, RngCore, SeedableRng};

/// Words in one ChaCha block.
const BLOCK_WORDS: u8 = 16;
/// "expand 32-byte k"
const CONSTANTS: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];
/// ChaCha8 runs 4 double rounds.
const DOUBLE_ROUNDS: usize = 4;

/// Computes one ChaCha8 block per call, with stream id 0.
#[derive(Clone, Debug)]
pub(crate) struct ChaCha8BlockCore {
    key: [u32; 8],
    /// Counter of the next block to compute.
    block: u64,
}

#[inline(always)]
fn quarter_round(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    x[a] = x[a].wrapping_add(x[b]);
    x[d] = (x[d] ^ x[a]).rotate_left(16);
    x[c] = x[c].wrapping_add(x[d]);
    x[b] = (x[b] ^ x[c]).rotate_left(12);
    x[a] = x[a].wrapping_add(x[b]);
    x[d] = (x[d] ^ x[a]).rotate_left(8);
    x[c] = x[c].wrapping_add(x[d]);
    x[b] = (x[b] ^ x[c]).rotate_left(7);
}

impl BlockRngCore for ChaCha8BlockCore {
    type Item = u32;
    type Results = [u32; 16];

    fn generate(&mut self, results: &mut Self::Results) {
        let k = self.key;
        let input = [
            CONSTANTS[0],
            CONSTANTS[1],
            CONSTANTS[2],
            CONSTANTS[3],
            k[0],
            k[1],
            k[2],
            k[3],
            k[4],
            k[5],
            k[6],
            k[7],
            self.block as u32,
            (self.block >> 32) as u32,
            // Stream id 0.
            0,
            0,
        ];
        let mut x = input;
        for _ in 0..DOUBLE_ROUNDS {
            quarter_round(&mut x, 0, 4, 8, 12);
            quarter_round(&mut x, 1, 5, 9, 13);
            quarter_round(&mut x, 2, 6, 10, 14);
            quarter_round(&mut x, 3, 7, 11, 15);
            quarter_round(&mut x, 0, 5, 10, 15);
            quarter_round(&mut x, 1, 6, 11, 12);
            quarter_round(&mut x, 2, 7, 8, 13);
            quarter_round(&mut x, 3, 4, 9, 14);
        }
        for (out, (word, initial)) in results.iter_mut().zip(x.iter().zip(&input)) {
            *out = word.wrapping_add(*initial);
        }
        // The 64-bit counter wraps, as in rand_chacha.
        self.block = self.block.wrapping_add(1);
    }
}

impl SeedableRng for ChaCha8BlockCore {
    type Seed = [u8; 32];

    fn from_seed(seed: Self::Seed) -> Self {
        let mut key = [0; 8];
        for (word, bytes) in key.iter_mut().zip(seed.chunks_exact(4)) {
            *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        Self { key, block: 0 }
    }
}

/// ChaCha8 RNG with a one-block (16 word) buffer; see the module docs.
#[derive(Clone, Debug)]
pub(crate) struct ChaCha8BlockRng {
    rng: BlockRng<ChaCha8BlockCore>,
}

impl ChaCha8BlockRng {
    /// Offset from the start of the stream, in 32-bit words.
    ///
    /// Same value as `rand_chacha::ChaCha8Rng::get_word_pos` after the same
    /// calls: a 68-bit number (64-bit block counter and 16 words per block).
    pub(crate) fn get_word_pos(&self) -> u128 {
        // `block` is one past the block in the buffer. An exhausted buffer
        // (index 16) points at the start of the next block.
        let buffer_block = self.rng.core.block.wrapping_sub(1);
        let index = self.rng.index() as u64;
        let block = buffer_block.wrapping_add(index / u64::from(BLOCK_WORDS));
        u128::from(block) * u128::from(BLOCK_WORDS) + u128::from(index % u64::from(BLOCK_WORDS))
    }

    /// Seek to an offset from the start of the stream, in 32-bit words.
    ///
    /// Computes only the block that contains the offset. As in rand_chacha,
    /// bits above the 68-bit position are ignored.
    pub(crate) fn set_word_pos(&mut self, word_offset: u128) {
        self.rng.core.block = (word_offset / u128::from(BLOCK_WORDS)) as u64;
        self.rng
            .generate_and_set((word_offset % u128::from(BLOCK_WORDS)) as usize);
    }
}

impl SeedableRng for ChaCha8BlockRng {
    type Seed = [u8; 32];

    /// `seed_from_u64` keeps the default PCG32 expansion, which is what
    /// `ChaCha8Rng::seed_from_u64` uses.
    fn from_seed(seed: Self::Seed) -> Self {
        Self {
            rng: BlockRng::new(ChaCha8BlockCore::from_seed(seed)),
        }
    }
}

impl RngCore for ChaCha8BlockRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.rng.next_u32()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    #[inline]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.rng.fill_bytes(dest)
    }

    #[inline]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.rng.try_fill_bytes(dest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuckoofilter::{CuckooFilter, ItemHash};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;
    use std::collections::hash_map::DefaultHasher;

    const SEED: u64 = 42;
    const WORDS: u128 = BLOCK_WORDS as u128;

    fn pair_at(position: Option<u128>) -> (ChaCha8BlockRng, ChaCha8Rng) {
        let mut ours = ChaCha8BlockRng::seed_from_u64(SEED);
        let mut reference = ChaCha8Rng::seed_from_u64(SEED);
        if let Some(position) = position {
            ours.set_word_pos(position);
            reference.set_word_pos(position);
        }
        (ours, reference)
    }

    /// Word positions at and around block, rand_chacha buffer (4 blocks) and
    /// counter word boundaries, and past the 68-bit position range.
    fn positions() -> Vec<u128> {
        let mut positions = Vec::new();
        for base in [
            0,
            WORDS,
            4 * WORDS,
            1000 * WORDS,
            // Low counter word wraps into the high one.
            (1 << 32) * WORDS,
            1 << 32,
            1 << 36,
            1 << 40,
            // 2^64 words and the last block before the counter wraps.
            1 << 64,
            u128::from(u64::MAX) * WORDS,
            1 << 67,
            // Positions of 2^68 words and more wrap.
            1 << 68,
            (1 << 68) + 5 * WORDS,
            u128::MAX - 2 * WORDS,
        ] {
            for delta in [
                -65, -64, -63, -17, -16, -15, -1, 0, 1, 15, 16, 17, 63, 64, 65,
            ] {
                if let Some(position) = base.checked_add_signed(delta) {
                    positions.push(position);
                }
            }
        }
        positions.extend([2, 3, 5, 31, 32, 33, 127, 128, 255, 256, 12_345, 33_793]);
        positions
    }

    #[test]
    fn seeded_stream_matches_rand_chacha() {
        let (mut ours, mut reference) = pair_at(None);
        assert_eq!(ours.get_word_pos(), 0);
        for draw in 0..1000 {
            assert_eq!(ours.get_word_pos(), reference.get_word_pos(), "{draw}");
            assert_eq!(ours.next_u32(), reference.next_u32(), "{draw}");
        }
        assert_eq!(ours.get_word_pos(), 1000);
    }

    #[test]
    fn word_positions_match_rand_chacha() {
        for position in positions() {
            let (mut ours, mut reference) = pair_at(Some(position));
            assert_eq!(ours.get_word_pos(), reference.get_word_pos(), "{position}");
            // 200 words cross at least three rand_chacha buffer refills and,
            // at the end of the counter range, the counter wrap.
            for draw in 0..200 {
                assert_eq!(ours.next_u32(), reference.next_u32(), "{position} {draw}");
                assert_eq!(
                    ours.get_word_pos(),
                    reference.get_word_pos(),
                    "{position} {draw}"
                );
            }
        }
    }

    #[test]
    fn next_u64_across_block_boundaries_matches_rand_chacha() {
        for position in positions() {
            let (mut ours, mut reference) = pair_at(Some(position));
            for draw in 0..100 {
                assert_eq!(ours.next_u64(), reference.next_u64(), "{position} {draw}");
                assert_eq!(
                    ours.get_word_pos(),
                    reference.get_word_pos(),
                    "{position} {draw}"
                );
            }
        }
    }

    #[test]
    fn seek_to_reported_position_continues_the_stream() {
        // Snapshots store get_word_pos and restore with set_word_pos.
        let (mut ours, mut reference) = pair_at(Some(13));
        for draw in 0..300 {
            if draw % 3 == 0 {
                ours.next_u64();
            } else {
                ours.next_u32();
            }
            let mut restored = ChaCha8BlockRng::seed_from_u64(SEED);
            restored.set_word_pos(ours.get_word_pos());
            reference.set_word_pos(ours.get_word_pos());
            let expected = reference.next_u32();
            assert_eq!(restored.next_u32(), expected, "{draw}");
            assert_eq!(ours.clone().next_u32(), expected, "{draw}");
        }
    }

    /// Mixed draws, as evictions make them (`random_index`, `gen_range` over
    /// bucket slots) and through every `RngCore` method.
    #[test]
    fn mixed_draws_match_rand_chacha() {
        let hashes: Vec<ItemHash> = (0..64_u64)
            .map(|item| CuckooFilter::<DefaultHasher, ()>::hash_item(&item))
            .collect();
        // Operation choices come from an independent stream.
        let mut ops = ChaCha8Rng::seed_from_u64(7);
        for start in [
            0,
            15,
            63,
            1 << 36,
            (1 << 36) - 3,
            u128::from(u64::MAX) * WORDS + 13,
        ] {
            let (mut ours, mut reference) = pair_at(Some(start));
            for step in 0..20_000 {
                let context = (start, step);
                match ops.gen_range(0..6) {
                    0 => assert_eq!(ours.next_u32(), reference.next_u32(), "{context:?}"),
                    1 => assert_eq!(ours.next_u64(), reference.next_u64(), "{context:?}"),
                    2 => {
                        let n = ops.gen_range(1..=255_u32);
                        assert_eq!(
                            ours.gen_range(0..n),
                            reference.gen_range(0..n),
                            "{context:?}"
                        );
                    }
                    3 => {
                        let hash = hashes[ops.gen_range(0..hashes.len())];
                        assert_eq!(
                            hash.random_index(&mut ours),
                            hash.random_index(&mut reference),
                            "{context:?}"
                        );
                    }
                    4 => assert_eq!(ours.gen::<bool>(), reference.gen::<bool>(), "{context:?}"),
                    _ => {
                        let len = ops.gen_range(0..=70);
                        let mut a = vec![0; len];
                        let mut b = vec![0; len];
                        ours.fill_bytes(&mut a);
                        reference.fill_bytes(&mut b);
                        assert_eq!(a, b, "{context:?}");
                    }
                }
                assert_eq!(ours.get_word_pos(), reference.get_word_pos(), "{context:?}");
            }
        }
    }

    #[test]
    fn other_seeds_match_rand_chacha() {
        for seed in [0, 1, 7, u64::MAX] {
            let mut ours = ChaCha8BlockRng::seed_from_u64(seed);
            let mut reference = ChaCha8Rng::seed_from_u64(seed);
            ours.set_word_pos(1_000_003);
            reference.set_word_pos(1_000_003);
            for draw in 0..100 {
                assert_eq!(ours.next_u32(), reference.next_u32(), "{seed} {draw}");
            }
        }
    }
}
