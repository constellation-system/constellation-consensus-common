// Copyright © 2024-26 The Johns Hopkins Applied Physics Laboratory LLC.
//
// This program is free software: you can redistribute it and/or
// modify it under the terms of the GNU Affero General Public License,
// version 3, as published by the Free Software Foundation.  If you
// would like to purchase a commercial license for this software, please
// contact APL’s Tech Transfer at 240-592-0817 or
// techtransfer@jhuapl.edu.
//
// This program is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public
// License along with this program.  If not, see
// <https://www.gnu.org/licenses/>.

//! API for operations decided on by a consensus protocol.
//!
//! This module provides a simple API for managing operations that are
//! decided on by a consensus protocol.  These operations consist of a
//! mix of protocol-level operations (such as changing the members of
//! a consensus pool and application-level operations.
//! Application-level operations are assumed to be batched, and to
//! consist of hashes of the actual operations.

use std::collections::HashSet;
use std::collections::VecDeque;
use std::fmt::Display;
use std::hash::Hash;

use constellation_common::hashid::HashAlgo;
use constellation_common::hashid::HashID;
use log::debug;
use log::error;
use log::trace;

/// Trait for consensus operations that possibly can be turned into a
/// batch.
///
/// # Type Parameters
///
/// - `H`: The [`HashAlgo`] to use for hashing the batch.
pub trait OperBatch<H>: Sized
where
    H: HashAlgo {
    /// Type of errors that can occur obtaining a batch.
    type BatchError: Display;

    /// Try to convert into a batch.
    ///
    /// If the operation cannot be turned into a batch, `None` is
    /// returned.  Typically, this means the operation is a protocol-
    /// (not application-) level operation.
    ///
    /// # Parameters
    ///
    /// - `hash`: The [`HashAlgo`] instance to use.
    fn take_batch(
        self,
        hash: &H
    ) -> Result<Option<Vec<H::HashID>>, Self::BatchError>;
}

/// A utility structure for maintaining a set of pending hashes and a
/// queue for generating batches.
///
/// # Type Parameters
///
/// - `H`: The [`HashAlgo`] to use for hashing the batch.
pub struct OperBatches<H>
where
    H: Clone + Display + Eq + Hash + HashID {
    /// Maximum size of batches.
    max_batch_size: usize,
    /// Set of all valid hashes.
    pending: HashSet<H>,
    /// Queue for pending hashes.
    queue: VecDeque<H>
}

impl<H> OperBatches<H>
where
    H: Clone + Display + Eq + Hash + HashID
{
    /// Create a new `OperBatches`.
    ///
    /// # Parameters
    ///
    /// - `max_batch_size`: The maximum number of hashes per batch.
    #[inline]
    pub fn new(max_batch_size: usize) -> Self {
        OperBatches {
            max_batch_size: max_batch_size,
            pending: HashSet::new(),
            queue: VecDeque::new()
        }
    }

    /// Create a new `OperBatches` with a size hint.
    ///
    /// # Parameters
    ///
    /// - `max_batch_size`: The maximum number of hashes per batch.
    ///
    /// - `num_hashes`: The expected maximum number of backlogged hashes.
    #[inline]
    pub fn with_capacity(
        max_batch_size: usize,
        num_hashes: usize
    ) -> Self {
        OperBatches {
            max_batch_size: max_batch_size,
            pending: HashSet::with_capacity(num_hashes),
            queue: VecDeque::with_capacity(num_hashes)
        }
    }

    /// Get whether there are any pending hashes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Insert a set of hashes into the structure.
    ///
    /// # Type Parameters
    ///
    /// - `I`: Type of [`Iterator`]s over hashes.
    ///
    /// # Parameters
    ///
    /// - `hashes`: An [`Iterator`] of hashes to submit to the queue.
    pub fn submit_hashes<I>(
        &mut self,
        hashes: I
    ) where
        I: Iterator<Item = H> {
        for hash in hashes {
            if self.pending.insert(hash.clone()) {
                debug!(target: "oper-batches",
                       "adding new hash {}",
                       hash);

                self.queue.push_back(hash)
            } else {
                trace!(target: "oper-batches",
                       "hash {} already known",
                       hash);
            }
        }
    }

    /// Generate a batch from the pending hashes, if possible.
    ///
    /// This only returns `None` if there are no hashes available.
    ///
    /// # Type Parameters
    ///
    /// - `Oper`: Type of operation to generate.
    pub fn get_batch<Oper>(&self) -> Option<Oper>
    where
        Oper: From<Vec<H>> {
        let mut hashes: Option<Vec<H>> = None;

        debug!(target: "oper-batches",
               "getting hashes for new round");

        // Filter the queue by what's actually in the live hash set.
        for hash in self
            .queue
            .iter()
            .filter(|ent| self.pending.contains(ent))
            .take(self.max_batch_size)
        {
            trace!(target: "oper-batches",
                   "adding hash {} to batch",
                   hash);

            match &mut hashes {
                Some(hashes) => {
                    hashes.push(hash.clone());
                }
                None => {
                    let mut vec = Vec::with_capacity(self.max_batch_size);

                    vec.push(hash.clone());
                    hashes = Some(vec);
                }
            }
        }

        hashes.map(Oper::from)
    }

    /// Remove a set of hashes from the structure.
    ///
    /// # Type Parameters
    ///
    /// - `I`: Type of [`Iterator`]s over hashes.
    ///
    /// # Parameters
    ///
    /// - `hashes`: An [`Iterator`] of hashes to submit to the queue.
    pub fn clear_hashes<'a, I>(
        &mut self,
        hashes: I
    ) where
        I: Iterator<Item = &'a H>,
        H: 'a {
        trace!(target: "oper-batches",
               "clearing committed hashes from state");

        // Remove the hashes from the live set.
        for hash in hashes {
            trace!(target: "oper-batches",
                   "clearing hash {}",
                   hash);

            let _ = self.pending.remove(hash);
        }

        // Clear out the front of the queue.
        while self
            .queue
            .front()
            .is_some_and(|hash| !self.pending.contains(hash))
        {
            if let Some(hash) = self.queue.pop_front() {
                trace!(target: "oper-batches",
                       "popped hash {} from queue",
                       hash);
            } else {
                error!(target: "oper-batches",
                       "queue should not have been empty");
            }
        }
    }
}
