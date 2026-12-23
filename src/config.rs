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

//! Configuration objects.
//!
//! This module provides configuration objects for creating various
//! types in this crate.  Configuration objects support
//! serialization/deserialization through [`serde`], and are designed
//! specifically to be serialized and deserialized as YAML using
//! `yaml_serde`.

use serde::Deserialize;
use serde::Serialize;

/// Configuration object for single-round protocol states.
///
/// # YAML Format
///
/// The YAML format has three fields, both of which are optional.  It
/// also has a [`Default`] instance, which sets the fields to their
/// default values.  The fields are:
///
/// - `party-codec`: The configuration for the
///   [`Encoder`](constellation_common::codec::Encoder) used to generate hashes
///   for party names.
///
/// - `backlog-size-hint`: The size hint for the round backlog.
///
/// - `state`: The configuration object for per-round state.
#[derive(
    Clone, Debug, Default, Deserialize, PartialEq, PartialOrd, Serialize,
)]
#[serde(rename = "consensus-pool")]
#[serde(rename_all = "kebab-case")]
pub struct SingleRoundConfig<PartyCodec, State> {
    #[serde(default)]
    party_codec: PartyCodec,
    #[serde(default)]
    backlog_size_hint: Option<usize>,
    #[serde(flatten)]
    state: State
}

impl<PartyCodec, State> SingleRoundConfig<PartyCodec, State> {
    /// Get the size hint for the round backlog.
    #[inline]
    pub fn backlog_size_hint(&self) -> Option<usize> {
        self.backlog_size_hint
    }

    /// Get the configuration object for th per-round state.
    #[inline]
    pub fn state(&self) -> &State {
        &self.state
    }

    /// Decompose this `SingleRoundConfig` into its components.
    ///
    /// # Return Value
    ///
    /// Returns a tuple consisting of the following:
    ///
    /// 1. Configuration for the
    ///    [`Encoder`](constellation_common::codec::Encoder) used to produce
    ///    hashes of party names.
    ///
    /// 1. Size hint for the round backlog.
    ///
    /// 1. Configuration for the per-round state.
    #[inline]
    pub fn take(self) -> (PartyCodec, Option<usize>, State) {
        (self.party_codec, self.backlog_size_hint, self.state)
    }
}
