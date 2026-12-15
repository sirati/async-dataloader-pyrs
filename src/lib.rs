//! Reusable bounded asynchronous preparation pool, Rust data-loader interface,
//! bridge IPC protocol, native CPU task executor, and PyO3 bindings.
//!
//! The core state machine ([`PreloadCore`], [`PreloadPool`]) is PyO3-free and
//! generic over the prepared item. Enable the `python` feature for the PyO3
//! module (`RustPreloader`, `cpu_executor`) and reusable in-process local-pool
//! bindings ([`py_local`]); disable default features (`default-features = false`)
//! for pure-Rust consumers with zero Python linkage.
//!
//! - [`PreloadPool`]: bounded asynchronous pool supporting ordered tickets,
//!   on-request registrations, finite plan counts, persistent workers,
//!   cancellation, and rearming.
//! - [`cpu`]: synchronous C-ABI task groups (`async_ready_pool.cpu.v1`) over
//!   persistent pool workers.
//! - [`loader`]: the Rust data-loader interface ([`loader::Loader`],
//!   [`loader::Source`], [`loader::Item`], [`loader::LocalPool`]).
//! - [`bridge`]: versioned, bounds-checked `SOCK_SEQPACKET` protocol, client,
//!   and sealed-memfd session server.
//! - [`fs`]: Linux `openat2` (`RESOLVE_BENEATH`) data roots and directories.
//! - [`py_local`] (feature `python`): reusable zero-copy PyO3 adapter for any
//!   [`loader::LocalPool`].

mod core;
pub mod cpu;
#[cfg(target_os = "linux")]
pub mod fs;
pub mod bridge;
pub mod loader;
#[cfg(feature = "python")]
pub mod py_local;
#[cfg(feature = "python")]
mod python;

pub use core::{ClaimStop, GetError, PreloadCore, PreloadPool, RegistrationId};
