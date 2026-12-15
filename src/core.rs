//! Pure-Rust bucket-keyed bounded ready-buffer pool.
//!
//! Single concern: a set of opaque-registration-keyed bounded ready buffers
//! that background workers keep topped up to a per-registration target and a
//! consumer drains, with no path that can park forever.
//!
//! Supports:
//! - claim-ticket ordering so items come out in claim order even with multiple
//!   workers, with items before a failed ticket delivered first;
//! - on-request registrations (`register_on_request` + `grant`/`request`);
//! - finite plan counts (`register_limit(..., Some(n))`) ending in
//!   [`GetError::Exhausted`];
//! - persistent workers (`with_persistence(..., true)`) with [`PreloadCore::cancel`]
//!   and [`PreloadCore::rearm_limit`] so workers are reused across plans.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// A registered bucket is identified by an opaque registration ID.
/// Domain-specific keys stay outside this scheduler.
pub type RegistrationId = u64;

/// Per-bucket mutable state.
struct Bucket<T> {
    ready: VecDeque<T>,
    keep_ready: usize,
    /// Items currently claimed by workers and not yet deposited or failed.
    working: usize,
    /// Earliest failed ticket and its error message.
    failure: Option<(u64, String)>,
    next_ticket: u64,
    next_out: u64,
    /// Out-of-order completed items waiting for earlier tickets (ordered mode).
    early: BTreeMap<u64, T>,
    /// `Some(n)` for an on-request bucket: remaining granted claims.
    granted: Option<usize>,
    /// `Some(n)` for a finite plan: remaining total claims allowed.
    remaining: Option<usize>,
    cancelled: bool,
    generation: u64,
    /// When true, items become ready in claim ticket order via `early`.
    /// When false, completed items enter `ready` immediately (used by `cpu`).
    ordered: bool,
}

impl<T> Bucket<T> {
    fn new(
        keep_ready: usize,
        granted: Option<usize>,
        remaining: Option<usize>,
        ordered: bool,
    ) -> Bucket<T> {
        Bucket {
            ready: VecDeque::new(),
            keep_ready,
            working: 0,
            failure: None,
            next_ticket: 0,
            next_out: 0,
            early: BTreeMap::new(),
            granted,
            remaining,
            cancelled: false,
            generation: 0,
            ordered,
        }
    }

    /// How many more items this bucket wants dispatched right now: the target
    /// minus what is ready, waiting in `early`, or being produced, capped by
    /// `granted` (on-request) and `remaining` (finite count).
    fn deficit(&self) -> usize {
        if self.cancelled {
            return 0;
        }
        let mut slots = self
            .keep_ready
            .saturating_sub(self.ready.len() + self.early.len() + self.working);
        if let Some(g) = self.granted {
            slots = slots.min(g);
        }
        if let Some(r) = self.remaining {
            slots = slots.min(r);
        }
        slots
    }
}

struct Inner<T> {
    buckets: HashMap<RegistrationId, Bucket<T>>,
    /// Set by `close()`: workers drain out and pullers stop waiting.
    closing: bool,
}

/// What a blocked `get` returns when it cannot hand back an item.
#[derive(Debug, PartialEq, Eq)]
pub enum GetError {
    /// No such bucket was registered.
    UnknownBucket(RegistrationId),
    /// A worker died/raised; carries the worker-side message.
    Failed(String),
    /// `close()` was called while a puller waited (or before it asked).
    Closing,
    /// A finite-count registration has delivered all planned items.
    Exhausted,
    /// The registration was cancelled before delivering another item.
    Cancelled,
}

/// What a blocked `claim` returns when there is no work to do.
#[derive(Debug, PartialEq, Eq)]
pub enum ClaimStop {
    /// Every registration failed; the worker should exit.
    Failed,
    /// `close()` was called; the worker should exit.
    Closing,
    /// Every registration is finite/cancelled/failed with no claims left.
    Finished,
}

/// The bucket-keyed ready-buffer state machine.
pub struct PreloadCore<T> {
    persistent: bool,
    inner: Mutex<Inner<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<T> Default for PreloadCore<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PreloadCore<T> {
    /// Build an empty non-persistent core.
    pub fn new() -> Self {
        Self::with_persistence(false)
    }

    /// Build an empty core; when `persistent` is true, workers stay alive
    /// across exhausted, cancelled, or failed plans until [`close`](Self::close).
    pub fn with_persistence(persistent: bool) -> Self {
        PreloadCore {
            persistent,
            inner: Mutex::new(Inner {
                buckets: HashMap::new(),
                closing: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    /// Register one opaque registration bucket with an unbounded ready-count target.
    pub fn register(&self, key: RegistrationId, keep_ready: usize) {
        self.register_limit(key, keep_ready, None);
    }

    /// Register a bucket with an optional finite total claim count `remaining`.
    pub fn register_limit(&self, key: RegistrationId, keep_ready: usize, remaining: Option<usize>) {
        self.insert_bucket(key, keep_ready, None, remaining, true);
    }

    /// Register an unordered bucket with an optional finite claim count.
    /// Completed items enter `ready` immediately without ticket reordering.
    pub(crate) fn register_unordered_limit(
        &self,
        key: RegistrationId,
        keep_ready: usize,
        remaining: Option<usize>,
    ) {
        self.insert_bucket(key, keep_ready, None, remaining, false);
    }

    /// Register a bucket filled on request: no item is produced until
    /// [`grant`](Self::grant) asks for it, and at most `keep_ready` wait
    /// ready at once.
    pub fn register_on_request(&self, key: RegistrationId, keep_ready: usize) {
        let mut inner = self.inner.lock().unwrap();
        inner
            .buckets
            .insert(key, Bucket::new(keep_ready, Some(0), None, true));
        self.not_full.notify_all();
    }

    fn insert_bucket(
        &self,
        key: RegistrationId,
        keep_ready: usize,
        granted: Option<usize>,
        remaining: Option<usize>,
        ordered: bool,
    ) {
        let mut inner = self.inner.lock().unwrap();
        inner
            .buckets
            .entry(key)
            .and_modify(|b| {
                b.keep_ready = keep_ready;
                b.remaining = remaining;
                b.ordered = ordered;
            })
            .or_insert_with(|| Bucket::new(keep_ready, granted, remaining, ordered));
        self.not_full.notify_all();
    }

    /// Ask a bucket on request for `n` more items. False when the bucket is
    /// unknown, cancelled, or not on request.
    pub fn grant(&self, key: RegistrationId, n: usize) -> bool {
        let mut inner = self.inner.lock().unwrap();
        match inner.buckets.get_mut(&key) {
            Some(b) if !b.cancelled => match b.granted.as_mut() {
                Some(g) => {
                    *g = g.saturating_add(n);
                    self.not_full.notify_all();
                    true
                }
                None => false,
            },
            _ => false,
        }
    }

    /// Whether a bucket is registered.
    pub fn has_bucket(&self, key: RegistrationId) -> bool {
        self.inner.lock().unwrap().buckets.contains_key(&key)
    }

    /// Block until some bucket has a deficit, then reserve one of its slots and
    /// return `(key, ticket)`. Returns `Err` when the worker should exit.
    pub fn claim(&self) -> Result<(RegistrationId, u64), ClaimStop> {
        let mut inner = self.inner.lock().unwrap();
        loop {
            if inner.closing {
                return Err(ClaimStop::Closing);
            }
            if let Some(key) = most_starved(&inner.buckets) {
                let b = inner.buckets.get_mut(&key).unwrap();
                b.working += 1;
                if let Some(g) = b.granted.as_mut() {
                    *g -= 1;
                }
                if let Some(r) = b.remaining.as_mut() {
                    *r -= 1;
                }
                let ticket = b.next_ticket;
                b.next_ticket += 1;
                return Ok((key, ticket));
            }
            if !self.persistent && !inner.buckets.is_empty() {
                if inner.buckets.values().all(|b| b.failure.is_some()) {
                    return Err(ClaimStop::Failed);
                }
                if inner
                    .buckets
                    .values()
                    .all(|b| b.failure.is_some() || b.cancelled || b.remaining == Some(0))
                {
                    return Err(ClaimStop::Finished);
                }
            }
            inner = self.not_full.wait(inner).unwrap();
        }
    }

    /// Deposit the item of claim `ticket` into its bucket. In ordered mode,
    /// once every earlier ticket is deposited it moves into `ready` in ticket
    /// order. Discarded items (on cancel or after a failed earlier ticket) are
    /// dropped outside the core lock.
    pub fn deposit(&self, key: RegistrationId, ticket: u64, item: T) {
        let mut discarded = None;
        {
            let mut inner = self.inner.lock().unwrap();
            if let Some(bucket) = inner.buckets.get_mut(&key) {
                bucket.working = bucket.working.saturating_sub(1);
                let after_failure = bucket
                    .failure
                    .as_ref()
                    .is_some_and(|(ft, _)| bucket.ordered && ticket >= *ft);
                if bucket.cancelled || after_failure {
                    discarded = Some(item);
                } else if bucket.ordered {
                    bucket.early.insert(ticket, item);
                    while let Some(ready_item) = bucket.early.remove(&bucket.next_out) {
                        bucket.next_out += 1;
                        bucket.ready.push_back(ready_item);
                    }
                } else {
                    bucket.next_out += 1;
                    bucket.ready.push_back(item);
                }
            } else {
                discarded = Some(item);
            }
            self.not_empty.notify_all();
            self.not_full.notify_all();
        }
        drop(discarded);
    }

    /// Release a reserved slot without depositing: record the earliest failed
    /// ticket on this registration and wake all pullers and workers.
    pub fn fail(&self, key: RegistrationId, ticket: u64, message: String) {
        let mut discarded = BTreeMap::new();
        {
            let mut inner = self.inner.lock().unwrap();
            if let Some(bucket) = inner.buckets.get_mut(&key) {
                bucket.working = bucket.working.saturating_sub(1);
                if !bucket.cancelled
                    && bucket.failure.as_ref().is_none_or(|(t, _)| ticket < *t)
                {
                    bucket.failure = Some((ticket, message));
                    if bucket.ordered {
                        discarded = bucket.early.split_off(&ticket);
                    }
                }
            }
            self.not_empty.notify_all();
            self.not_full.notify_all();
        }
        drop(discarded);
    }

    /// Pop one ready item from `key`, blocking until one is ready or a terminal
    /// condition (`Cancelled`, `Failed`, `Closing`, `Exhausted`) applies.
    pub fn get(&self, key: RegistrationId) -> Result<T, GetError> {
        let mut inner = self.inner.lock().unwrap();
        let generation = inner
            .buckets
            .get(&key)
            .ok_or(GetError::UnknownBucket(key))?
            .generation;
        loop {
            let Some(bucket) = inner.buckets.get_mut(&key) else {
                return Err(GetError::UnknownBucket(key));
            };
            if bucket.cancelled || bucket.generation != generation {
                return Err(GetError::Cancelled);
            }
            // Items ready before a failed ticket are delivered first.
            if let Some(item) = bucket.ready.pop_front() {
                self.not_full.notify_all();
                return Ok(item);
            }
            if let Some((ticket, msg)) = &bucket.failure {
                if !bucket.ordered || bucket.next_out >= *ticket {
                    return Err(GetError::Failed(msg.clone()));
                }
            }
            if inner.closing {
                return Err(GetError::Closing);
            }
            let bucket = inner.buckets.get(&key).unwrap();
            if bucket.remaining == Some(0) && bucket.working == 0 && bucket.early.is_empty() {
                return Err(GetError::Exhausted);
            }
            inner = self.not_empty.wait(inner).unwrap();
        }
    }

    /// Cancel `key`: discard queued items and wait until all in-flight worker
    /// callbacks for `key` have returned. Discarded values drop outside the
    /// lock. Other registrations continue running.
    pub fn cancel(&self, key: RegistrationId) -> Result<(), GetError> {
        let mut inner = self.inner.lock().unwrap();
        if inner.closing {
            return Err(GetError::Closing);
        }
        let (discarded_ready, discarded_early) = {
            let bucket = inner
                .buckets
                .get_mut(&key)
                .ok_or(GetError::UnknownBucket(key))?;
            bucket.cancelled = true;
            bucket.generation = bucket
                .generation
                .checked_add(1)
                .expect("registration generation exhausted");
            bucket.remaining = Some(0);
            if let Some(g) = bucket.granted.as_mut() {
                *g = 0;
            }
            (
                std::mem::take(&mut bucket.ready),
                std::mem::take(&mut bucket.early),
            )
        };
        self.not_empty.notify_all();
        self.not_full.notify_all();
        while inner.buckets.get(&key).unwrap().working > 0 {
            inner = self.not_full.wait(inner).unwrap();
        }
        drop(inner);
        drop(discarded_ready);
        drop(discarded_early);
        Ok(())
    }

    /// Rearm a cancelled registration without recreating worker threads.
    pub fn rearm_limit(
        &self,
        key: RegistrationId,
        keep_ready: usize,
        count: Option<usize>,
    ) -> Result<(), &'static str> {
        if keep_ready == 0 {
            return Err("keep_ready must be greater than zero");
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.closing {
            return Err("pool has been closed");
        }
        let bucket = inner.buckets.get_mut(&key).ok_or("unknown registration")?;
        if !bucket.cancelled || bucket.working != 0 {
            return Err("cancel the registration before rearming it");
        }
        bucket.keep_ready = keep_ready;
        bucket.remaining = count;
        bucket.granted = None;
        bucket.failure = None;
        bucket.next_ticket = 0;
        bucket.next_out = 0;
        bucket.early.clear();
        bucket.ready.clear();
        bucket.cancelled = false;
        self.not_full.notify_all();
        Ok(())
    }

    /// Signal every worker to exit and every puller to stop waiting. Idempotent.
    pub fn close(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.closing = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    /// Snapshot per-bucket ready counts sorted by registration ID.
    pub fn ready_counts(&self) -> Vec<(RegistrationId, usize)> {
        let inner = self.inner.lock().unwrap();
        let mut out: Vec<(RegistrationId, usize)> = inner
            .buckets
            .iter()
            .map(|(k, b)| (*k, b.ready.len()))
            .collect();
        out.sort_by_key(|(k, _)| *k);
        out
    }
}

/// Generic Rust-facing pool owning worker threads and lifecycle.
/// The caller supplies `producer(registration, ticket) -> Result<T, String>`.
pub struct PreloadPool<T, F>
where
    T: Send + 'static,
    F: Fn(RegistrationId, u64) -> Result<T, String> + Send + Sync + 'static,
{
    core: Arc<PreloadCore<T>>,
    producer: Arc<F>,
    workers: usize,
    next_registration: RegistrationId,
    handles: Vec<JoinHandle<()>>,
    started: bool,
    closed: bool,
}

impl<T, F> PreloadPool<T, F>
where
    T: Send + 'static,
    F: Fn(RegistrationId, u64) -> Result<T, String> + Send + Sync + 'static,
{
    pub fn new(producer: F, workers: usize) -> Result<Self, &'static str> {
        Self::with_persistence(producer, workers, false)
    }

    pub fn with_persistence(
        producer: F,
        workers: usize,
        persistent: bool,
    ) -> Result<Self, &'static str> {
        if workers == 0 {
            return Err("workers must be greater than zero");
        }
        Ok(Self {
            core: Arc::new(PreloadCore::with_persistence(persistent)),
            producer: Arc::new(producer),
            workers,
            next_registration: 0,
            handles: Vec::new(),
            started: false,
            closed: false,
        })
    }

    pub fn register(&mut self, keep_ready: usize) -> Result<RegistrationId, &'static str> {
        self.register_limit(keep_ready, None)
    }

    /// Register a bucket with an optional finite preparation count.
    pub fn register_limit(
        &mut self,
        keep_ready: usize,
        count: Option<usize>,
    ) -> Result<RegistrationId, &'static str> {
        self.add(keep_ready, false, count, true)
    }

    /// Register an unordered bucket with an optional finite preparation count.
    pub(crate) fn register_unordered_limit(
        &mut self,
        keep_ready: usize,
        count: Option<usize>,
    ) -> Result<RegistrationId, &'static str> {
        self.add(keep_ready, false, count, false)
    }

    /// Register a bucket filled on request: nothing is produced for it until
    /// [`request`](Self::request) asks, and at most `keep_ready` items wait.
    pub fn register_on_request(
        &mut self,
        keep_ready: usize,
    ) -> Result<RegistrationId, &'static str> {
        self.add(keep_ready, true, None, true)
    }

    /// Ask a registration on request for `n` more items.
    pub fn request(&self, registration: RegistrationId, n: usize) -> Result<(), &'static str> {
        if self.closed {
            return Err("pool has been closed");
        }
        if self.core.grant(registration, n) {
            Ok(())
        } else {
            Err("not a registration on request")
        }
    }

    /// Cancel one registration, discarding queued items and waiting for its
    /// in-flight callbacks to finish.
    pub fn cancel(&self, registration: RegistrationId) -> Result<(), GetError> {
        if !self.started || self.closed {
            return Err(GetError::Closing);
        }
        self.core.cancel(registration)
    }

    /// Rearm a cancelled registration on a persistent pool without restarting workers.
    pub fn rearm_limit(
        &self,
        registration: RegistrationId,
        keep_ready: usize,
        count: Option<usize>,
    ) -> Result<(), &'static str> {
        if !self.started || self.closed {
            return Err("pool is closed or not started");
        }
        if !self.core.persistent {
            return Err("rearming requires persistent workers");
        }
        self.core.rearm_limit(registration, keep_ready, count)
    }

    fn add(
        &mut self,
        keep_ready: usize,
        on_request: bool,
        count: Option<usize>,
        ordered: bool,
    ) -> Result<RegistrationId, &'static str> {
        if self.closed {
            return Err("pool has been closed");
        }
        if self.started {
            return Err("register must happen before start");
        }
        if keep_ready == 0 {
            return Err("keep_ready must be greater than zero");
        }
        let registration = self.next_registration;
        self.next_registration = self
            .next_registration
            .checked_add(1)
            .ok_or("registration id exhausted")?;
        if on_request {
            self.core.register_on_request(registration, keep_ready);
        } else if ordered {
            self.core.register_limit(registration, keep_ready, count);
        } else {
            self.core
                .register_unordered_limit(registration, keep_ready, count);
        }
        Ok(registration)
    }

    pub fn start(&mut self) -> Result<(), &'static str> {
        if self.closed {
            return Err("pool has been closed");
        }
        if self.started {
            return Err("pool has already been started");
        }
        if self.core.ready_counts().is_empty() {
            return Err("register at least one producer before start");
        }
        for _ in 0..self.workers {
            let core = Arc::clone(&self.core);
            let producer = Arc::clone(&self.producer);
            self.handles.push(thread::spawn(move || {
                loop {
                    let (registration, ticket) = match core.claim() {
                        Ok(claim) => claim,
                        Err(ClaimStop::Closing)
                        | Err(ClaimStop::Failed)
                        | Err(ClaimStop::Finished) => return,
                    };
                    let produced =
                        catch_unwind(AssertUnwindSafe(|| producer(registration, ticket)));
                    match produced {
                        Ok(Ok(item)) => core.deposit(registration, ticket, item),
                        Ok(Err(message)) => core.fail(registration, ticket, message),
                        Err(_) => core.fail(
                            registration,
                            ticket,
                            "producer panicked (Rust unwind caught in worker)".to_owned(),
                        ),
                    }
                }
            }));
        }
        self.started = true;
        Ok(())
    }

    pub fn get(&self, registration: RegistrationId) -> Result<T, GetError> {
        if !self.started {
            return Err(GetError::Closing);
        }
        self.core.get(registration)
    }

    /// Handle to the underlying [`PreloadCore`] so callers can block in `get`
    /// or `cancel` without holding an outer lock on the pool.
    pub fn consumer(&self) -> Result<Arc<PreloadCore<T>>, GetError> {
        if !self.started {
            return Err(GetError::Closing);
        }
        Ok(Arc::clone(&self.core))
    }

    pub fn ready_counts(&self) -> Vec<(RegistrationId, usize)> {
        self.core.ready_counts()
    }

    pub fn has_registration(&self, registration: RegistrationId) -> bool {
        self.core.has_bucket(registration)
    }

    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.core.close();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
        self.started = false;
        self.closed = true;
    }
}

impl<T, F> Drop for PreloadPool<T, F>
where
    T: Send + 'static,
    F: Fn(RegistrationId, u64) -> Result<T, String> + Send + Sync + 'static,
{
    fn drop(&mut self) {
        self.close();
    }
}

/// Pick the bucket with the largest deficit (deterministic tie-break by ID).
fn most_starved<T>(buckets: &HashMap<RegistrationId, Bucket<T>>) -> Option<RegistrationId> {
    buckets
        .iter()
        .filter(|(_, b)| !b.cancelled && b.failure.is_none() && b.deficit() > 0)
        .max_by_key(|(k, b)| (b.deficit(), *k))
        .map(|(k, _)| *k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn key(bs: u64, _sl: u64) -> RegistrationId {
        bs
    }

    #[test]
    fn deficit_is_target_minus_ready_and_inflight() {
        let b = Bucket::<u64> {
            ready: VecDeque::from(vec![1, 2]),
            working: 1,
            ..Bucket::new(5, None, None, true)
        };
        assert_eq!(b.deficit(), 2);
    }

    #[test]
    fn deficit_saturates_when_overfull() {
        let b = Bucket::<u64> {
            ready: VecDeque::from(vec![1, 2, 3]),
            ..Bucket::new(2, None, None, true)
        };
        assert_eq!(b.deficit(), 0);
    }

    #[test]
    fn most_starved_picks_largest_deficit() {
        let mut m = HashMap::new();
        m.insert(key(1, 1), Bucket::<u64>::new(2, None, None, true));
        m.insert(key(2, 2), Bucket::<u64>::new(5, None, None, true));
        assert_eq!(most_starved(&m), Some(key(2, 2)));
    }

    #[test]
    fn most_starved_none_when_all_full() {
        let mut m = HashMap::new();
        m.insert(
            key(1, 1),
            Bucket::<u64> {
                ready: VecDeque::from(vec![9]),
                ..Bucket::new(1, None, None, true)
            },
        );
        assert_eq!(most_starved(&m), None);
    }

    #[test]
    fn claim_reserves_then_deposit_makes_ready() {
        let core = PreloadCore::<u64>::new();
        core.register(key(4, 8), 2);
        let k = core.claim().unwrap();
        assert_eq!(k, (key(4, 8), 0));
        let k2 = core.claim().unwrap();
        assert_eq!(k2, (key(4, 8), 1));
        core.deposit(k2.0, k2.1, 200);
        assert_eq!(core.ready_counts(), vec![(key(4, 8), 0)]);
        core.deposit(k.0, k.1, 100);
        assert_eq!(core.get(key(4, 8)).unwrap(), 100);
        assert_eq!(core.get(key(4, 8)).unwrap(), 200);
    }

    #[test]
    fn items_before_a_failure_are_handed_out_first() {
        let core = PreloadCore::<u64>::new();
        core.register(1, 4);
        let claims: Vec<_> = (0..4).map(|_| core.claim().unwrap()).collect();
        core.fail(1, claims[3].1, "later".into());
        core.fail(1, claims[2].1, "first".into());
        core.deposit(1, claims[1].1, 11);
        core.deposit(1, claims[0].1, 10);
        assert_eq!(core.get(1), Ok(10));
        assert_eq!(core.get(1), Ok(11));
        assert_eq!(core.get(1), Err(GetError::Failed("first".into())));
    }

    #[test]
    fn a_bucket_on_request_fills_only_what_was_asked() {
        let core = Arc::new(PreloadCore::<u64>::new());
        core.register_on_request(1, 4);
        let c2 = Arc::clone(&core);
        let h = thread::spawn(move || c2.claim());
        thread::sleep(std::time::Duration::from_millis(50));
        assert!(!h.is_finished(), "claimed without a request");
        assert!(core.grant(1, 2));
        assert_eq!(h.join().unwrap(), Ok((1, 0)));
        assert_eq!(core.claim(), Ok((1, 1)));
        let c3 = Arc::clone(&core);
        let h = thread::spawn(move || c3.claim());
        thread::sleep(std::time::Duration::from_millis(50));
        assert!(!h.is_finished(), "claimed past the requests");
        core.close();
        assert_eq!(h.join().unwrap(), Err(ClaimStop::Closing));
        assert!(!core.grant(7, 1));
    }

    #[test]
    fn unknown_bucket_get_errors_at_once() {
        let core = PreloadCore::<u64>::new();
        assert_eq!(core.get(key(1, 1)), Err(GetError::UnknownBucket(key(1, 1))));
    }

    #[test]
    fn fail_unparks_a_blocked_get_with_typed_error() {
        let core = Arc::new(PreloadCore::<u64>::new());
        core.register(key(1, 1), 1);
        let c2 = Arc::clone(&core);
        let h = thread::spawn(move || c2.get(key(1, 1)));
        thread::sleep(std::time::Duration::from_millis(50));
        core.fail(key(1, 1), 0, "boom".to_string());
        assert_eq!(h.join().unwrap(), Err(GetError::Failed("boom".into())));
    }

    #[test]
    fn failure_isolated_to_registration() {
        let core = PreloadCore::<u64>::new();
        core.register(key(1, 1), 1);
        core.register(key(2, 1), 1);
        let (failed, t) = core.claim().unwrap();
        core.fail(failed, t, "broken source".to_owned());
        let (healthy, ticket) = core.claim().unwrap();
        assert_ne!(healthy, failed);
        core.deposit(healthy, ticket, 42);
        assert_eq!(
            core.get(failed),
            Err(GetError::Failed("broken source".into()))
        );
        assert_eq!(core.get(healthy), Ok(42));
    }

    #[test]
    fn close_unparks_a_blocked_get() {
        let core = Arc::new(PreloadCore::<u64>::new());
        core.register(key(1, 1), 1);
        let c2 = Arc::clone(&core);
        let h = thread::spawn(move || c2.get(key(1, 1)));
        thread::sleep(std::time::Duration::from_millis(50));
        core.close();
        assert_eq!(h.join().unwrap(), Err(GetError::Closing));
    }

    #[test]
    fn close_unparks_a_blocked_claim() {
        let core = Arc::new(PreloadCore::<u64>::new());
        core.register(key(1, 1), 1);
        let (k, t) = core.claim().unwrap();
        core.deposit(k, t, 7);
        let c2 = Arc::clone(&core);
        let h = thread::spawn(move || c2.claim());
        thread::sleep(std::time::Duration::from_millis(50));
        core.close();
        assert_eq!(h.join().unwrap(), Err(ClaimStop::Closing));
    }

    #[test]
    fn full_bucket_blocks_claim_until_drained() {
        let core = Arc::new(PreloadCore::<u64>::new());
        core.register(key(1, 1), 1);
        let (k, t) = core.claim().unwrap();
        core.deposit(k, t, 1);
        let c2 = Arc::clone(&core);
        let h = thread::spawn(move || c2.claim());
        thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(core.get(key(1, 1)).unwrap(), 1);
        assert_eq!(h.join().unwrap(), Ok((key(1, 1), 1)));
    }

    #[test]
    fn stress_many_threads_keeps_buffers_bounded_and_correct() {
        let core = Arc::new(PreloadCore::<u64>::new());
        let keys = [key(1, 16), key(2, 16), key(4, 32), key(8, 64)];
        for (i, k) in keys.iter().enumerate() {
            core.register(*k, i + 2);
        }
        let total_to_pull = 2000usize;

        let mut workers = Vec::new();
        for _ in 0..6 {
            let c = Arc::clone(&core);
            workers.push(thread::spawn(move || {
                loop {
                    match c.claim() {
                        Ok((k, t)) => c.deposit(k, t, k),
                        Err(_) => break,
                    }
                }
            }));
        }

        let mut pulled = 0usize;
        let targets: HashMap<RegistrationId, usize> =
            keys.iter().enumerate().map(|(i, k)| (*k, i + 2)).collect();
        while pulled < total_to_pull {
            let k = keys[pulled % keys.len()];
            let item = core.get(k).unwrap();
            assert_eq!(item, k, "item delivered to wrong bucket");
            pulled += 1;
            for (bk, n) in core.ready_counts() {
                assert!(
                    n <= targets[&bk],
                    "bucket {bk:?} overshot target: {n} > {}",
                    targets[&bk]
                );
            }
        }

        core.close();
        for w in workers {
            w.join().unwrap();
        }
    }

    #[test]
    fn typed_pool_owns_workers_for_the_caller() {
        let mut pool =
            PreloadPool::new(|registration, ticket| Ok(registration * 1000 + ticket), 3).unwrap();
        let first = pool.register(2).unwrap();
        let second = pool.register(1).unwrap();
        let third = pool.register_on_request(2).unwrap();
        pool.start().unwrap();
        for t in 0..20 {
            assert_eq!(pool.get(first).unwrap(), first * 1000 + t);
        }
        assert_eq!(pool.get(second).unwrap(), second * 1000);
        assert!(pool.request(first, 1).is_err());
        pool.request(third, 3).unwrap();
        for t in 0..3 {
            assert_eq!(pool.get(third).unwrap(), third * 1000 + t);
        }
        pool.close();
    }

    #[test]
    fn finite_claims_stop_at_plan_length() {
        let core = PreloadCore::<u64>::new();
        core.register_limit(7, 4, Some(2));
        assert_eq!(core.claim(), Ok((7, 0)));
        assert_eq!(core.claim(), Ok((7, 1)));
        assert_eq!(core.claim(), Err(ClaimStop::Finished));
        core.deposit(7, 0, 10);
        core.deposit(7, 1, 11);
        assert_eq!(core.get(7), Ok(10));
        assert_eq!(core.get(7), Ok(11));
        assert_eq!(core.get(7), Err(GetError::Exhausted));
    }

    #[test]
    fn persistent_finite_plans_reuse_the_same_worker_without_extra_claims() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let produced = calls.clone();
        let mut pool = PreloadPool::with_persistence(
            move |_, _| {
                Ok((
                    thread::current().id(),
                    produced.fetch_add(1, Ordering::SeqCst),
                ))
            },
            1,
            true,
        )
        .unwrap();
        let key = pool.register_limit(2, Some(2)).unwrap();
        pool.start().unwrap();
        let first = pool.get(key).unwrap();
        assert_eq!(first.1, 0);
        assert_eq!(pool.get(key).unwrap(), (first.0, 1));
        assert_eq!(pool.get(key), Err(GetError::Exhausted));
        pool.cancel(key).unwrap();
        pool.rearm_limit(key, 2, Some(3)).unwrap();
        for value in 2..5 {
            assert_eq!(pool.get(key).unwrap(), (first.0, value));
        }
        assert_eq!(pool.get(key), Err(GetError::Exhausted));
        pool.close();
        assert_eq!(calls.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn cancellation_waits_for_inflight_and_discards_both_ready_and_late_values() {
        use std::sync::mpsc;
        use std::time::Duration;
        let core = Arc::new(PreloadCore::with_persistence(true));
        core.register_limit(0, 2, Some(2));
        assert_eq!(core.claim(), Ok((0, 0)));
        core.deposit(0, 0, 10u64);
        assert_eq!(core.claim(), Ok((0, 1)));
        let cancelling = core.clone();
        let (started, waiting) = mpsc::channel();
        let (finished, complete) = mpsc::channel();
        let handle = thread::spawn(move || {
            started.send(()).unwrap();
            cancelling.cancel(0).unwrap();
            finished.send(()).unwrap();
        });
        waiting.recv().unwrap();
        assert!(complete.recv_timeout(Duration::from_millis(20)).is_err());
        core.deposit(0, 1, 99);
        complete.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        assert_eq!(core.get(0), Err(GetError::Cancelled));
        assert_eq!(core.ready_counts(), vec![(0, 0)]);
        core.rearm_limit(0, 1, Some(1)).unwrap();
        assert_eq!(core.claim(), Ok((0, 0)));
        core.deposit(0, 0, 100);
        assert_eq!(core.get(0), Ok(100));
        assert_eq!(core.get(0), Err(GetError::Exhausted));
        core.close();
    }

    #[test]
    fn failed_persistent_registration_can_be_explicitly_cancelled_and_rearmed() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = AtomicUsize::new(0);
        let mut pool = PreloadPool::with_persistence(
            move |_, _| {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    Err("first plan".into())
                } else {
                    Ok(7u64)
                }
            },
            1,
            true,
        )
        .unwrap();
        let key = pool.register_limit(1, Some(1)).unwrap();
        pool.start().unwrap();
        assert_eq!(pool.get(key), Err(GetError::Failed("first plan".into())));
        pool.consumer().unwrap().cancel(key).unwrap();
        pool.rearm_limit(key, 1, Some(1)).unwrap();
        assert_eq!(pool.get(key), Ok(7));
        pool.close();
    }

    #[test]
    fn cancel_after_out_of_order_failure_does_not_hang() {
        let core = PreloadCore::<u64>::with_persistence(true);
        core.register_limit(0, 4, Some(4));
        let (_, t0) = core.claim().unwrap();
        let (_, t1) = core.claim().unwrap();
        // Ticket 1 deposits before ticket 0 fails.
        core.deposit(0, t1, 111);
        core.fail(0, t0, "t0 failed".into());
        // Cancel must return immediately without hanging on `early`.
        core.cancel(0).unwrap();
        core.rearm_limit(0, 2, Some(1)).unwrap();
        let (_, tn) = core.claim().unwrap();
        assert_eq!(tn, 0);
        core.deposit(0, tn, 222);
        assert_eq!(core.get(0), Ok(222));
        assert_eq!(core.get(0), Err(GetError::Exhausted));
        core.close();
    }
}
